# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft row cut for the Nemotron Shortcut MTP head (VLLM_NM4_DRAFT0_ROWCUT).

The first draft pass of a step runs the MTP block over every row of the step
(prompt chunks, verify rows, padding), but only one row per request, the last
accepted one, is sampled; the other rows matter only through the K / V and
indexer keys they leave in the drafter's caches. With the row cut on:

* the first pass only fills those caches (`kv_fill`): embedding, enorm / hnorm,
  eh_proj, the block's norms and input projections, then the indexer-key and
  K / V writes; no scoring, Top-K, attention, MoE or collective;
* draft token 0 comes from a decode pass over the sampled rows (input token =
  the target's sampled token, hidden = the target's hidden state of that row,
  position = that row's), run as the first pass of the draft decode graph. Its
  metadata is the next pass's one position earlier, built on the GPU.

The cache fill runs the full pass's ops up to the cache writes as a compiled
entry of its own (`CacheFillPrefix`), compiled with the drafter's compilation
config, so its norms are Inductor kernels as in the full pass. Run eagerly,
the norms are separate PyTorch ops whose reductions and roundings differ from
the compiled kernels in the last bit, which moves the quantized inputs of
eh_proj and of the input projections, and so every cached key. The prefix
runs both of the block's norms and returns the shortcut norm's output, which
the full pass feeds to the router, so the norm kernel is generated from the
same ops. The cache writes stay outside the compiled entry; they are the full
pass's own write kernels on the same inputs.

The sampled rows see the same ops on the same inputs as before. GEMMs whose
tactic depends on the row count may reorder their accumulation, so drafts can
differ in the last bits; the target's outputs cannot change (verification
decides), and acceptance is what to check.
"""

import torch
from torch import nn

from vllm import envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.models.nemotron_shortcut.nvidia import flags  # noqa: F401  (registers the flag)

logger = init_logger(__name__)

# The compiled prefix's model tag: its compile cache directory and log tag,
# apart from the drafter's own ("eagle_head").
PREFIX_TAG = "eagle_head_draft0"


def rowcut_enabled() -> bool:
    return bool(envs.VLLM_NM4_DRAFT0_ROWCUT)


@support_torch_compile(
    dynamic_arg_dims={"input_ids": 0, "hidden_states": 0, "inputs_embeds": 0}
)
class CacheFillPrefix(nn.Module):
    """The first draft pass up to the cache writes, as a compiled entry.

    `predictor` is the drafter's NemotronShortcutMultiTokenPredictor. This
    module holds it, but the drafter does not hold this module as a submodule
    (see `cache_fill_prefix`), so the drafter's parameters, weight loading and
    compiled graph are unchanged. The ops are the full pass's, called on the
    same modules in the same order: embedding, enorm / hnorm and their concat,
    eh_proj, the shortcut norm (the router's input in the full pass), the
    block's input norm, then the attention's input projections."""

    def __init__(
        self, *, vllm_config: VllmConfig, prefix: str = "", predictor: nn.Module
    ) -> None:
        super().__init__()
        from vllm.models.nemotron_shortcut.nvidia.model import ShortcutMoELayer

        self.predictor = predictor
        # A shortcut-MoE block reads its router input through its own norm;
        # the attention-then-MoE block has only the input norm.
        self.shortcut_block = isinstance(predictor.layers["0"].block, ShortcutMoELayer)

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        mtp = self.predictor
        if inputs_embeds is None:
            inputs_embeds = mtp.get_input_embeddings(input_ids)
        layer = mtp.layers["0"]
        fused = torch.cat(
            [layer.enorm(inputs_embeds), layer.hnorm(hidden_states)], dim=-1
        )
        x, _ = layer.eh_proj(fused)
        block = layer.block
        if self.shortcut_block:
            # Kept live and returned: in the full pass this output feeds the
            # router, and the norm kernel is generated with it.
            norm = block.shortcut_input_layernorm
            routed_input = norm(block.shortcut_read(x).to(norm.weight.dtype))
            mixer_input = block.mixer_residual_connection.read(
                x, block.input_layernorm
            )
            qkv, indexer_q, indexer_k = block.self_attn.project(mixer_input)
            return qkv, indexer_q, indexer_k, routed_input
        qkv, indexer_q, indexer_k = block.self_attn.project(block.input_layernorm(x))
        return qkv, indexer_q, indexer_k


def cache_fill_prefix(model: nn.Module) -> CacheFillPrefix:
    """The drafter's compiled cache-fill prefix, built on first use (the
    drafter builds it at init when the row cut is on). `model` is
    NemotronShortcutMTP. The prefix is a plain attribute, outside the
    drafter's module tree."""
    fill = model.__dict__.get("_draft0_prefix")
    if fill is None:
        from vllm.compilation.backends import set_model_tag
        from vllm.config import set_current_vllm_config

        with set_current_vllm_config(model.vllm_config), set_model_tag(PREFIX_TAG):
            fill = CacheFillPrefix(
                vllm_config=model.vllm_config, predictor=model.model
            )
        model.__dict__["_draft0_prefix"] = fill
        logger.info(
            "Draft row cut: cache fill compiled as its own entry (%s)", PREFIX_TAG
        )
    return fill


def kv_fill(
    model: nn.Module,
    input_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    inputs_embeds: torch.Tensor | None = None,
) -> None:
    """Write the drafter's caches for every row of a first draft pass.

    `model` is NemotronShortcutMTP; the call runs under the same forward
    context (attention metadata and slot mappings) as the full pass. The
    compiled prefix computes the inputs of the cache writes; the writes are
    the full pass's own (select's indexer-key write and the core's cache
    update) on the same inputs."""
    fill = cache_fill_prefix(model)
    qkv, indexer_q, indexer_k = fill(input_ids, hidden_states, inputs_embeds)[:3]
    sparse = fill.predictor.layers["0"].block.self_attn
    _, k, v = qkv.split(
        [sparse.num_heads * sparse.head_dim, sparse.head_dim, sparse.head_dim], dim=-1
    )
    sparse.attn.write_kv(indexer_q, indexer_k, k, v)
