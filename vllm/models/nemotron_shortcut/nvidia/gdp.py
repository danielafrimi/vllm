# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gated DeltaProduct (GDP) linear-attention mixer for Nemotron Shortcut.

GDP is a gated delta rule that takes `gdp_num_householder` delta steps per
token. It reuses the GDN attention backend for its metadata and FlashInfer's
GDP kernels: `gdp_prefill.chunk_gated_delta_product` for prefill and
`cake_gdp.cake_gated_delta_product_mtp` for decode and speculative verify.
"""

import functools
import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.config import CacheConfig, ModelConfig, VllmConfig, get_current_vllm_config
from vllm.config.cache import MambaDType
from vllm.config.model import ModelDType
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.utils import divide
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.mamba.abstract import (
    MambaBase,
    get_mamba_prefill_checkpoint_alignment,
    get_mamba_prefill_checkpoint_grid,
)
from vllm.model_executor.layers.mamba.checkpoint import (
    GDP_FORCE_SPLIT,
    MambaPrefillCheckpointExporter,
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.nemotron_shortcut.nvidia import gdp_front as _gdp_front
from vllm.models.nemotron_shortcut.nvidia import gdp_pdl as _gdp_pdl
from vllm.models.nemotron_shortcut.nvidia import gdp_prefill_fast as _snv_prefill_fast
from vllm.models.nemotron_shortcut.nvidia import gdp_series as _gdp_series
from vllm.models.nemotron_shortcut.nvidia import gdp_splitgather as _gdp_splitgather
from vllm.models.nemotron_shortcut.nvidia import gdp_state16 as _s16
from vllm.models.nemotron_shortcut.nvidia import mixfork as _mixfork
from vllm.models.nemotron_shortcut.nvidia import resid_quant as _rq
from vllm.models.nemotron_shortcut.nvidia import sidechain as _sidechain
from vllm.models.nemotron_shortcut.nvidia.mixed_fast import (
    CAKE_FAST,
    GATES_FAST,
    GDPIDX_FAST,
    L2QK_FAST,
    CakeMtpLauncher,
    gdp_gates,
    gdp_spec_first_split,
    metadata_cached,
)
from vllm.models.nemotron_shortcut.nvidia.mixed_fast import GDP_FAST as MIXED_FAST
from vllm.models.nemotron_shortcut.nvidia.mixed_fast import TRITON_V2 as _TRITON_V2
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
from vllm.utils.torch_utils import (
    async_tensor_h2d,
    direct_register_custom_op,
    get_kv_cache_torch_dtype,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

logger = init_logger(__name__)


def gdp_state_dtype(
    model_dtype: ModelDType | torch.dtype,
    mamba_cache_dtype: MambaDType,
    mamba_ssm_cache_dtype: MambaDType = "auto",
) -> tuple[torch.dtype, torch.dtype]:
    """The GDP kernels compute in float32 and keep the recurrent state in
    float32, or in float16 (FP16 GDP state, gdp_state16.py: widened on load,
    rounded at every store) when the MTP verify runs the CUDA recurrence
    (VLLM_NM4_GDP_RECUR=cuda / cudaftz / cudafast)."""
    conv_state_dtype = get_kv_cache_torch_dtype(mamba_cache_dtype, model_dtype)
    if mamba_ssm_cache_dtype == "float16":
        if _GDP_RECUR.partition(":")[0] not in ("cuda", "cudaftz", "cudafast"):
            raise ValueError(
                "Gated DeltaProduct float16 recurrent state needs the CUDA "
                "recurrence (VLLM_NM4_GDP_RECUR=cuda); got "
                f"VLLM_NM4_GDP_RECUR={_GDP_RECUR!r}"
            )
        return (conv_state_dtype, torch.float16)
    if mamba_ssm_cache_dtype not in ("auto", "float32"):
        raise ValueError(
            "Gated DeltaProduct recurrent state supports only auto, float32 "
            f"and float16; got {mamba_ssm_cache_dtype}"
        )
    return (conv_state_dtype, torch.float32)


def gdp_state_shape(
    tp_world_size: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_kernel_size: int,
    num_householder: int,
    num_spec: int = 0,
) -> tuple[tuple[int, int], tuple[int, int, int]]:
    """GDP takes `num_householder` delta steps per token.

    Keys and values are projected per householder, so the conv widens; the
    recurrent state is a rank-`num_householder` transition of the same matrix
    and keeps the gated delta net shape.
    """
    conv_dim = divide(
        head_k_dim * num_k_heads * (1 + num_householder)
        + head_v_dim * num_v_heads * num_householder,
        tp_world_size,
    )
    state_len = conv_kernel_size - 1 + num_spec
    conv_state_shape = (
        (conv_dim, state_len) if is_conv_state_dim_first() else (state_len, conv_dim)
    )
    temporal_state_shape = (
        divide(num_v_heads, tp_world_size),
        head_v_dim,
        head_k_dim,
    )
    return conv_state_shape, temporal_state_shape


# FlashInfer's GDP kernels: the module and the function the mixer calls.
_GDP_KERNELS = (
    ("flashinfer.gdp_prefill", "chunk_gated_delta_product"),
    ("flashinfer.cake_gdp", "cake_gated_delta_product_mtp"),
)


@functools.cache
def missing_gdp_kernels() -> tuple[str, ...]:
    """The FlashInfer GDP kernels that cannot be imported."""
    missing = []
    for module_name, name in _GDP_KERNELS:
        try:
            if hasattr(importlib.import_module(module_name), name):
                continue
        except Exception:  # ImportError, or a module failing to load
            pass
        missing.append(f"{module_name}.{name}")
    return tuple(missing)


def gdp_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor | None = None,
    gates: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked GDP prefill over packed sequences: the outputs and each
    sequence's final state. `key`, `value` and `beta` hold each token's
    Householder steps on dim 1 ([tokens, steps, heads, ...]); q/k are already
    L2-normalized; `decay` is the log-space decay. `gates`, if given, are the
    kernel's (g, beta) already computed (mixed_fast.gdp_gates); `decay` and
    `beta` are then unused."""
    chunk_gated_delta_product = _chunk_gated_delta_product()

    # FlashInfer takes a token's steps as consecutive sub-token rows and the
    # decay in linear space, whose neutral value is 1.
    return chunk_gated_delta_product(
        q=query,
        k=key.flatten(0, 1),
        v=value.flatten(0, 1),
        g=decay.exp() if gates is None else gates[0],
        beta=beta.flatten(0, 1).float() if gates is None else gates[1].flatten(0, 1),
        num_householder=key.size(1),
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        output=out,
    )


def _pad_spec_window(t: torch.Tensor, dst: torch.Tensor, size: int) -> torch.Tensor:
    """Scatter ragged spec-decode tokens into a rectangular per-request block."""
    return t.new_zeros((size, *t.shape[1:])).index_copy_(0, dst, t)


def _make_gdp_sharded_weight_loader(
    blocks: list[tuple[int, int]], tp_size: int, tp_rank: int
):
    """Shard a fused GDP projection by head rather than by flat column.

    `blocks` describes the checkpoint packing as `(rows, num_householder)` per
    block. Keys, values and betas are laid out householder-major, so a
    contiguous column shard would hand a rank a mixture of householder slots
    instead of a head subset; slice each householder separately so every rank
    gets the same heads from all of them.
    """
    for rows, householder in blocks:
        assert (rows // householder) % tp_size == 0, (
            "every GDP projection block must shard evenly across heads"
        )

    def weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        shards = []
        offset = 0
        for rows, householder in blocks:
            per_householder = rows // householder
            shard = per_householder // tp_size
            for j in range(householder):
                start = offset + j * per_householder + tp_rank * shard
                shards.append(loaded_weight[start : start + shard])
            offset += rows
        param.data.copy_(torch.cat(shards, dim=0).reshape(param.shape))

    return weight_loader


def install_gdp_in_proj_loaders(
    in_proj: nn.Module, blocks: list[tuple[int, int]], tp_size: int, tp_rank: int
) -> None:
    """Give the fused GDP projection's weight and block scales the head-wise loader.

    The default column-parallel loader would shard by flat column. A quantized
    checkpoint's block scales with one row per weight row (e.g. MXFP8
    `weight_scale` of shape [rows, K / 32]) follow the weight's row layout, so
    they need the same sharding; otherwise a rank pairs its weight rows with the
    wrong scales whenever `tp_size > 1`. Scales with coarser rows (e.g. FP8
    128x128 block scales) or no row dimension (per-tensor) are not row-aligned
    and keep their loader.
    """
    in_proj.weight.weight_loader = _make_gdp_sharded_weight_loader(
        blocks, tp_size, tp_rank
    )
    weight_rows = in_proj.weight.shape[0]
    for scale_name in ("weight_scale", "weight_scale_inv"):
        scale = getattr(in_proj, scale_name, None)
        if scale is not None and scale.dim() == 2 and scale.shape[0] == weight_rows:
            scale.weight_loader = _make_gdp_sharded_weight_loader(
                blocks, tp_size, tp_rank
            )


@dataclass
class GdpCheckpointSplit:
    """A prefill's GDP recurrence cut at its rows' internal prefill checkpoints.

    Phase 1 runs every non-spec row, a checkpointed row only up to its
    checkpoint; phase 2 runs the checkpointed rows' tails from the state at the
    checkpoint. These are the GDP kernel calls of the two forward passes the
    scheduler runs without internal checkpoints (pass A ends at the
    checkpoint, pass B resumes there), so the recurrence matches them bit for
    bit while everything outside the GDP kernels runs once.
    """

    # Cumulative token counts of the phase-1 rows (one per non-spec row) and
    # of the phase-2 tails (one per checkpointed row), int32 like
    # query_start_loc.
    cu_seqlens_1: torch.Tensor
    cu_seqlens_2: torch.Tensor
    # [R2] int64: the non-spec row of each tail.
    rows_2: torch.Tensor
    num_tokens_1: int
    # int64 token gathers of the two phases; None when phase 1 is the prefix
    # [0, num_tokens_1) and phase 2 the rest (one checkpointed row, last).
    tokens_1: torch.Tensor | None
    tokens_2: torch.Tensor | None
    # VLLM_NM4_GDP_SPLIT_SERIES: [R] int64, each non-spec row's checkpoint row
    # in the after-block series of one whole-row call (gdp_series.py), and the
    # series capacity; None when the series is off or an offset is off cadence.
    series_rows: torch.Tensor | None = None
    series_cap: int = 0
    # tokens_1 then tokens_2 as one tensor (they are its two slices); None
    # when they are None. The split gather's row map (gdp_splitgather.py).
    tokens: torch.Tensor | None = None


def plan_gdp_checkpoint_split(
    offsets: list[int], query_lens: list[int], device: torch.device
) -> GdpCheckpointSplit | None:
    """Lay out the two GDP phases from the per-row checkpoint offsets.

    Args:
        offsets: Each non-spec row's checkpoint offset into its query, 0 for
            none (``MambaPrefillCheckpointMetadata.offsets``).
        query_lens: Each non-spec row's query length.
        device: Device of the returned index tensors.

    """
    assert len(offsets) == len(query_lens)
    rows_2 = [i for i, offset in enumerate(offsets) if offset > 0]
    if not rows_2:
        return None
    starts = [0]
    for query_len in query_lens:
        starts.append(starts[-1] + query_len)
    lens_1 = [o if o > 0 else q for o, q in zip(offsets, query_lens)]
    lens_2 = [query_lens[i] - offsets[i] for i in rows_2]
    assert all(n > 0 for n in lens_2), "a checkpoint must lie inside its query"
    cu_1, cu_2 = [0], [0]
    for n in lens_1:
        cu_1.append(cu_1[-1] + n)
    for n in lens_2:
        cu_2.append(cu_2[-1] + n)
    last = rows_2[0]
    contiguous = len(rows_2) == 1 and starts[last + 1] == starts[-1]
    tokens: list[int] = []
    if not contiguous:
        for i, n in enumerate(lens_1):
            tokens.extend(range(starts[i], starts[i] + n))
        for i in rows_2:
            tokens.extend(range(starts[i] + offsets[i], starts[i + 1]))
    cu = async_tensor_h2d(cu_1 + cu_2, device=device, dtype=torch.int32)
    idx = async_tensor_h2d(rows_2 + tokens, device=device, dtype=torch.int64)
    num_tokens_1 = cu_1[-1]
    tok = idx[len(rows_2) :]
    series = (
        _gdp_series.series_rows(offsets, query_lens) if _series_wanted() else None
    )
    return GdpCheckpointSplit(
        cu_seqlens_1=cu[: len(cu_1)],
        cu_seqlens_2=cu[len(cu_1) :],
        rows_2=idx[: len(rows_2)],
        num_tokens_1=num_tokens_1,
        tokens_1=None if contiguous else tok[:num_tokens_1],
        tokens_2=None if contiguous else tok[num_tokens_1:],
        series_rows=None
        if series is None
        else async_tensor_h2d(series[0], device=device, dtype=torch.int64),
        series_cap=0 if series is None else series[1],
        tokens=None if contiguous else tok,
    )


def _series_wanted() -> bool:
    """The series rows are planned when the flag is on or the in-run A/B lists
    the lever (VLLM_AB_ALT=gdpser)."""
    if _GDP_SPLIT_SERIES:
        return True
    from vllm.v1.worker.step_log import ab_levers

    return "gdpser" in ab_levers()


def _series_on() -> bool:
    from vllm.v1.worker.step_log import ab_on

    return ab_on("gdpser", _GDP_SPLIT_SERIES)


# The GDP spec branch (MTP verify) runs the Triton / Gluon kernel of
# gdp_triton.py instead of CAKE in every step: any window width, no padding.
# Not bit-identical to CAKE (accuracy-validated).
_GDP_TRITON = "1"
_GDP_TRITON_WARM: set = set()  # (width, kernel config) compiled outside a capture
# VLLM_NM4_GDP_RECUR=cuda (default off): the MTP-verify recurrence on the NVRTC
# CUDA kernel of gdp_recur.py instead of the Gluon kernel (port of Daniel Afrimi's
# GB300 disaggregated-serving kernel). Per row it is CAKE's FP32
# arithmetic op for op with IEEE-accurate gates (expf / log1pf / IEEE division,
# no fast math) and an IEEE FP32 state chain (no FTZ); `cudafast` is the port
# as it was (CAKE's approximate gate intrinsics and FTZ chain, bit-identical to
# CAKE) and `cudaftz` exact gates with the FTZ chain, both kept as references.
# Static program for T = 1 + K. In eager steps the conv update then runs on its
# own (no Gluon conv fusion). Read once at import: it acts inside the opaque GDP
# op only, so the compiled graph and its cache key do not change.
_GDP_RECUR = os.environ.get("VLLM_NM4_GDP_RECUR", "")
# VLLM_NM4_GDP_FRV=1 (default off): FRV, the exact verify with
# factor records (gdp_frv.py). The verify stores one state snapshot (after the
# window's first token, always accepted) into spec column 0 and the draft
# tokens' update operands (alpha, normalized k, per-row coefficients) into spec
# column 1; the next step replays the previous window's num_accepted - 1
# accepted tokens with the kernel's own FP32 multiply / FMA before its window,
# so states and outputs are bitwise those of VLLM_NM4_GDP_RECUR=cuda, which it
# requires. Spec columns 2.. are no longer written.
_GDP_FRV = os.environ.get("VLLM_NM4_GDP_FRV", "") not in ("", "0", "off")
_GDP_RECUR_KERNELS: dict[str, Callable[..., tuple[torch.Tensor, torch.Tensor]]] = {}
# The GDP prefill's value copy and q / k L2 norms in one launch (bit-identical;
# gdp_splitnorm.py).
_GDP_SPLITNORM = True
# The GDP in_proj output stays a strided view of the N-padded NVFP4 GEMM output
# (no slice_nvfp4_output copy) and b / a reach the GDP op as views (no clones):
# the Gluon MTP kernel, the conv update and the gates kernel read strided rows;
# the prefill branch makes its conv input contiguous itself. Bit-identical.
_GDP_NOCOPY = True
# VLLM_NM4_GDP_PF_NOCOPY=1 (default off): steps with prefills skip that dense
# copy of the prefill rows (and of their b / a): the prefill conv, the gates
# kernel and the checkpoint export read the rows of the padded in_proj output
# through their token stride (the same compiled kernels: both padded row
# strides are multiples of 16), and the conv writes a dense
# output either way (empty_like of a non-dense input). Bit-identical. Read once
# at import, inside the opaque GDP op only (the compile cache key is unchanged).
_GDP_PF_NOCOPY = os.environ.get("VLLM_NM4_GDP_PF_NOCOPY", "")
# VLLM_NM4_GDP_SPLIT_SERIES=1 (default off; in-run A/B lever "gdpser"): a
# prefill with internal checkpoints runs ONE FROST call over the whole rows with
# cuDNN's after-block state checkpoints every 64 tokens (gdp_series.py) instead
# of _split_prefill's two calls below FROST's chain threshold; the checkpoint
# states are exported from the series. Same precision recipe, another FROST plan
# (reorder class). A call with a checkpoint off the 64-token cadence, a call
# FROST does not chain (mean < 2,048 tokens per row) or a graph cuDNN does not
# build keeps the two calls. Read once at import, inside the opaque GDP op only.
_GDP_SPLIT_SERIES = os.environ.get("VLLM_NM4_GDP_SPLIT_SERIES", "") not in ("", "0", "off")
if _GDP_PF_NOCOPY in ("0", "off"):
    _GDP_PF_NOCOPY = ""
# VLLM_NM4_GDP_SPLIT_GATHER=1 (default off): when the checkpoint split is not
# one checkpointed last row (e.g. two prefill rows) and its two FROST calls
# run, the phases' token gathers of q / k / v / g / beta (ten index_select) and
# the output scatters (two index_copy_) run as one gather and one scatter
# kernel per layer (gdp_splitgather.py). Pure copies; the FROST calls see the
# same values, shapes and alignment class: bit-identical. Composes with the
# series (VLLM_NM4_GDP_SPLIT_SERIES): it acts only where the series is not
# taken. Read once at import, inside the opaque GDP op only.
_GDP_SPLIT_GATHER = os.environ.get("VLLM_NM4_GDP_SPLIT_GATHER", "") not in (
    "",
    "0",
    "off",
)
# The GDP prefill reaches FlashInfer's cuDNN GDP prefill through
# gdp_prefill_fast.py, which replays the final compiled launch of a repeated
# layout without the wrapper layers (same kernels, same arguments:
# bit-identical).
_GDP_PREFILL_FAST = True
# In eager (mixed) steps the spec branch's conv update runs inside the GDP MTP
# kernel (gluon4c in gdp_triton.py) with the conv kernel's arithmetic: one
# launch instead of two (mixed steps are host-bound; the fused kernel is slower
# on the GPU, so captured decode steps keep the two kernels). Bit-identical.
_GDP_CONV_FUSE = True
# The GDP prefill's conv, gates and checkpoint export replay their recorded
# Triton launches with the call's tensors (launch_replay.py; bit-identical by
# construction).
_LAUNCH_REPLAY = True
if _LAUNCH_REPLAY and _TRITON_V2:
    from vllm.models.nemotron_shortcut.nvidia import launch_replay as _snv_replay
    from vllm.models.nemotron_shortcut.nvidia.launch_replay import layout as _rl
else:
    _LAUNCH_REPLAY = False


def _gdp_prefill_fast(
    *,
    q,
    k,
    v,
    g,
    beta,
    num_householder,
    initial_state,
    output_final_state,
    cu_seqlens,
    use_qk_l2norm_in_kernel,
    output,
):
    """GDP prefill replay: chunk_gated_delta_product's keyword contract as the
    GDP prefill calls it, on the replaying launcher."""
    assert output_final_state and not use_qk_l2norm_in_kernel
    return _snv_prefill_fast.gdp_prefill(
        q, k, v, g, beta, num_householder, initial_state, cu_seqlens, output
    )


def _chunk_gated_delta_product() -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """FlashInfer's GDP prefill, or its launch replay (_GDP_PREFILL_FAST)."""
    if _GDP_PREFILL_FAST:
        logger.info_once("GDP prefill replay: replayed GDP prefill launches")
        return _gdp_prefill_fast
    from flashinfer.gdp_prefill import chunk_gated_delta_product

    return chunk_gated_delta_product


# The CUDA caching allocator's block alignment.
_ALLOC_ALIGN = 512
# The GDP prefill's operand alignment rule is 16 bytes, not the allocator's
# 512: the FROST prefill gives bit-identical outputs and final states for
# operands at any 16-byte aligned address and rejects less aligned ones, so
# views at 16-byte alignment are passed as they are instead of copied.
_GDP_IN_ALIGN = 16
# mixed fast: the process's CAKE MTP launcher.
_CAKE_LAUNCHER: list = [None]


def _fresh_aligned(t: torch.Tensor) -> torch.Tensor:
    return t if t.data_ptr() % _GDP_IN_ALIGN == 0 else t.clone()


# One split per step: every GDP layer and KV cache group of a step shares the
# checkpoint's host offsets list (group metadata are shallow copies), so it is
# the key; the entry keeps it alive, so its identity cannot be recycled.
_GDP_SPLIT_CACHE: list = [None, None]


def _gdp_checkpoint_split(
    checkpoint: MambaPrefillCheckpointMetadata, device: torch.device
) -> GdpCheckpointSplit | None:
    assert checkpoint.offsets is not None and checkpoint.query_lens is not None
    if _GDP_SPLIT_CACHE[0] is not checkpoint.offsets:
        _GDP_SPLIT_CACHE[1] = plan_gdp_checkpoint_split(
            checkpoint.offsets, checkpoint.query_lens, device
        )
        _GDP_SPLIT_CACHE[0] = checkpoint.offsets
    return _GDP_SPLIT_CACHE[1]


class NemotronShortcutGDPMixer(nn.Module, MambaBase):
    """Gated DeltaProduct linear attention.

    Every token takes `gdp_num_householder` delta-rule steps instead of one,
    which raises the rank of the state transition without widening the state:
    keys, values and betas are projected per householder, while the query, the
    decay and the output gate stay per token.
    """

    def __init__(
        self,
        config: PreTrainedConfig,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.model_config = model_config
        self.cache_config = cache_config
        self.prefix = prefix
        self.activation = "silu"

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        if config.gdp_num_groups != config.gdp_num_heads:
            raise NotImplementedError(
                "Nemotron Shortcut GDP expects gdp_num_groups == gdp_num_heads"
            )
        if missing := missing_gdp_kernels():
            raise RuntimeError(
                "The GDP mixer needs FlashInfer's GDP kernels; missing: "
                + ", ".join(missing)
            )

        self.num_heads = divide(config.gdp_num_heads, tp_size)
        self.num_groups = divide(config.gdp_num_groups, tp_size)
        self.head_dim = config.gdp_head_dim
        self.key_head_dim = config.gdp_key_head_dim
        self.num_householder = config.gdp_num_householder
        self.conv_kernel_size = config.gdp_conv_kernel
        # Every dimension below is this rank's share.
        self.value_dim = self.num_heads * self.head_dim
        self.key_dim = self.num_groups * self.key_head_dim
        self.conv_dim = (
            self.num_householder * self.value_dim
            + (self.num_householder + 1) * self.key_dim
        )

        n = self.num_householder
        value_dim = config.gdp_num_heads * self.head_dim
        key_dim = config.gdp_num_groups * self.key_head_dim
        # The checkpoint packs [gate, conv inputs, per-householder beta, decay],
        # with the conv inputs in turn packed [value, key, query].
        in_proj_blocks = [
            (value_dim, 1),
            (n * value_dim, n),
            (n * key_dim, n),
            (key_dim, 1),
            (n * config.gdp_num_heads, n),
            (config.gdp_num_heads, 1),
        ]
        conv_blocks = in_proj_blocks[1:4]
        projection_size = sum(rows for rows, _ in in_proj_blocks)

        self.in_proj = ColumnParallelLinear(
            config.hidden_size,
            projection_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj",
        )
        install_gdp_in_proj_loaders(self.in_proj, in_proj_blocks, tp_size, tp_rank)
        if _GDP_NOCOPY:
            self.in_proj._nvfp4_slice_view = True
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        set_weight_attrs(
            self.conv1d.weight,
            {
                "weight_loader": _make_gdp_sharded_weight_loader(
                    conv_blocks, tp_size, tp_rank
                )
            },
        )
        # fp32 like Mamba2's A: the GDP kernels read them in fp32, and a model-dtype
        # parameter would cost two cast kernels per layer on every decode step.
        # requires_grad=False: `.float()` now returns the parameter itself, and the
        # CuTe-DSL decode kernel cannot DLPack-export a tensor that requires grad.
        self.dt_bias = nn.Parameter(
            torch.empty(self.num_heads, dtype=torch.float32), requires_grad=False
        )
        self.A_log = nn.Parameter(
            torch.empty(self.num_heads, dtype=torch.float32), requires_grad=False
        )
        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(0)})
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})
        self.g_clamp_value = getattr(config, "gdp_g_clamp_value", None)
        self.norm = RMSNormGated(
            self.value_dim,
            eps=config.gdp_norm_eps,
            group_size=self.value_dim // self.num_groups,
            norm_before_gate=False,
        )
        set_weight_attrs(self.norm.weight, {"weight_loader": sharded_weight_loader(0)})
        self.out_proj = RowParallelLinear(
            value_dim,
            config.hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )
        # VLLM_NM4_RQ=gnorm_q: the gated RMSNorm and out_proj's NVFP4 input quant
        # in one kernel; gdp_nozero: core_out allocated empty, the op zeroes the
        # rows it leaves (resid_quant.py; both bit-identical).
        self._rq_gnorm = _rq.enabled("gnorm_q") and _rq.gated_norm_quant_ok(
            self.norm, self.out_proj
        )
        self._rq_nozero = _rq.enabled("gdp_nozero")

        vllm_config = get_current_vllm_config()
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
        self.kv_cache = (torch.tensor([]), torch.tensor([]))
        self.num_spec = vllm_config.num_speculative_tokens
        self.vllm_config = vllm_config
        if _GDP_FRV and self.num_spec:
            if (
                cache_config is not None
                and cache_config.mamba_ssm_cache_dtype == "float16"
            ):
                # FRV's verify, replay and align kernels read and write float32
                # pool slots only (gdp_frv._check_pool); an FP16 build of them
                # has not been written or validated yet.
                raise ValueError(
                    "VLLM_NM4_GDP_FRV cannot run with the FP16 GDP state "
                    "(--mamba-ssm-cache-dtype float16): FRV's kernels take float32 "
                    "GDP states only. Unset VLLM_NM4_GDP_FRV (and "
                    "VLLM_NM4_GDP_FRV_SLOTS) or use --mamba-ssm-cache-dtype auto."
                )
            if _GDP_RECUR.partition(":")[0] != "cuda":
                raise ValueError(
                    "VLLM_NM4_GDP_FRV needs VLLM_NM4_GDP_RECUR=cuda (its exact "
                    f"verify); got {_GDP_RECUR!r}"
                )
            from vllm.models.nemotron_shortcut.nvidia import gdp_frv

            if not gdp_frv.frv_supported(self.num_spec + 1):
                raise ValueError(f"VLLM_NM4_GDP_FRV: window {self.num_spec + 1}")
            gdp_frv.precompile(
                self.num_spec + 1, torch.device("cuda", torch.cuda.current_device())
            )
        # FP16 GDP state (gdp_state16.py): the pool slots are float16, the
        # recurrence stays float32; stores round stochastically with the
        # stochastic-rounding flag (_s16_rounds Philox rounds), else to nearest.
        self._state16 = (
            cache_config is not None and cache_config.mamba_ssm_cache_dtype == "float16"
        )
        self._s16_rounds = _s16.philox_rounds(vllm_config) if self._state16 else 0
        self._s16_index = -1
        self._s16_owner = 0
        if self._state16:
            device = torch.device("cuda", torch.cuda.current_device())
            self._s16_owner = id(vllm_config)
            self._s16_index = _s16.register_layer(device, self._s16_owner)
            if self._s16_index == 0:
                logger.info(
                    "FP16 GDP state: float16 pool, float32 recurrence, stores %s",
                    f"with stochastic rounding (Philox-4x32-{self._s16_rounds}, "
                    "per-layer step seeds)"
                    if self._s16_rounds
                    else "rounded to nearest even",
                )
        if _GDP_RECUR and self.num_spec:
            from vllm.models.nemotron_shortcut.nvidia.gdp_recur import precompile

            precompile(
                _GDP_RECUR,
                self.num_spec + 1,
                torch.device("cuda", torch.cuda.current_device()),
                state16=self._state16,
                rounds=self._s16_rounds,
            )
        if self._state16 and _GDP_RECUR:
            from vllm.models.nemotron_shortcut.nvidia.gdp_recur import precompile

            # FP16 non-spec decode rows run the CUDA recurrence at T = 1.
            precompile(
                _GDP_RECUR,
                1,
                torch.device("cuda", torch.cuda.current_device()),
                state16=True,
                rounds=self._s16_rounds,
            )
        # single-pass prefill: export the prefix-cache prefill checkpoint from
        # inside the prompt's final chunk by running the recurrence in two
        # calls cut there (GdpCheckpointSplit), so the scheduler no longer
        # stops the prefill at the last block boundary.
        self._single_pass = vllm_config.cache_config.enable_prefix_caching
        self._checkpoint_exporter = MambaPrefillCheckpointExporter(
            state_len=self.conv_kernel_size - 1
        )

    def get_prefill_checkpoint_alignment(self) -> int | None:
        # The recurrence is cut on the host, so any offset works.
        return 1 if self._single_pass else None

    def get_kv_cache_checkpoint_alignment(self, vllm_config: VllmConfig) -> int | None:
        if not self._exports_checkpoints:
            return None
        return get_mamba_prefill_checkpoint_grid(vllm_config)

    @functools.cached_property
    def _exports_checkpoints(self) -> bool:
        # Known only once every layer is built: the scheduler takes internal
        # checkpoints only if every Mamba layer can export them.
        return (
            self._single_pass
            and get_mamba_prefill_checkpoint_alignment(self.vllm_config) is not None
        )

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.GDN_ATTN

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        assert self.model_config is not None and self.cache_config is not None
        return gdp_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        # The helper shards internally, so feed it the unsharded counts.
        return gdp_state_shape(
            get_tensor_model_parallel_world_size(),
            self.config.gdp_num_groups,
            self.config.gdp_num_heads,
            self.key_head_dim,
            self.head_dim,
            self.conv_kernel_size,
            self.num_householder,
            self.num_spec,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.forward_projected(*self.project(hidden_states))

    def project(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor]:
        """The input projection, which precedes the GDP op."""
        projected, _ = self.in_proj(hidden_states)
        return (projected,)

    def forward_projected(self, projected: torch.Tensor) -> torch.Tensor:
        # Only the conv and the recurrence need the mamba metadata, so only they
        # sit in the opaque op; inductor fuses the projections' glue and the norm.
        num_tokens = projected.size(0)
        gate, mixed_vkq, b, a = projected.split(
            [
                self.value_dim,
                self.conv_dim,
                self.num_householder * self.num_heads,
                self.num_heads,
            ],
            dim=-1,
        )
        if self.g_clamp_value is not None:
            a = self.clamp_decay_input(a)
        # Zeros: the op leaves padded rows, and all rows of profile runs, unwritten
        # (gdp_nozero: the op zeroes those rows itself).
        core_out = (torch.empty if self._rq_nozero else torch.zeros)(
            (num_tokens, self.num_heads, self.head_dim),
            dtype=projected.dtype,
            device=projected.device,
        )
        # `clone`, not `contiguous`: a single token leaves b/a as one-row views into
        # the projection, which `contiguous` keeps as-is, and the GDP kernels need
        # them 16-byte aligned. Copying here lets inductor fuse the copies.
        # The GDP op splits the graph and `gate` crosses it into the next piece; a
        # copy gives it the stride that piece was compiled for, since inductor may
        # pad the projection's rows when their width is not a multiple of 8.
        gate = gate.clone()
        if _GDP_NOCOPY:
            torch.ops.vllm.nemotron_shortcut_gdp(mixed_vkq, b, a, core_out, self.prefix)
        else:
            torch.ops.vllm.nemotron_shortcut_gdp(
                mixed_vkq, b.clone(), a.clone(), core_out, self.prefix
            )
        core_out = core_out.reshape(num_tokens, self.value_dim)
        if self._rq_gnorm:
            q, sf = torch.ops.vllm.nm4_rq_gated_norm_quant(
                core_out,
                gate,
                self.norm.weight,
                self.out_proj.input_global_scale_inv,
                self.norm.eps,
            )
            core_out = _rq.quantized(q, sf)
        else:
            core_out = self.norm(core_out, gate)
        output, _ = self.out_proj(core_out)
        return output

    def clamp_decay_input(self, a: torch.Tensor) -> torch.Tensor:
        """Apply `g.clamp_min(-gdp_g_clamp_value)` through the decay logits `a`.

        Pretraining lower-bounds the GDP log decay `g` for numerical stability at
        scale. Every GDP kernel (prefill, decode, spec-verify) computes
        `g = -exp(A_log) * softplus(a + dt_bias)` from `a` itself, so the clamp is
        applied to `a` and the kernels stay unchanged. `g` only falls as `a`
        rises, so with `c = gdp_g_clamp_value`, `g >= -c` is exactly the per-head
        bound `a <= softplus^-1(c * exp(-A_log)) - dt_bias
        = log(exp(c * exp(-A_log)) - 1) - dt_bias`, up to rounding the bound to
        the dtype of `a`. Example: c = 5, A_log = 0, dt_bias = 0 gives
        `a <= 4.993` and `g = -softplus(4.993) = -5`.
        """
        assert self.g_clamp_value is not None
        softplus_bound = torch.expm1(self.g_clamp_value * torch.exp(-self.A_log))
        upper = torch.log(softplus_bound.clamp_min(torch.finfo(torch.float32).tiny))
        return torch.minimum(a.float(), upper - self.dt_bias).to(a.dtype)

    def _forward(
        self,
        mixed_vkq: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_out: torch.Tensor,
        _fork: bool | None = None,
        _fuzz: tuple[str, int] | None = None,
        _timing: list | None = None,
    ) -> None:
        context_metadata = get_forward_context().attn_metadata
        metadata = (
            context_metadata.get(self.prefix)
            if isinstance(context_metadata, dict)
            else context_metadata
        )
        if not isinstance(metadata, GDNAttentionMetadata):
            # Profile and warmup runs carry no mamba metadata.
            if self._rq_nozero:
                core_out.zero_()
            return
        attn_metadata = metadata

        num_actual_tokens = attn_metadata.num_actual_tokens
        if self._rq_nozero and core_out.size(0) > num_actual_tokens:
            core_out[num_actual_tokens:].zero_()
        spec_masks = attn_metadata.spec_sequence_masks
        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self.kv_cache[1]
        if self._s16_rounds and self._s16_index == 0 and _fork is None:
            # FP16 GDP state: the step's seeds for every GDP layer, on the main
            # stream before any branch forks (one launch per forward).
            _s16.refresh(ssm_state.device, self._s16_owner)
        if (
            _fork is None
            and _mixfork.CHECK
            and spec_masks is not None
            and attn_metadata.num_prefills > 0
        ):
            _mixfork.checked(
                self._forward,
                attn_metadata,
                mixed_vkq,
                b,
                a,
                core_out,
                conv_state,
                ssm_state,
            )
            return
        fork = _mixfork.on() if _fork is None else _fork

        mixed_vkq = mixed_vkq[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]
        core_out = core_out[:num_actual_tokens]

        # Speculative rows are interleaved with ordinary ones, so peel them out
        # and run the two through their own conv and recurrence.
        only_spec = (
            spec_masks is not None
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes == 0
        )
        # mixed fast: rows [0, n_spec) speculative, the rest not (V2 puts
        # decodes first): the small b / a parts are row slices (contiguous,
        # the spec part at the same address as before) and both recurrences
        # write into their row range of core_out. mixed_vkq keeps its gathers
        # (the spec conv updates its input in place).
        n_spec = None
        if MIXED_FAST and spec_masks is not None and not only_spec:
            n_spec = gdp_spec_first_split(attn_metadata)
            if n_spec is not None and not (
                # GDP no-copy passes b / a as strided views of the projection;
                # the split takes row slices of them (the spec rows as views, as
                # decode steps do; the prefill rows as dense copies, below).
                ((b.is_contiguous() and a.is_contiguous()) or _GDP_NOCOPY)
                and core_out.is_contiguous()
                and attn_metadata.spec_token_indx is not None
                and attn_metadata.non_spec_token_indx is not None
                and attn_metadata.spec_token_indx.size(0) == n_spec
                and n_spec + attn_metadata.non_spec_token_indx.size(0)
                == mixed_vkq.size(0)
            ):
                n_spec = None
        out_spec = out_non = None
        if spec_masks is None:
            parts = [(None, mixed_vkq, b, a)]
        elif only_spec:
            parts = [(attn_metadata.spec_token_indx, mixed_vkq, b, a)]
        elif n_spec is not None:
            spec_idx = attn_metadata.spec_token_indx
            non_idx = attn_metadata.non_spec_token_indx
            assert spec_idx is not None and non_idx is not None
            # mixed_vkq's rows, gathered by index_select before, as contiguous
            # copies of the same row ranges (the same values and layout, a
            # fresh allocation each: one copy kernel instead of a gather).
            dense = torch.contiguous_format
            parts = [
                (
                    spec_idx,
                    # GDP no-copy: the spec conv updates the rows in place
                    # through their strides (the rows are this layer's own).
                    mixed_vkq[:n_spec]
                    if _GDP_NOCOPY
                    else mixed_vkq[:n_spec].clone(memory_format=dense),
                    b[:n_spec],
                    a[:n_spec],
                ),
                (
                    None,
                    *(
                        (mixed_vkq[n_spec:], b[n_spec:], a[n_spec:])
                        if _GDP_PF_NOCOPY and attn_metadata.num_prefills > 0
                        else (
                            mixed_vkq[n_spec:].clone(memory_format=dense),
                            b[n_spec:]
                            if b.is_contiguous()
                            else b[n_spec:].clone(memory_format=dense),
                            a[n_spec:]
                            if a.is_contiguous()
                            else a[n_spec:].clone(memory_format=dense),
                        )
                    ),
                ),
            ]
            out_spec = core_out[:n_spec]
            # The prefill outputs keep the allocator's alignment.
            if core_out[n_spec:].data_ptr() % _GDP_IN_ALIGN == 0:
                out_non = core_out[n_spec:]
        else:
            spec_idx = attn_metadata.spec_token_indx
            non_idx = attn_metadata.non_spec_token_indx
            assert spec_idx is not None and non_idx is not None
            parts = [
                (spec_idx, *(t.index_select(0, spec_idx) for t in (mixed_vkq, b, a))),
                (None, *(t.index_select(0, non_idx) for t in (mixed_vkq, b, a))),
            ]

        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        def run(
            part, conv_out: torch.Tensor | None = None
        ) -> tuple[torch.Tensor | None, torch.Tensor] | None:
            token_idx, vkq, b_part, a_part = part
            is_spec = spec_masks is not None and (only_spec or token_idx is not None)
            if is_spec:
                core = self._spec_branch(
                    attn_metadata,
                    vkq,
                    b_part,
                    a_part,
                    conv_weights,
                    conv_state,
                    ssm_state,
                    out=core_out if only_spec else out_spec,
                    conv_out=conv_out,
                )
            else:
                if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                    return None
                branch = (vkq, b_part, a_part, conv_weights, conv_state, ssm_state)
                branch_out = core_out if spec_masks is None else out_non
                if attn_metadata.num_prefills > 0 and _gdp_pdl.wanted():
                    # GDP prefill PDL (gdp_pdl.py): the step's lever state.
                    core = _gdp_pdl.run_branch(self, attn_metadata, branch, branch_out)
                else:
                    core = self._non_spec_branch(
                        attn_metadata, *branch, out=branch_out
                    )
            return (token_idx if not only_spec else None, core)

        if (
            fork
            and spec_masks is not None
            and not only_spec
            and attn_metadata.num_prefills > 0
            and len(parts) == 2
            and parts[0][0] is not None
            and parts[1][0] is None
        ):
            # A mixed step: the verify (decode rows) and the chunk scan (prefill
            # rows) touch disjoint rows and state slots; run them concurrently.
            # Late fork (VLLM_NM4_MIXFORK_LATE=1): the decode rows' conv update
            # runs first, alone on the compute stream, and the fork follows it, so
            # the conv update no longer shares the GPU with the prefill branch's
            # front end and that front end overlaps the verify instead.
            head = None
            if _mixfork.LATE and self._spec_conv_apart(attn_metadata, parts[0][1]):
                head = functools.partial(
                    self._spec_conv,
                    attn_metadata,
                    parts[0][1],
                    conv_weights,
                    conv_state,
                    attn_metadata.num_spec_decodes,
                    self.num_spec + 1,
                )
            pair = _mixfork.run_pair(
                lambda conv_out=None: run(parts[0], conv_out),
                lambda: run(parts[1]),
                core_out.device,
                _fuzz,
                _timing,
                head_fn=head,
            )
            results = [r for r in pair if r is not None]
        else:
            results = [r for r in map(run, parts) if r is not None]

        if not results or spec_masks is None:
            return
        if only_spec:
            if results[0][1].data_ptr() != core_out.data_ptr():  # ragged windows
                core_out.copy_(results[0][1])
            return
        spec_idx = attn_metadata.spec_token_indx
        non_idx = attn_metadata.non_spec_token_indx
        if n_spec is not None:
            # Row ranges: an index_copy_ of arange(lo, hi) is a copy into
            # core_out[lo:hi], and needs none when the kernel wrote there.
            for (lo, hi), part in zip(
                ((0, n_spec), (n_spec, core_out.size(0))), (r[1] for r in results)
            ):
                dst = core_out[lo:hi]
                if part.data_ptr() != dst.data_ptr():
                    dst.copy_(part.view_as(dst))
            return
        for idx, part in zip((spec_idx, non_idx), (r[1] for r in results)):
            core_out.index_copy_(0, idx, part)

    def _gdp_decode_kernel(self) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
        from flashinfer.cake_gdp import cake_gated_delta_product_mtp

        if CAKE_FAST:
            # mixed fast: the same kernel launches without the wrapper's
            # per-call checks (CakeMtpLauncher; self-checked per signature).
            if _CAKE_LAUNCHER[0] is None:
                _CAKE_LAUNCHER[0] = CakeMtpLauncher()
            return _CAKE_LAUNCHER[0]
        return cake_gated_delta_product_mtp

    def _split_heads(
        self, mixed_vkq: torch.Tensor, l2norm_qk: bool = True, pdl: bool = False
    ):
        """Split the conv output into value, key and query, L2-normalizing q/k.

        With `l2norm_qk=False` the consumer is the MTP kernel, which normalizes
        q/k itself and reads the strided views as they are. `pdl`: the
        split-norm kernel launches with PDL (gdp_pdl.py).
        """
        num_tokens = mixed_vkq.size(0)
        value, key, query = mixed_vkq.split(
            [
                self.num_householder * self.value_dim,
                self.num_householder * self.key_dim,
                self.key_dim,
            ],
            dim=-1,
        )
        value = value.reshape(
            num_tokens, self.num_householder, self.num_heads, self.head_dim
        )
        key = key.reshape(
            num_tokens, self.num_householder, self.num_groups, self.key_head_dim
        )
        query = query.reshape(num_tokens, self.num_groups, self.key_head_dim)
        if not l2norm_qk:
            return value, key, query
        if _GDP_SPLITNORM and num_tokens > 0:
            # GDP split-norm: the three contiguous tensors below from one
            # launch (gdp_splitnorm.py; bit-identical per row).
            from vllm.models.nemotron_shortcut.nvidia.gdp_splitnorm import (
                split_heads_l2norm,
            )

            fused = split_heads_l2norm(
                mixed_vkq,
                self.num_householder * self.num_heads,
                self.num_householder * self.num_groups,
                self.num_groups,
                pdl=pdl,
            )
            if fused is not None:
                v, k, q = fused
                return (
                    v.view(value.shape),
                    k.view(key.shape),
                    q.view(query.shape),
                )
        if L2QK_FAST and num_tokens > 0:
            # round-3 levers (l2qk): key's and query's head rows copied into
            # one buffer (key rows, then query rows, each block laid out as
            # .contiguous() lays it out) and normalised by one l2norm_fwd launch
            # instead of one each. l2norm_fwd normalises every row of
            # key_head_dim values on its own, with the same kernel and
            # constants, so each row's result is the same.
            key_numel = key.numel()
            packed = mixed_vkq.new_empty(key_numel + query.numel())
            packed[:key_numel].view(key.shape).copy_(key)
            packed[key_numel:].view(query.shape).copy_(query)
            normed = l2norm_fwd(packed.view(-1, self.key_head_dim)).view(-1)
            return (
                value.contiguous(),
                normed[:key_numel].view(key.shape),
                normed[key_numel:].view(query.shape),
            )
        # The prefill kernel needs contiguous inputs; q/k are normalized here.
        return (
            value.contiguous(),
            l2norm_fwd(key.contiguous()),
            l2norm_fwd(query.contiguous()),
        )

    def _spec_conv_apart(
        self, attn_metadata: GDNAttentionMetadata, mixed_vkq: torch.Tensor
    ) -> bool:
        """Whether the verify's conv update is a launch of its own that a caller
        may run ahead of the rest of the verify (_spec_conv, then
        _spec_branch(conv_out=...)); False where _spec_branch fuses it into the
        MTP kernel (the eager Gluon path), which leaves nothing to run ahead."""
        return not (
            _GDP_CONV_FUSE
            and _GDP_TRITON == "1"
            and not _GDP_RECUR
            and mixed_vkq.size(0)
            == attn_metadata.num_spec_decodes * (self.num_spec + 1)
            and not torch.cuda.is_current_stream_capturing()
        )

    def _spec_conv(
        self,
        attn_metadata: GDNAttentionMetadata,
        mixed_vkq: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_state: torch.Tensor,
        batch: int,
        width: int,
    ) -> torch.Tensor:
        """The verify's conv update over the spec rows (window `width` = 1 + K
        tokens per request): reads and writes each request's conv state slot."""
        spec_indices = attn_metadata.spec_state_indices_tensor
        num_accepted = attn_metadata.num_accepted_tokens
        query_start_loc = attn_metadata.spec_query_start_loc
        assert spec_indices is not None and num_accepted is not None
        assert query_start_loc is not None
        return causal_conv1d_update(
            mixed_vkq,
            conv_state,
            conv_weights,
            None,
            self.activation,
            conv_state_indices=spec_indices[:, 0][:batch],
            num_accepted_tokens=num_accepted,
            query_start_loc=query_start_loc,
            max_query_len=width,
            validate_data=False,
        )

    def _spec_branch(
        self,
        attn_metadata: GDNAttentionMetadata,
        mixed_vkq: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        out: torch.Tensor | None = None,
        conv_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Verify a drafted window; the MTP kernel takes it as T tokens per row.
        `conv_out`: the caller already ran the conv update on these rows
        (_spec_conv, the late mixed-step fork's head); its output is used as is."""
        gated_delta_product_mtp = self._gdp_decode_kernel()

        spec_indices = attn_metadata.spec_state_indices_tensor
        num_accepted = attn_metadata.num_accepted_tokens
        query_start_loc = attn_metadata.spec_query_start_loc
        assert spec_indices is not None and num_accepted is not None
        assert query_start_loc is not None

        batch = attn_metadata.num_spec_decodes
        # FRV: the window is 1 + K tokens whatever the spec columns hold.
        width = self.num_spec + 1 if _GDP_FRV else spec_indices.size(-1)
        if (
            _GDP_CONV_FUSE
            and _GDP_TRITON == "1"
            and not _GDP_RECUR
            and mixed_vkq.size(0) == batch * width
            and not torch.cuda.is_current_stream_capturing()
            and conv_out is None
        ):
            core = self._spec_conv_fused(
                attn_metadata,
                mixed_vkq,
                b,
                a,
                conv_weights,
                conv_state,
                ssm_state,
                batch,
                width,
                out,
            )
            if core is not None:
                return core
        mixed_vkq = conv_out if conv_out is not None else self._spec_conv(
            attn_metadata, mixed_vkq, conv_weights, conv_state, batch, width
        )
        if _GDP_FRV:
            return self._spec_frv(
                attn_metadata, mixed_vkq, b, a, ssm_state, batch, width, out
            )
        dst, slots, read = self._spec_slot_tables(
            attn_metadata, mixed_vkq.size(0), batch, width
        )
        if dst is not None:
            mixed_vkq, b, a = (
                _pad_spec_window(t, dst, batch * width) for t in (mixed_vkq, b, a)
            )

        value, key, query = self._split_heads(mixed_vkq, l2norm_qk=False)
        capturing = torch.cuda.is_current_stream_capturing()
        use_triton = _GDP_TRITON == "1" or (_GDP_TRITON == "graph" and capturing)
        if _GDP_RECUR:
            gated_delta_product_mtp = _GDP_RECUR_KERNELS.get(_GDP_RECUR)
            if gated_delta_product_mtp is None:
                from vllm.models.nemotron_shortcut.nvidia.gdp_recur import spec_kernel

                gated_delta_product_mtp = spec_kernel(_GDP_RECUR)
                _GDP_RECUR_KERNELS[_GDP_RECUR] = gated_delta_product_mtp
            logger.info_once(
                "GDP MTP verify: CUDA recurrence kernel (VLLM_NM4_GDP_RECUR=%s, %s)",
                _GDP_RECUR,
                {
                    "cudafast": "fast-math gates, FTZ chain",
                    "cudaftz": "exact gates, FTZ chain",
                }.get(_GDP_RECUR.partition(":")[0], "exact gates, IEEE chain"),
            )
        elif _GDP_TRITON != "0":
            from vllm.models.nemotron_shortcut.nvidia.gdp_triton import (
                default_config,
                gdp_mtp,
                gdp_mtp_supported,
            )

            # Other GDP shapes, and long windows at large batch, keep CAKE.
            supported = gdp_mtp_supported(
                width,
                batch,
                self.num_householder,
                self.num_groups,
                self.num_heads,
                self.key_head_dim,
                self.head_dim,
            )
            use_triton = use_triton and supported

            if use_triton:
                logger.info_once(
                    "Triton / Gluon GDP MTP kernel for the GDP spec branch"
                )
                gated_delta_product_mtp = gdp_mtp
            elif (
                supported
                and (width, default_config(batch, self.num_heads))
                not in _GDP_TRITON_WARM
            ):
                # "graph": compile the kernel variant a captured step will use
                # outside the capture, with the same arguments except that
                # every read slot is -1, which makes the kernel skip all rows
                # (no state read, no output store, no state write).
                _GDP_TRITON_WARM.add((width, default_config(batch, self.num_heads)))
                gdp_mtp(
                    q=query.reshape(batch, width, self.num_groups, self.key_head_dim),
                    k=key.reshape(
                        batch,
                        width,
                        self.num_householder,
                        self.num_groups,
                        self.key_head_dim,
                    ),
                    v=value.reshape(
                        batch,
                        width,
                        self.num_householder,
                        self.num_heads,
                        self.head_dim,
                    ),
                    initial_state=ssm_state,
                    initial_state_indices=torch.full_like(read.squeeze(1), -1),
                    A_log=self.A_log.float(),
                    a=a.reshape(batch, width, self.num_heads),
                    dt_bias=self.dt_bias.float(),
                    b=b.reshape(batch, width, self.num_householder, self.num_heads),
                    ssm_state_indices=slots,
                    disable_state_update=False,
                    use_qk_l2norm=True,
                    output=query.new_empty(
                        (batch, width, self.num_heads, self.head_dim)
                    ),
                )
        core_out, _ = gated_delta_product_mtp(
            q=query.reshape(batch, width, self.num_groups, self.key_head_dim),
            k=key.reshape(
                batch, width, self.num_householder, self.num_groups, self.key_head_dim
            ),
            v=value.reshape(
                batch, width, self.num_householder, self.num_heads, self.head_dim
            ),
            initial_state=ssm_state,
            initial_state_indices=read.squeeze(1).contiguous(),
            A_log=self.A_log.float(),
            a=a.reshape(batch, width, self.num_heads),
            dt_bias=self.dt_bias.float(),
            b=b.reshape(batch, width, self.num_householder, self.num_heads),
            ssm_state_indices=slots,
            disable_state_update=False,
            use_qk_l2norm=True,
            output=None
            if out is None or dst is not None
            else out.view(batch, width, self.num_heads, self.head_dim),
            **self._s16_kwargs(ssm_state),
        )
        core_out = core_out.reshape(batch * width, self.num_heads, self.head_dim)
        return core_out if dst is None else core_out.index_select(0, dst)

    def _spec_frv(
        self,
        attn_metadata: GDNAttentionMetadata,
        mixed_vkq: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        ssm_state: torch.Tensor,
        batch: int,
        width: int,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """VLLM_NM4_GDP_FRV: the verify on gdp_frv.py's kernel (snapshot after
        token 0 into spec column 0, draft records into spec column 1, replay of
        the previous window's accepted drafts first)."""
        from vllm.models.nemotron_shortcut.nvidia.gdp_frv import gdp_frv_verify

        dst, read, rec, npend = self._frv_tables(
            attn_metadata, mixed_vkq.size(0), batch, width
        )
        if dst is not None:
            mixed_vkq, b, a = (
                _pad_spec_window(t, dst, batch * width) for t in (mixed_vkq, b, a)
            )
        value, key, query = self._split_heads(mixed_vkq, l2norm_qk=False)
        logger.info_once(
            "GDP MTP verify: FRV (1 snapshot + update records, exact replay; "
            "VLLM_NM4_GDP_FRV)"
        )
        core_out = gdp_frv_verify(
            q=query.reshape(batch, width, self.num_groups, self.key_head_dim),
            k=key.reshape(
                batch, width, self.num_householder, self.num_groups, self.key_head_dim
            ),
            v=value.reshape(
                batch, width, self.num_householder, self.num_heads, self.head_dim
            ),
            state=ssm_state,
            read_idx=read,
            rec_idx=rec,
            npend=npend,
            snap_idx=read,
            A_log=self.A_log.float(),
            a=a.reshape(batch, width, self.num_heads),
            dt_bias=self.dt_bias.float(),
            b=b.reshape(batch, width, self.num_householder, self.num_heads),
            output=None
            if out is None or dst is not None
            else out.view(batch, width, self.num_heads, self.head_dim),
        )
        core_out = core_out.reshape(batch * width, self.num_heads, self.head_dim)
        return core_out if dst is None else core_out.index_select(0, dst)

    def _frv_tables(
        self,
        attn_metadata: GDNAttentionMetadata,
        n_rows: int,
        batch: int,
        width: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(dst, read, rec, npend) of an FRV verify: dst as in
        _spec_slot_tables; read = spec column 0 (the snapshot slot, read and
        rewritten), rec = spec column 1 (the record slot, read and rewritten;
        taken unmasked, since a short window may still have records of the
        previous window to replay), npend = num_accepted - 1 (the previous
        window's accepted drafts). Built once per step and per capture."""
        spec_indices = attn_metadata.spec_state_indices_tensor
        num_accepted = attn_metadata.num_accepted_tokens
        query_start_loc = attn_metadata.spec_query_start_loc
        assert spec_indices is not None and num_accepted is not None
        assert query_start_loc is not None
        assert spec_indices.size(-1) >= 2, "FRV needs a record column"
        cache_key = (n_rows, torch.cuda.is_current_stream_capturing())
        cached = getattr(attn_metadata, "_gdp_frv_tables", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        dst = None
        if n_rows != batch * width:
            starts = query_start_loc[:batch].long()
            lens = query_start_loc[1 : batch + 1].long() - starts
            rows = torch.repeat_interleave(torch.arange(batch, device=lens.device), lens)
            offsets = torch.arange(n_rows, device=lens.device) - torch.repeat_interleave(
                starts, lens
            )
            dst = rows * width + offsets
        # Fresh unit-stride rows: .contiguous() keeps a [1]-sized column view at
        # stride 2 (a size-1 tensor counts as contiguous), which gdp_frv's index
        # check rejects in batch-1 steps (warm-up / capture).
        tab = torch.empty((2, batch), dtype=torch.int32, device=spec_indices.device)
        tab.copy_(spec_indices[:batch, :2].t())
        tab.masked_fill_(tab == NULL_BLOCK_ID, -1)
        read, rec = tab[0], tab[1]
        npend = torch.empty(batch, dtype=torch.int32, device=spec_indices.device)
        npend.copy_(num_accepted[:batch]).sub_(1).clamp_(0, width - 1)
        tables = (dst, read, rec, npend)
        attn_metadata._gdp_frv_tables = (cache_key, tables)  # type: ignore[attr-defined]
        return tables

    def _s16_seed(self, ssm_state: torch.Tensor) -> torch.Tensor | None:
        """FP16 GDP state with stochastic rounding: this layer's step seed (a
        fixed view of the seed buffer, refilled every forward)."""
        if not self._s16_rounds:
            return None
        seed = self.__dict__.get("_s16_seed_t")
        if seed is None:
            seed = self._s16_seed_t = _s16.seed(
                ssm_state.device, self._s16_owner, self._s16_index
            )
        return seed

    def _s16_kwargs(self, ssm_state: torch.Tensor) -> dict:
        """The CUDA recurrence's rounding arguments for an FP16 state pool."""
        if not self._state16:
            return {}
        _s16.engaged("verify")
        return {
            "rand_seed": self._s16_seed(ssm_state),
            "philox_rounds": self._s16_rounds,
        }

    def _spec_slot_tables(
        self,
        attn_metadata: GDNAttentionMetadata,
        n_rows: int,
        batch: int,
        width: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """(dst, slots, read) of the spec window: the padding scatter of ragged
        windows (None when every row is a full window), the per-token state
        write slots and the read slot of each row."""
        spec_indices = attn_metadata.spec_state_indices_tensor
        num_accepted = attn_metadata.num_accepted_tokens
        query_start_loc = attn_metadata.spec_query_start_loc
        assert spec_indices is not None and num_accepted is not None
        assert query_start_loc is not None
        # These depend only on the step's metadata, so the first GDP layer builds
        # them and the layers sharing the metadata reuse them. A graph capture
        # builds them again, so that its replays do too.
        cache_key = (n_rows, torch.cuda.is_current_stream_capturing())
        cached = getattr(attn_metadata, "_gdp_spec_slots", None)
        if cached is not None and cached[0] == cache_key:
            dst, slots, read = cached[1]
        else:
            # A proposer may draft fewer than num_spec tokens, leaving the
            # windows ragged, while the MTP kernel wants a rectangular
            # [batch, width] block.
            dst = None
            if n_rows != batch * width:
                starts = query_start_loc[:batch].long()
                lens = query_start_loc[1 : batch + 1].long() - starts
                rows = torch.repeat_interleave(
                    torch.arange(batch, device=lens.device), lens
                )
                offsets = torch.arange(
                    n_rows, device=lens.device
                ) - torch.repeat_interleave(starts, lens)
                dst = rows * width + offsets

            # Resume from the snapshot taken after the last accepted token; that
            # is what makes a rejected draft roll back rather than corrupt the
            # state. vLLM marks unallocated slots with NULL_BLOCK_ID (0); the
            # kernel skips on -1, so without this it writes state into slot 0,
            # which belongs to another request.
            slots = (
                spec_indices[:batch]
                .to(torch.int32)
                .masked_fill(spec_indices[:batch] == NULL_BLOCK_ID, -1)
            )
            # Gather before masking: num_accepted counts the *previous* window,
            # which may be longer than this one, and a masked slot would read as
            # -1 and silently restart the recurrence from a zero state.
            read = slots.gather(1, (num_accepted[:batch].long() - 1).unsqueeze(1))
            if dst is not None:
                # Padded steps must neither snapshot nor write the end state; -1
                # also lands in slots[:, -1] for short rows, skipping that write.
                padded = torch.ones(batch * width, dtype=torch.bool, device=dst.device)
                padded[dst] = False
                slots = slots.masked_fill(padded.view(batch, width), -1)
            spec_slots = (cache_key, (dst, slots, read))
            attn_metadata._gdp_spec_slots = spec_slots  # type: ignore[attr-defined]
        return dst, slots, read

    def _spec_conv_fused(
        self,
        attn_metadata: GDNAttentionMetadata,
        mixed_vkq: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        batch: int,
        width: int,
        out: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Fused conv update: conv update + GDP MTP in one launch on the raw
        in_proj rows (full windows only); None when gdp_mtp_conv declines."""
        from vllm.models.nemotron_shortcut.nvidia.gdp_triton import gdp_mtp_conv

        spec_indices = attn_metadata.spec_state_indices_tensor
        num_accepted = attn_metadata.num_accepted_tokens
        assert spec_indices is not None and num_accepted is not None
        dst, slots, read = self._spec_slot_tables(
            attn_metadata, mixed_vkq.size(0), batch, width
        )
        if dst is not None or self.activation != "silu":
            return None
        output = (
            out.view(batch, width, self.num_heads, self.head_dim)
            if out is not None
            else mixed_vkq.new_empty((batch, width, self.num_heads, self.head_dim))
        )
        core = gdp_mtp_conv(
            mixed_vkq,
            conv_state,
            conv_weights,
            spec_indices[:, 0][:batch],
            num_accepted,
            NULL_BLOCK_ID,
            ssm_state,
            read.squeeze(1).contiguous(),
            self.A_log.float(),
            a.reshape(batch, width, self.num_heads),
            self.dt_bias.float(),
            b.reshape(batch, width, self.num_householder, self.num_heads),
            slots,
            output,
            self.num_heads,
        )
        if core is None:
            return None
        logger.info_once("fused conv update: conv update fused into the GDP MTP kernel")
        return core.reshape(batch * width, self.num_heads, self.head_dim)

    def _front_chain(
        self, attn_metadata, mixed_vkq, b, a, conv_weights, conv_state,
        state_indices, query_start_loc, dt_bias, neg_exp_a, pdl,
    ):
        """Today's GDP prefill front end (conv -> split-norm -> gates), for the
        front-end fusion's in-model check (VLLM_NM4_GDP_FRONT_CHECK)."""
        conv = causal_conv1d_fn(
            mixed_vkq.transpose(0, 1),
            conv_weights,
            None,
            activation=self.activation,
            conv_states=conv_state,
            has_initial_state=attn_metadata.has_initial_state,
            cache_indices=state_indices,
            query_start_loc=query_start_loc,
            metadata=attn_metadata,
        ).transpose(0, 1)
        value, key, query = self._split_heads(conv, l2norm_qk=True, pdl=pdl)
        g, beta = gdp_gates(
            a, b, dt_bias, neg_exp_a, self.num_householder, pdl=pdl
        )
        return value, key, query, g, beta

    def _front_fused(
        self, attn_metadata, mixed_vkq, b, a, conv_weights, conv_state,
        state_indices, query_start_loc, nums_dict, pdl,
    ):
        """(value, key, query, (g, beta)) of the GDP prefill front end from one
        fused launch (gdp_front.py), or None: the caller runs today's kernels."""
        if (
            not nums_dict
            or 8 not in nums_dict
            or self.activation != "silu"
            or self.head_dim != 64
            or self.key_head_dim != 128
            or conv_weights.size(-1) != 4
        ):
            return None
        neg_exp_a = self.__dict__.get("_snv_neg_exp_a")
        if neg_exp_a is None:
            neg_exp_a = self._snv_neg_exp_a = -self.A_log.float().exp()
        dt_bias = self.dt_bias.float()
        his = attn_metadata.has_initial_state
        nv = self.num_householder * self.num_heads
        nk = self.num_householder * self.num_groups
        args = (
            mixed_vkq, conv_weights, conv_state, state_indices, his,
            query_start_loc, nums_dict[8]["nums"], a, b, dt_bias, neg_exp_a,
            nv, nk, self.num_groups, self.num_householder,
        )
        # the conv kernel launches with PDL wherever the platform has it
        launch_pdl = bool(pdl) or _gdp_front.platform_pdl()
        if _gdp_front.CHECK_MODE in ("1", "aa"):
            got = _gdp_front.check_call(
                self, attn_metadata, args, conv_state, state_indices,
                lambda: self._front_chain(
                    attn_metadata, mixed_vkq, b, a, conv_weights, conv_state,
                    state_indices, query_start_loc, dt_bias, neg_exp_a, pdl,
                ),
                launch_pdl,
            )
        else:
            got = _gdp_front.front(*args, pdl=launch_pdl)
        if got is None:
            return None
        v, k, q, g, beta = got
        n = v.size(0)
        return (
            v.view(n, self.num_householder, self.num_heads, self.head_dim),
            k.view(n, self.num_householder, self.num_groups, self.key_head_dim),
            q.view(n, self.num_groups, self.key_head_dim),
            (g, beta),
        )

    def _non_spec_branch(
        self,
        attn_metadata: GDNAttentionMetadata,
        mixed_vkq: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        out: torch.Tensor | None = None,
        pdl: bool = False,
    ) -> torch.Tensor:
        # pdl: the prefill's launches as PDL launches (gdp_pdl.py; prefill only).
        gated_delta_product_mtp = self._gdp_decode_kernel()

        state_indices = attn_metadata.non_spec_state_indices_tensor
        query_start_loc = attn_metadata.non_spec_query_start_loc
        assert state_indices is not None and query_start_loc is not None
        pf_view = bool(_GDP_PF_NOCOPY) and attn_metadata.num_prefills > 0
        if _GDP_NOCOPY and not mixed_vkq.is_contiguous() and not pf_view:
            # GDP no-copy: rows of the padded projection; the prefill conv
            # (empty_like output) and split-norm want dense rows.
            mixed_vkq = mixed_vkq.contiguous()
        # The conv inputs, kept for the checkpoint's conv window.
        raw_vkq = mixed_vkq

        nums_dict = getattr(attn_metadata, "nums_dict", None)
        front = None
        if attn_metadata.num_prefills > 0 and _gdp_front.GDP_FRONT and MIXED_FAST and GATES_FAST:
            # GDP front-end fusion (VLLM_NM4_GDP_FRONT, gdp_front.py): conv1d +
            # split-norm + gates in one launch (bit-identical); None keeps
            # today's three kernels.
            front = self._front_fused(
                attn_metadata, mixed_vkq, b, a, conv_weights, conv_state,
                state_indices, query_start_loc, nums_dict, pdl,
            )
        if (
            front is None
            and attn_metadata.num_prefills > 0
            and _LAUNCH_REPLAY
            and mixed_vkq.dtype == conv_state.dtype
            and nums_dict is not None
            and 8 in nums_dict
            and nums_dict[8].get("batch_ptr") is not None
        ):
            # launch replay: the conv's launch replayed per step layout
            # (its grid is the step's nums_dict[8]["tot"]; batch_ptr is the
            # metadata's, so the call makes no copies).
            x_t = mixed_vkq.transpose(0, 1)
            his = attn_metadata.has_initial_state
            bptr = attn_metadata.batch_ptr
            tptr = attn_metadata.token_chunk_offset_ptr
            act = self.activation
            mixed_vkq = _snv_replay.run(
                (
                    "conv_fn",
                    _rl(x_t),
                    _rl(conv_weights),
                    _rl(conv_state),
                    _rl(his),
                    _rl(state_indices),
                    _rl(query_start_loc),
                    _rl(bptr),
                    _rl(tptr),
                    nums_dict[8]["tot"],
                    act,
                ),
                (
                    x_t,
                    conv_weights,
                    conv_state,
                    his,
                    state_indices,
                    query_start_loc,
                    bptr,
                    tptr,
                ),
                lambda: causal_conv1d_fn(
                    x_t,
                    conv_weights,
                    None,
                    activation=act,
                    conv_states=conv_state,
                    has_initial_state=his,
                    cache_indices=state_indices,
                    query_start_loc=query_start_loc,
                    metadata=attn_metadata,
                ),
            ).transpose(0, 1)
        elif front is None and attn_metadata.num_prefills > 0:
            mixed_vkq = causal_conv1d_fn(
                mixed_vkq.transpose(0, 1),
                conv_weights,
                None,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=attn_metadata.has_initial_state,
                cache_indices=state_indices,
                query_start_loc=query_start_loc,
                metadata=attn_metadata,
            ).transpose(0, 1)
        elif front is None:
            mixed_vkq = causal_conv1d_update(
                mixed_vkq,
                conv_state,
                conv_weights,
                None,
                self.activation,
                conv_state_indices=state_indices[: attn_metadata.num_decodes],
                validate_data=True,
            )
        # The decode kernel L2-normalizes q/k itself (same rsqrt(sum + 1e-6) as
        # l2norm_fwd, in fp32), saving two kernels per layer and step.
        if front is not None:
            value, key, query = front[:3]
        else:
            value, key, query = self._split_heads(
                mixed_vkq, l2norm_qk=attn_metadata.num_prefills > 0, pdl=pdl
            )
        num_tokens = query.size(0)

        if attn_metadata.num_prefills > 0:
            gates = None
            decay = beta = None
            if MIXED_FAST:
                # -exp(A_log) is a per-layer constant: the same two kernels,
                # run once instead of once per step (dropped by load_weights).
                neg_exp_a = self.__dict__.get("_snv_neg_exp_a")
                if neg_exp_a is None:
                    neg_exp_a = self._snv_neg_exp_a = -self.A_log.float().exp()
                dt_bias = self.dt_bias.float()
                if front is not None:
                    gates = front[3]
                elif GATES_FAST and _LAUNCH_REPLAY:
                    nh = self.num_householder
                    gates = _snv_replay.run(
                        (
                            "gates",
                            _rl(a),
                            _rl(b),
                            _rl(dt_bias),
                            _rl(neg_exp_a),
                            nh,
                            pdl,
                        ),
                        (a, b, dt_bias, neg_exp_a),
                        lambda: gdp_gates(a, b, dt_bias, neg_exp_a, nh, pdl=pdl),
                    )
                elif GATES_FAST:
                    # g and beta in one kernel (gdp_gates).
                    gates = gdp_gates(
                        a, b, dt_bias, neg_exp_a, self.num_householder, pdl=pdl
                    )
                if gates is None:
                    # One mixed-dtype add: bf16 -> fp32 (exact), then the same
                    # fp32 add as a.float() + dt_bias (fp32), in one kernel.
                    x = (
                        a + dt_bias
                        if dt_bias.dtype == torch.float32
                        else a.float() + dt_bias
                    )
                    decay = neg_exp_a * nn.functional.softplus(x)
            else:
                decay = -self.A_log.float().exp() * nn.functional.softplus(
                    a.float() + self.dt_bias.float()
                )
            if gates is None:
                beta = b.reshape(
                    num_tokens, self.num_householder, self.num_heads
                ).sigmoid()
            has_initial_state = attn_metadata.has_initial_state
            assert has_initial_state is not None
            # GDP prefill PDL: the gather and the zero fill in one PDL launch.
            # FP16 GDP state: the gather widens to float32 and zero fills in one
            # launch (a PDL launch with the lever), so FROST sees float32 states.
            if self._state16:
                initial_state = _s16.gather_rows(
                    ssm_state, state_indices, has_initial_state, pdl=pdl
                )
            else:
                initial_state = (
                    _gdp_pdl.gather_rows(ssm_state, state_indices, has_initial_state)
                    if pdl
                    else None
                )
            if initial_state is None:
                initial_state = ssm_state[state_indices].contiguous()
                if GDPIDX_FAST:
                    # round-3 levers (gdpidx): `x[bool_mask] = 0` dispatches to
                    # x.masked_fill_(mask with trailing unit dims, 0); call it.
                    fill_mask = metadata_cached(
                        attn_metadata,
                        "_snv_no_initial_state_fill",
                        has_initial_state,
                        lambda: (~has_initial_state).view(
                            (-1,) + (1,) * (initial_state.dim() - 1)
                        ),
                    )
                    initial_state.masked_fill_(fill_mask, 0)
                elif MIXED_FAST:
                    # ~has_initial_state is a step constant of the layer group.
                    no_initial_state = metadata_cached(
                        attn_metadata,
                        "_snv_no_initial_state",
                        has_initial_state,
                        lambda: ~has_initial_state,
                    )
                    initial_state[no_initial_state] = 0
                else:
                    initial_state[~has_initial_state] = 0
            checkpoint = (
                attn_metadata.checkpoint
                if self._exports_checkpoints or GDP_FORCE_SPLIT
                else None
            )
            split = (
                _gdp_checkpoint_split(checkpoint, query.device)
                if checkpoint is not None
                else None
            )
            if split is not None:
                assert checkpoint is not None
                return self._split_prefill(
                    _chunk_gated_delta_product(),
                    split,
                    checkpoint,
                    attn_metadata=attn_metadata,
                    raw_vkq=raw_vkq,
                    query=query,
                    key=key,
                    value=value,
                    g=decay.exp() if gates is None else gates[0],
                    beta=beta.float() if gates is None else gates[1],
                    initial_state=initial_state,
                    conv_state=conv_state,
                    ssm_state=ssm_state,
                    state_indices=state_indices,
                    query_start_loc=query_start_loc,
                    out=out,
                    pdl=pdl,
                )
            core_out, last_state = gdp_prefill(
                query,
                key,
                value,
                decay,  # type: ignore[arg-type]
                beta,  # type: ignore[arg-type]
                initial_state,
                query_start_loc,
                out,
                gates=gates,
            )
            if self._state16:
                self._s16_store(ssm_state, state_indices, last_state, pdl)
            elif pdl and _gdp_pdl.scatter_rows(ssm_state, state_indices, last_state):
                pass  # GDP prefill PDL: the final-state scatter in one PDL launch
            elif GDPIDX_FAST:
                # `x[idx] = v` (one index tensor) is x.index_put_((idx,), v).
                ssm_state.index_put_((state_indices,), last_state.to(ssm_state.dtype))
            else:
                ssm_state[state_indices] = last_state.to(ssm_state.dtype)
            return core_out

        # Decode applies the gating itself, so it takes the raw logits in the
        # model dtype -- unlike prefill, which consumes fp32 gates directly.
        num_decodes = attn_metadata.num_decodes
        if _GDP_NOCOPY:
            # CAKE takes dense gate rows (GDP no-copy passes views).
            b, a = b.contiguous(), a.contiguous()
        decode_indices = state_indices[:num_decodes].to(torch.int32)
        if self._state16:
            # FP16 GDP state: non-spec decode rows run the CUDA recurrence at
            # T = 1 (the verify's kernel and rounding) instead of CAKE.
            gated_delta_product_mtp = self._s16_decode_kernel()
        core_out, _ = gated_delta_product_mtp(
            q=query.reshape(num_decodes, 1, self.num_groups, self.key_head_dim),
            k=key.reshape(
                num_decodes, 1, self.num_householder, self.num_groups, self.key_head_dim
            ),
            v=value.reshape(
                num_decodes, 1, self.num_householder, self.num_heads, self.head_dim
            ),
            initial_state=ssm_state,
            initial_state_indices=decode_indices,
            A_log=self.A_log.float(),
            a=a.reshape(num_decodes, 1, self.num_heads),
            dt_bias=self.dt_bias.float(),
            b=b.reshape(num_decodes, 1, self.num_householder, self.num_heads),
            ssm_state_indices=decode_indices.unsqueeze(1),
            disable_state_update=False,
            use_qk_l2norm=True,  # q/k are not normalized above for decode
            output=None
            if out is None
            else out.view(num_decodes, 1, self.num_heads, self.head_dim),
            **self._s16_kwargs(ssm_state),
        )
        return core_out.reshape(num_tokens, self.num_heads, self.head_dim)

    def _s16_decode_kernel(self) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
        """FP16 GDP state: the CUDA recurrence for non-spec decode rows."""
        fn = _GDP_RECUR_KERNELS.get(_GDP_RECUR)
        if fn is None:
            from vllm.models.nemotron_shortcut.nvidia.gdp_recur import spec_kernel

            fn = _GDP_RECUR_KERNELS[_GDP_RECUR] = spec_kernel(_GDP_RECUR)
        return fn

    def _s16_store(
        self,
        ssm_state: torch.Tensor,
        slots: torch.Tensor,
        states: torch.Tensor,
        pdl: bool,
    ) -> None:
        """FP16 GDP state: ``ssm_state[slots] = states`` (float32 rows) rounded
        into the float16 pool (a PDL launch with the prefill PDL lever)."""
        seed = self._s16_seed(ssm_state)
        _s16.scatter_rows(ssm_state, slots, states, seed, self._s16_rounds, pdl=pdl)

    def _export_checkpoints(
        self,
        checkpoint: MambaPrefillCheckpointMetadata,
        *,
        raw_vkq: torch.Tensor,
        conv_state: torch.Tensor,
        query_start_loc: torch.Tensor,
        last_1: torch.Tensor,
        ssm_state: torch.Tensor,
        rows: torch.Tensor | None = None,
        pdl: bool = False,
    ) -> None:
        """Publish each checkpoint: the state there (``last_1``, one row per
        non-spec row, or row ``rows[i]`` for row i) and the conv window before
        it. ``pdl``: the export kernel launches with PDL (gdp_pdl.py)."""
        if self._state16:
            # FP16 GDP state: the conv windows as before (the exporter without
            # recurrent buffers), the float32 states rounded into the pool.
            self._checkpoint_exporter.export(
                checkpoint,
                raw_qkv=raw_vkq,
                conv_state=conv_state,
                cu_seqlens=query_start_loc,
                pdl=pdl,
            )
            _s16.export_rows(
                ssm_state,
                checkpoint.state_indices,
                checkpoint.checkpoint_offsets,
                last_1,
                rows,
                self._s16_seed(ssm_state),
                self._s16_rounds,
                pdl=pdl,
            )
            return
        if _LAUNCH_REPLAY:
            exporter = self._checkpoint_exporter
            offs, cidx = checkpoint.checkpoint_offsets, checkpoint.state_indices
            _snv_replay.run(
                (
                    "export",
                    _rl(raw_vkq),
                    _rl(conv_state),
                    _rl(query_start_loc),
                    _rl(last_1),
                    _rl(ssm_state),
                    _rl(offs),
                    _rl(cidx),
                    exporter.state_len,
                    _rl(rows),
                    pdl,
                ),
                (
                    raw_vkq,
                    conv_state,
                    last_1,
                    ssm_state,
                    query_start_loc,
                    offs,
                    cidx,
                    rows,
                ),
                lambda: exporter.export(
                    checkpoint,
                    raw_qkv=raw_vkq,
                    conv_state=conv_state,
                    cu_seqlens=query_start_loc,
                    recurrent_checkpoint=last_1,
                    recurrent_state=ssm_state,
                    recurrent_rows=rows,
                    pdl=pdl,
                ),
            )
        else:
            self._checkpoint_exporter.export(
                checkpoint,
                raw_qkv=raw_vkq,
                conv_state=conv_state,
                cu_seqlens=query_start_loc,
                recurrent_checkpoint=last_1,
                recurrent_state=ssm_state,
                recurrent_rows=rows,
                pdl=pdl,
            )

    def _series_prefill(
        self,
        split: GdpCheckpointSplit,
        checkpoint: MambaPrefillCheckpointMetadata,
        *,
        raw_vkq: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor,
        pdl: bool = False,
    ) -> torch.Tensor | None:
        """The checkpoint split as one whole-row FROST call whose after-block
        series holds each row's checkpoint state (gdp_series.py). None, with
        nothing written, when the series does not apply: an offset off the
        64-token cadence, a call FROST does not chain (the two calls are then
        as fast), or a graph cuDNN does not build. ``pdl``: gdp_pdl.py."""
        if split.series_rows is None:
            _gdp_series.count("off_cadence")
            return None
        if not _gdp_series.chains(
            initial_state.size(0),
            query.size(0),
            initial_state.size(1),
            self.num_householder,
            query.device,
        ):
            _gdp_series.count("no_chain")
            return None
        series = torch.empty(
            (split.series_cap,) + tuple(initial_state.shape[1:]),
            dtype=initial_state.dtype,
            device=query.device,
        )
        res = _gdp_series.gdp_prefill_series(
            query,
            key.flatten(0, 1),
            value.flatten(0, 1),
            g,
            beta.flatten(0, 1),
            self.num_householder,
            initial_state,
            query_start_loc,
            out,
            series,
        )
        if res is None:
            _gdp_series.count("build_failed")
            return None
        _gdp_series.count("series")
        # Export first, then the final states: a checkpoint slot that is also
        # the running slot ends with the final state, as in the split.
        # GDP prefill PDL: the export reads the series rows in place.
        self._export_checkpoints(
            checkpoint,
            raw_vkq=raw_vkq,
            conv_state=conv_state,
            query_start_loc=query_start_loc,
            last_1=series if pdl else series.index_select(0, split.series_rows),
            ssm_state=ssm_state,
            rows=split.series_rows if pdl else None,
            pdl=pdl,
        )
        if self._state16:
            self._s16_store(ssm_state, state_indices, res[1], pdl)
        elif not (pdl and _gdp_pdl.scatter_rows(ssm_state, state_indices, res[1])):
            ssm_state[state_indices] = res[1].to(ssm_state.dtype)
        return out

    def _split_prefill(
        self,
        gdp: Callable[..., tuple[torch.Tensor, torch.Tensor]],
        split: GdpCheckpointSplit,
        checkpoint: MambaPrefillCheckpointMetadata,
        *,
        attn_metadata: GDNAttentionMetadata | None = None,
        raw_vkq: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor | None,
        pdl: bool = False,
    ) -> torch.Tensor:
        """Prefill with internal checkpoints: the recurrence in two calls.

        Everything before the recurrence (conv, l2norm, gates) is per token and
        runs once over the whole query: a token's conv reads the same three
        inputs whether they come from the conv state or the query. Phase 1 is
        pass A's call, its returned states are the checkpoints; phase 2 is pass
        B's, started from them as stored in the cache. ``pdl``: gdp_pdl.py.
        """
        num_tokens = query.size(0)
        if out is None:
            out = query.new_empty((num_tokens, self.num_heads, self.head_dim))
        if _series_on():
            res = self._series_prefill(
                split,
                checkpoint,
                raw_vkq=raw_vkq,
                query=query,
                key=key,
                value=value,
                g=g,
                beta=beta,
                initial_state=initial_state,
                conv_state=conv_state,
                ssm_state=ssm_state,
                state_indices=state_indices,
                query_start_loc=query_start_loc,
                out=out,
                pdl=pdl,
            )
            if res is not None:
                return res
        tensors = (query, key, value, g, beta)

        def run(
            parts: tuple[torch.Tensor, ...],
            init: torch.Tensor,
            cu_seqlens: torch.Tensor,
            output: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            q, k, v, g_part, b = parts
            return gdp(
                q=q,
                k=k.flatten(0, 1),
                v=v.flatten(0, 1),
                g=g_part,
                beta=b.flatten(0, 1),
                num_householder=self.num_householder,
                initial_state=init,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=False,  # q/k are normalised above
                output=output,
            )

        n1 = split.num_tokens_1
        # Split gather: both phases' rows of the five tensors in one launch,
        # phase 2 from row n1p; the calls write a phase-ordered output that one
        # launch scatters back at the end (nothing reads `out` before).
        fused = (
            _gdp_splitgather.gather(split.tokens, n1, tensors, pdl=pdl)
            if _GDP_SPLIT_GATHER and split.tokens is not None
            else None
        )
        n1p = _gdp_splitgather.padded_n1(n1)
        if fused is not None:
            out_p = out.new_empty((n1p + num_tokens - n1, *out.shape[1:]))
            core_1, last_1 = run(
                tuple(t[:n1] for t in fused),
                initial_state,
                split.cu_seqlens_1,
                out_p[:n1],
            )
            if core_1.data_ptr() != out_p.data_ptr():
                out_p[:n1].copy_(core_1)
        elif split.tokens_1 is None:
            core_1, last_1 = run(
                tuple(t[:n1] for t in tensors),
                initial_state,
                split.cu_seqlens_1,
                out[:n1],
            )
        else:
            core_1, last_1 = run(
                tuple(t.index_select(0, split.tokens_1) for t in tensors),
                initial_state,
                split.cu_seqlens_1,
                None,
            )
            out.index_copy_(0, split.tokens_1, core_1)
        last_1 = last_1.contiguous()
        # Final states of the rows without a checkpoint; the checkpointed rows'
        # running slots are overwritten by phase 2.
        if self._state16:
            self._s16_store(ssm_state, state_indices, last_1, pdl)
        elif not (pdl and _gdp_pdl.scatter_rows(ssm_state, state_indices, last_1)):
            ssm_state[state_indices] = last_1.to(ssm_state.dtype)
        # Publish each checkpoint: phase 1's state there and the conv window
        # before it. Skips rows without one and null slots.
        self._export_checkpoints(
            checkpoint,
            raw_vkq=raw_vkq,
            conv_state=conv_state,
            query_start_loc=query_start_loc,
            last_1=last_1,
            ssm_state=ssm_state,
            pdl=pdl,
        )
        # Pass B would read the checkpoint back from the cache, i.e. in the
        # cache dtype. FP16 GDP state: the continuation inside one prefill
        # stays float32 (never rounded); only the published checkpoint is.
        rec_dtype = torch.float32 if self._state16 else ssm_state.dtype
        init_2 = (
            _gdp_pdl.gather_rows(last_1, split.rows_2)
            if pdl and last_1.dtype == rec_dtype
            else None
        )
        if init_2 is None:
            init_2 = last_1.index_select(0, split.rows_2).to(rec_dtype)
        if fused is not None:
            assert split.tokens is not None
            out_2 = out_p[n1p:]
            core_2, last_2 = run(
                tuple(t[n1p:] for t in fused),
                init_2,
                split.cu_seqlens_2,
                out_2,
            )
            if core_2.data_ptr() != out_2.data_ptr():
                out_2.copy_(core_2)
            if not _gdp_splitgather.scatter(split.tokens, n1, out_p, out, pdl=pdl):
                out.index_copy_(0, split.tokens_1, out_p[:n1])
                out.index_copy_(0, split.tokens_2, out_2)
        elif split.tokens_2 is None:
            # Pass B's inputs were fresh (512-byte aligned) allocations; a tail
            # slice keeps that alignment when n1 is a multiple of the block
            # (one prefill row). Otherwise copy, so the kernel sees the same
            # alignment as pass B did (16-byte align: copy only below 16
            # bytes, the kernel's results do not depend on more).
            out_2 = out[n1:]
            core_2, last_2 = run(
                tuple(_fresh_aligned(t[n1:]) for t in tensors),
                init_2,
                split.cu_seqlens_2,
                out_2 if out_2.data_ptr() % _GDP_IN_ALIGN == 0 else None,
            )
            if core_2.data_ptr() != out_2.data_ptr():
                out_2.copy_(core_2)
        else:
            core_2, last_2 = run(
                tuple(t.index_select(0, split.tokens_2) for t in tensors),
                init_2,
                split.cu_seqlens_2,
                None,
            )
            out.index_copy_(0, split.tokens_2, core_2)
        if MIXED_FAST and attn_metadata is not None:
            # The checkpointed rows' slots: a step constant of the layer group.
            rows_2_slots = metadata_cached(
                attn_metadata,
                "_snv_rows_2_slots",
                split,
                lambda: state_indices.index_select(0, split.rows_2),
            )
        else:
            rows_2_slots = state_indices.index_select(0, split.rows_2)
        if self._state16:
            self._s16_store(ssm_state, rows_2_slots, last_2, pdl)
        elif not (pdl and _gdp_pdl.scatter_rows(ssm_state, rows_2_slots, last_2)):
            ssm_state[rows_2_slots] = last_2.to(ssm_state.dtype)
        return out


def nemotron_shortcut_gdp(
    mixed_vkq: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_out: torch.Tensor,
    layer_name: str,
) -> None:
    self = get_forward_context().no_compile_layers[layer_name]
    if _sidechain.ON:
        # A shortcut-MoE block's side chain runs beside this eager op in mixed steps.
        with _sidechain.region(layer_name, mixed_vkq.shape[0]):
            self._forward(mixed_vkq, b, a, core_out)
        return
    self._forward(mixed_vkq, b, a, core_out)


direct_register_custom_op(
    op_name="nemotron_shortcut_gdp",
    op_func=nemotron_shortcut_gdp,
    mutates_args=["core_out"],
)
