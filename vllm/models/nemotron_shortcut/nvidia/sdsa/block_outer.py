# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-outer ("packed", `BLHNC`) KV cache layout of SDSA + GDP models.

Each block is one row that holds every SDSA layer's core page, then every
indexer page; a GDP group's block holds several GDP states at their own size
in the same row. A GDP state thus fills a share of the whole row instead of
one core page, which leaves no indexer region unused (today's `LBHNC` layout,
where a GDP block only uses the core regions).

Ported from Roi Garnett's block-outer KV work, where it is
Nemotron Shortcut's default. Here it is opt-in: `VLLM_SDSA_BLOCK_OUTER=1`
(default off keeps today's `LBHNC`). `block_outer_kv_supported` falls back to
`LBHNC` where block-outer does not work (DCP, PP, HiSparse, KV connectors that
need another layout). Unlike the original, NVFP4 core K/V is supported: its
kernel pages ([K | V] head slots of 64 tokens, each its values then scales)
sit whole and side by side in the row (`map_kv_cache_to_kernel_blocks`), so
every SDSA kernel reads and writes the same bytes per kernel page as today.
"""

import math

import torch

from vllm import envs
from vllm.config import VllmConfig
from vllm.config.cache import _layout_from_name
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_layout import KVCacheLayout

logger = init_logger(__name__)

# Layer types (`layer_types` in the text config) by the cache they hold.
SDSA_LAYER_TYPES = ("full_attention", "shortcut_moe_attn")
GDP_LAYER_TYPES = ("linear_attention", "shortcut_moe_gdp")
# Tokens per SDSA kernel page (`sdsa.prefill.PAGE`, without its imports).
KERNEL_PAGE_TOKENS = 64
# GDP states per block row: Kimi K3's `packed_dsa_block_size` rule (8 per row,
# internal notes s1). With the 1,536-token prefix-hit unit it gives B 3,072
# (98% of each GDP row used); the original branch rule (cdiv(G, cdiv(G, S)) = 10
# for 40 GDP and 13 SDSA layers) would give B 4,608 (82%) on that grid.
STATES_PER_ROW = 8


def num_mtp_sdsa_layers(vllm_config: VllmConfig) -> int:
    """SDSA layers of a Nemotron Shortcut MTP draft head, which share the
    target's attention group: one block, or one per predict step."""
    spec_config = vllm_config.speculative_config
    draft = spec_config.draft_model_config if spec_config is not None else None
    if draft is None or draft.hf_config.model_type != "nemotron_shortcut_mtp":
        return 0
    config = draft.hf_text_config
    if getattr(config, "mtp_use_repeated_layer", False):
        return 1
    return getattr(config, "num_nextn_predict_layers", 1)


def num_sdsa_and_gdp_layers(vllm_config: VllmConfig) -> tuple[int, int]:
    """The whole model's SDSA and GDP layer counts, on every PP stage alike."""
    config = vllm_config.model_config.hf_text_config
    layer_types = list(getattr(config, "layer_types", None) or ())
    num_gdp = sum(t in GDP_LAYER_TYPES for t in layer_types)
    if getattr(config, "index_topk", None) is None:
        # Without SDSA, the attention layers are plain full attention.
        return 0, num_gdp
    num_sdsa = sum(t in SDSA_LAYER_TYPES for t in layer_types)
    return num_sdsa + num_mtp_sdsa_layers(vllm_config), num_gdp


def _fall_back(reason: str) -> bool:
    logger.warning_once(
        "Nemotron Shortcut uses the LBHNC KV cache layout instead of block-outer "
        "BLHNC: %s.",
        reason,
    )
    return False


def block_outer_kv_supported(vllm_config: VllmConfig) -> bool:
    """Whether the model's KV cache is block-outer (`BLHNC`).

    The single source of truth for the block size (`packed_sdsa_block_size`),
    the layouts the SDSA core declares (`sdsa_attention_backend`) and the
    grouping. It runs before the engine core resolves the layout, so it
    predicts that resolution, and gives the same answer for the target's and
    the draft's config (the draft's only differs in its overrides):
    - a resolved layout wins;
    - `VLLM_KV_CACHE_LAYOUT` overrides the default (off: `VLLM_SDSA_BLOCK_OUTER`);
    - NVFP4 core K/V (two head slots) is block-outer too: its kernel pages
      stay whole (`map_kv_cache_to_kernel_blocks`, `writes_kernel_block_slots`);
    - PP: a stage's row holds only its own SDSA layers, which may not fit the
      GDP states the block is sized for;
    - DCP: the kernel-page slots come from global positions, which a DCP
      rank's local block table does not address;
    - HiSparse: it owns the grouping (and refuses SdsaKVCacheGrouping anyway);
    - a KV connector that asks for another layout gets it (NIXL and
      OffloadingConnector ask for `LBHNC`).
    Models without both SDSA and GDP layers have nothing to pack. Off unless
    `VLLM_SDSA_BLOCK_OUTER=1` (or a resolved / requested BLHNC layout).
    """
    num_sdsa, num_gdp = num_sdsa_and_gdp_layers(vllm_config)
    if not (num_sdsa and num_gdp):
        return False
    cache_config = vllm_config.cache_config
    if cache_config.kv_cache_layout is not None:
        return cache_config.get_resolved_kv_cache_layout() == KVCacheLayout.BLHNC
    requested = envs.VLLM_KV_CACHE_LAYOUT
    if requested is not None and _layout_from_name(requested) != KVCacheLayout.BLHNC:
        return False
    if requested is None and not envs.VLLM_SDSA_BLOCK_OUTER:
        return False
    parallel_config = vllm_config.parallel_config
    if parallel_config.pipeline_parallel_size > 1:
        return _fall_back("a PP stage's row holds only some SDSA layers")
    if parallel_config.decode_context_parallel_size > 1:
        return _fall_back("DCP shards the positions its kernel-page slots need")
    if vllm_config.attention_config.hisparse_config is not None:
        return _fall_back("HiSparse lays out its own KV cache")
    if requested is not None:
        return True
    if vllm_config.kv_transfer_config is not None:
        from vllm.distributed.kv_transfer.kv_connector.utils import (
            get_kv_connector_cache_layout,
        )

        connector_layout = get_kv_connector_cache_layout(vllm_config)
        if (
            connector_layout is not None
            and _layout_from_name(connector_layout) != KVCacheLayout.BLHNC
        ):
            return _fall_back(f"the KV connector requires {connector_layout}")
    return True


def packed_block_size(
    num_sdsa: int,
    num_gdp: int,
    core_bytes_per_token: int,
    indexer_bytes_per_token: int,
    state_bytes: int,
    alignment: int,
) -> int:
    """The smallest block whose SDSA row holds a GDP group's states.

    As Kimi K3's `packed_dsa_block_size`, a row holds `STATES_PER_ROW` states
    (or every GDP layer's, if fewer). The planner (`_get_packed_kv_cache_groups`)
    caps a GDP group at the states the unpadded row holds, so the unpadded row
    must hold them. The block is whole kernel pages and a multiple of
    `alignment`; the planner pads the row to whole core and indexer kernel
    pages (each spec's `block_stride_alignment`).
    """
    states_per_row = min(STATES_PER_ROW, num_gdp)
    row_bytes_per_token = num_sdsa * (core_bytes_per_token + indexer_bytes_per_token)
    step = math.lcm(alignment, KERNEL_PAGE_TOKENS)
    return step * cdiv(states_per_row * state_bytes, step * row_bytes_per_token)


def indexer_bytes_per_token(vllm_config: VllmConfig) -> int:
    """Bytes per key the block is sized for: the smallest indexer format of
    the model, so the row holds its GDP states whatever each layer uses.

    The format follows `get_sdsa_config`, which needs the indexer's key
    projection for "auto", so it is read from this worker's SDSA layers. These
    may differ (e.g. an MTP head the quantization skips keeps BF16 keys), and
    the planner pads the row to every format's kernel page. Without any (no
    SDSA layer built in this process), it takes the config's explicit
    `sdsa_indexer_dtype`, else the smallest format SDSA has.
    """
    from vllm.config.vllm import get_layers_from_vllm_config
    from vllm.models.nemotron_shortcut.nvidia.sdsa.attention import SdsaIndexerCache
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import INDEXER_FORMATS

    dtypes = {
        layer.sdsa_config.indexer_dtype
        for layer in get_layers_from_vllm_config(vllm_config, SdsaIndexerCache).values()
    }
    if not dtypes:
        config = vllm_config.model_config.hf_text_config
        dtypes = {getattr(config, "sdsa_indexer_dtype", "auto")}
    if "auto" in dtypes:
        dtypes = set(INDEXER_FORMATS)
    return min(sum(INDEXER_FORMATS[dtype][1:]) for dtype in dtypes)


def packed_sdsa_block_size(
    vllm_config: VllmConfig,
    core_bytes_per_token: int,
    state_bytes: int,
    alignment: int,
) -> int | None:
    """`get_packed_hybrid_block_size` of Nemotron Shortcut, or None for its
    `LBHNC` layout, whose block size the platform sets from one core page.

    `state_bytes` is this TP rank's GDP state, so the block shrinks with TP:
    the SDSA caches (one replicated K/V head, and the indexer) do not shard.
    """
    if not block_outer_kv_supported(vllm_config):
        return None
    num_sdsa, num_gdp = num_sdsa_and_gdp_layers(vllm_config)
    return packed_block_size(
        num_sdsa,
        num_gdp,
        core_bytes_per_token,
        indexer_bytes_per_token(vllm_config),
        state_bytes,
        alignment,
    )


def _map_head_slot_pages(
    self, kv_cache: torch.Tensor, kernel_rows: int
) -> torch.Tensor:
    """Kernel blocks of a packed token cache with several head slots per
    page (e.g. NVFP4 K/V: a K and a V slot), for a backend that writes at
    kernel-block slots: each kernel block is one whole `[H, kernel_rows, C]`
    page, as a layer-compact layout splits the cache, and a manager block's
    page holds its kernel blocks side by side. Nothing else addresses the
    manager view's head-major order (`map_kv_cache_to_manager_blocks` gives
    the page as plain rows), so every kernel reads and writes the same
    bytes per kernel block as with layer-compact kernel blocks."""
    spec = self.kv_cache_spec
    heads, rows, width = kv_cache.shape[1:]
    page_stride = heads * kernel_rows * width
    if (
        kv_cache.stride()[1:] != (rows * width, width, 1)
        or rows % kernel_rows
        or spec.page_size_bytes != heads * rows * width * kv_cache.element_size()
        or kv_cache.stride(0) % page_stride
    ):
        raise ValueError(
            f"{self.backend.get_name()}: cannot split a packed "
            f"{tuple(kv_cache.shape)} cache with strides {kv_cache.stride()} "
            f"into whole {kernel_rows}-token kernel blocks"
        )
    self.kernel_block_stride = kv_cache.stride(0) // page_stride
    self.kernel_head_slot_pages = True
    num_pages = (kv_cache.shape[0] - 1) * self.kernel_block_stride + (
        rows // kernel_rows
    )
    return kv_cache.as_strided(
        (num_pages, heads, kernel_rows, width),
        (page_stride, kernel_rows * width, width, 1),
    )
