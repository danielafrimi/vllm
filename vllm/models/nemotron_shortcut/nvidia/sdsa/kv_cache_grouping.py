# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA's KV cache grouping requirement.

An SDSA layer has two caches: its core's K/V cache (`<layer>.core`) and its
indexer's key cache (`<layer>.indexer.cache`). The indexer selects keys by
position and maps them to core cache slots through its own block table, so the
two must share one KV cache group (one block table, one block size). A model
with SDSA layers inherits SdsaKVCacheGrouping, which adds each indexer cache to
its core's group.
"""

from vllm import envs
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import SupportsKVCacheGrouping
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig, MambaSpec

# Suffixes of an SDSA layer's cache names (SdsaAttention's prefix + suffix).
SDSA_CORE_SUFFIX = ".core"
SDSA_INDEXER_SUFFIX = ".indexer"
SDSA_INDEXER_CACHE_SUFFIX = f"{SDSA_INDEXER_SUFFIX}.cache"


class SdsaKVCacheGrouping(SupportsKVCacheGrouping):
    """vLLM's default KV cache grouping, with each SDSA indexer cache in its
    core's group."""

    @classmethod
    def get_kv_cache_groups(
        cls,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

        others = {
            name: config
            for name, config in layer_configs.items()
            if not name.endswith(SDSA_INDEXER_CACHE_SUFFIX)
        }
        indexers = {
            name: config
            for name, config in layer_configs.items()
            if name.endswith(SDSA_INDEXER_CACHE_SUFFIX)
        }
        layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
        if layout.is_block_outermost:
            # A block-outer row packs a group's pages side by side, so the
            # indexers group with their cores and size the row with them (the
            # GDP groups take as many states as that row holds). Listed after
            # the cores, they follow the cores in the row.
            groups = get_kv_cache_groups(vllm_config, others | indexers)
        else:
            if envs.VLLM_SDSA_BLOCK_OUTER:
                # Block-outer was asked for but resolved to this layout.
                _check_layer_compact_pages(layer_configs, layout.name)
            groups = get_kv_cache_groups(vllm_config, others)
            for group in groups:
                # After the cores, so that the cores keep the regions that they
                # share with the layers of the other groups.
                for name in _indexers_of(group):
                    group.kv_cache_specs[name] = layer_configs[name].spec
        for group in groups:
            for name in _indexers_of(group):
                config = layer_configs[name]
                assert (
                    name in group.kv_cache_specs
                    and config.manager_config == group.manager_config
                    and config.spec.block_size == group.block_size
                    and config.spec.dcp_sharded == group.dcp_sharded
                ), f"{name} cannot share its core's block table"
        return groups


def _check_layer_compact_pages(
    layer_configs: dict[str, KVCacheLayerConfig], layout: str
) -> None:
    """A layer-compact layout overlays each GDP state on one core page, so the
    block must have been sized for it (`block_outer_kv_supported` predicted
    this layout), not for block-outer rows."""
    core_pages = {
        config.spec.page_size_bytes
        for name, config in layer_configs.items()
        if name.endswith(SDSA_CORE_SUFFIX)
    }
    state_pages = {
        config.spec.page_size_bytes
        for config in layer_configs.values()
        if isinstance(config.spec, MambaSpec)
    }
    if core_pages and state_pages and state_pages != core_pages:
        raise ValueError(
            f"The KV cache layout resolved to {layout}, but the block size was "
            "sized for block-outer rows: GDP state pages "
            f"{sorted(state_pages)} B do not match the SDSA core pages "
            f"{sorted(core_pages)} B. block_outer_kv_supported must predict the "
            "resolved layout (e.g. set VLLM_KV_CACHE_LAYOUT for target and draft)."
        )


def _indexers_of(group: KVCacheGroup) -> list[str]:
    """The indexer caches of the group's SDSA cores."""
    return [
        name.removesuffix(SDSA_CORE_SUFFIX) + SDSA_INDEXER_CACHE_SUFFIX
        for name in group.layer_names
        if name.endswith(SDSA_CORE_SUFFIX)
    ]
