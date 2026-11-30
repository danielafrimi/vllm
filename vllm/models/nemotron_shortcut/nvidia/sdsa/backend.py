# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from dataclasses import dataclass, field, replace
from typing import ClassVar

import numpy as np
import torch

from vllm import _custom_ops as ops
from vllm import envs
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_dcp_world_size_and_rank
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.models.nemotron_shortcut.nvidia.mixed_fast import (
    FMHA_FAST,
    SparseDecodeLauncher,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa import dcp_graphs
from vllm.models.nemotron_shortcut.nvidia.sdsa.dcp import (
    DcpPrefillGather,
    build_prefill_gather,
    core_page_regions,
    dcp_local_lengths,
    gather_prefill_pages,
    get_sdsa_dcp_comm,
    prefill_gather_buffers,
    prefill_gather_capacity,
    prefill_gather_rounds,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.block_outer import (
    block_outer_kv_supported,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.flashinfer_ops import (
    has_nvfp4_kv_conversion,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import (
    GROUP_UNION_MASKS_KERNEL,
    PAGE,
    SdsaConfig,
    SdsaPrefillPlan,
    _fused,
    _sample_capacity,
    _sample_offsets,
    union_columns,
    union_group,
)
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import (
    async_tensor_h2d,
    nvfp4_kv_cache_full_dim,
    nvfp4_split_data_scale,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    KVCacheSpec,
    is_quantized_kv_cache,
)
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)


def _snv_compact(fn, kv, scales, *args, **kw):
    """compact_nvfp4_kv_cache(kv, scales, *args, **kw), replayed per layout."""
    from vllm.models.nemotron_shortcut.nvidia.mixed_fast import TRITON_V2

    if not TRITON_V2 or scales is None:
        return fn(kv, scales, *args, **kw)
    from vllm.models.nemotron_shortcut.nvidia import launch_replay as replay

    names = (
        "out",
        "block_tables",
        "seq_lens",
        "scratch",
        "bitmap",
        "group_dense",
        "lengths",
    )
    tensors = tuple(kv) + tuple(scales) + tuple(args) + tuple(kw.get(n) for n in names)
    if not all(t is None or isinstance(t, torch.Tensor) for t in tensors):
        return fn(kv, scales, *args, **kw)
    scalars = tuple(
        sorted(
            (n, v)
            for n, v in kw.items()
            if not isinstance(v, torch.Tensor) and v is not None
        )
    )
    key = ("compact", len(args), scalars) + tuple(replay.layout(t) for t in tensors)
    return replay.run(key, tensors, lambda: fn(kv, scales, *args, **kw))


SDSA_CORE_HEAD_SIZE = 256
# DCP's prefill gather (sdsa/dcp.py): its buffers hold pages of the NVFP4
# core cache, the largest SDSA page (the indexer's pages reuse them).
DCP_GATHER_PAGE_BYTES = 2 * PAGE * nvfp4_kv_cache_full_dim(SDSA_CORE_HEAD_SIZE)

# Block-outer first: a block row then packs every layer's pages with the GDP
# states, so no layer's page is padded to a GDP state. The SDSA kernels address
# 64-key pages through block tables with any page stride, so a block's pages
# need not sit next to each other, and the layers write at kernel-page slots
# (`writes_kernel_block_slots`), so vLLM can split a packed block into them.
SDSA_KV_CACHE_LAYOUTS = (KVCacheLayout.BLHNC, KVCacheLayout.LBHNC)


def _is_block_outer(vllm_config: VllmConfig) -> bool:
    """Whether the layout may put other layers' pages between an SDSA cache's
    blocks: block-outermost, as resolved (block_outer_kv_supported predicts it
    before). Each cache's kernel pages then have ids of their own, which the
    manager's slots do not address and which differ between the core and the
    indexer."""
    cache_config = vllm_config.cache_config
    if cache_config.kv_cache_layout is None:
        return block_outer_kv_supported(vllm_config)
    return cache_config.get_resolved_kv_cache_layout().is_block_outermost


@triton.jit
def _kernel_page_slots_kernel(
    out,
    out_len,
    slot_mapping,
    num_tokens,
    query_start_loc,
    seq_lens,
    num_requests,
    block_table,
    table_stride,
    table_width,
    PAGE_SIZE: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_step = token < num_tokens
    slot = tl.load(slot_mapping + token, mask=in_step, other=-1)
    # The token's request: the number of requests that end at or before it.
    low = tl.zeros([BLOCK], dtype=tl.int32)
    high = tl.zeros([BLOCK], dtype=tl.int32) + num_requests
    for _ in tl.static_range(SEARCH_STEPS):
        middle = (low + high) // 2
        searching = low < high
        end = tl.load(query_start_loc + middle + 1, mask=searching, other=0)
        before = searching & (end <= token)
        low = tl.where(before, middle + 1, low)
        high = tl.where(searching & ~before, middle, high)
    request = tl.minimum(low, num_requests - 1).to(tl.int64)
    valid = in_step & (slot >= 0) & (num_requests > 0)
    end = tl.load(query_start_loc + request + 1, mask=valid, other=0)
    position = tl.load(seq_lens + request, mask=valid, other=0) - end + token
    position = tl.minimum(tl.maximum(position, 0), PAGE_SIZE * table_width - 1)
    page = tl.load(
        block_table + request * table_stride + position // PAGE_SIZE,
        mask=valid,
        other=0,
    )
    kernel_slot = page.to(tl.int64) * PAGE_SIZE + position % PAGE_SIZE
    tl.store(out + token, tl.where(valid, kernel_slot, -1), mask=token < out_len)


def kernel_page_slots(
    slot_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    out: torch.Tensor,
    max_requests: int | None = None,
) -> torch.Tensor:
    """The step's tokens' slots in the kernel pages of PAGE tokens that
    `block_table` addresses, in `out` (-1 where `slot_mapping` is -1, and past
    the step's tokens, which a CUDA graph captured over more rows writes).

    Block-outer, kernel page j of manager block b is b * stride + j, with the
    cache's own stride, so manager slot b * block_size + o is kernel slot
    (b * stride + o // PAGE) * PAGE + o % PAGE. It is taken here from the
    token's position (seq_lens and query_start_loc place it, as for the reads)
    through the block table, which holds the stride; with the manager's own
    pages (stride block_size // PAGE) it is the manager slot. On the GPU it is
    one launch (`max_requests` bounds the requests); elsewhere torch ops."""
    num_tokens, num_requests = len(slot_mapping), len(query_start_loc) - 1
    assert num_tokens <= len(out)
    if out.is_cuda:
        max_requests = max(max_requests or 0, num_requests)
        block = 1024
        _kernel_page_slots_kernel[(triton.cdiv(len(out), block),)](
            out,
            len(out),
            slot_mapping,
            num_tokens,
            query_start_loc,
            seq_lens,
            num_requests,
            block_table,
            block_table.stride(0),
            block_table.shape[1],
            PAGE_SIZE=PAGE,
            SEARCH_STEPS=max_requests.bit_length(),
            BLOCK=block,
        )
        return out[:num_tokens]
    return _kernel_page_slots_torch(
        slot_mapping, query_start_loc, seq_lens, block_table, out
    )


def _kernel_page_slots_torch(
    slot_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """kernel_page_slots in torch ops: its reference."""
    num_tokens, num_requests = len(slot_mapping), len(query_start_loc) - 1
    assert num_tokens <= len(out)
    # A CUDA graph captured over more rows writes none past the step's.
    out[num_tokens:].fill_(-1)
    slots = out[:num_tokens]
    if not num_tokens or not num_requests:
        return slots.fill_(-1)
    token = torch.arange(num_tokens, dtype=query_start_loc.dtype, device=out.device)
    # A token's request: the requests ending at or before it come first.
    request = torch.searchsorted(query_start_loc[1:], token, right=True)
    request.clamp_(max=num_requests - 1)  # padding past the last request
    position = (seq_lens[request] - query_start_loc[request + 1] + token).long()
    position.clamp_(min=0, max=PAGE * block_table.shape[1] - 1)
    page = block_table[request, position // PAGE].long()
    slots.copy_(page * PAGE + position % PAGE)
    return slots.masked_fill_(slot_mapping < 0, -1)


class SdsaIndexerBackend(AttentionBackend):
    """The indexer's key cache: packed NVFP4 keys and their scales."""

    writes_kernel_block_slots: ClassVar[bool] = True

    @staticmethod
    def get_name() -> str:
        return "NEMOTRON_SHORTCUT_SDSA_INDEXER"

    @staticmethod
    def get_builder_cls() -> type[AttentionMetadataBuilder]:
        return SdsaIndexerMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        return [PAGE]

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return False

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return SDSA_KV_CACHE_LAYOUTS


@dataclass
class SdsaPagesMetadata(AttentionMetadata):
    """A step's token count, each request's pages of one cache (the indexer's
    or the core's) in kernel pages of PAGE tokens, and the slots of that cache
    to write the step's tokens at (-1: none). Under a block-outer layout
    (`block_outer`) the two caches' pages have different ids, so the core maps
    the indexer's selected keys to its slots with its own pages; otherwise the
    two tables are equal and the slots are the slot mapping's."""

    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    block_outer: bool
    # Block-outer: the tensors `slot_mapping` was derived from (the step's slot
    # mapping, query_start_loc, seq_lens and this cache's block table), views
    # of persistent buffers a draft decode step refreshes in place, so
    # update_draft_decode_metadata can derive its slots again.
    slot_sources: tuple[torch.Tensor, ...] | None = field(default=None, kw_only=True)


class SdsaPagesMetadataBuilder(AttentionMetadataBuilder[SdsaPagesMetadata]):
    # CUDA graphs for pure-decode steps, speculative ones included.
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    # AttentionMetadataBuilder declares __init__ abstract.
    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # The SDSA builders refresh draft decode metadata in place
        # (update_draft_decode_metadata), so MTP records all draft decode steps
        # in one CUDA graph. Nothing here changes between draft decode steps
        # (the token count is the batch shape's; the speculator maps the block
        # table into the persistent kernel table before it replays the graph).
        self.supports_draft_decode_metadata_update = True
        self.block_outer = _is_block_outer(vllm_config)
        if self.block_outer:
            # Persistent, as the runner's slot mappings: CUDA graphs read them.
            self.slot_mapping = torch.full(
                (vllm_config.scheduler_config.max_num_batched_tokens,),
                -1,
                dtype=torch.int64,
                device=device,
            )

    def kernel_page_slots(self, common: CommonAttentionMetadata) -> torch.Tensor:
        """The step's tokens' slots in this cache (kernel_page_slots) if
        block-outer, else the slot mapping's."""
        if not self.block_outer:
            return common.slot_mapping
        return self._kernel_page_slots(*self.slot_sources(common))

    def slot_sources(
        self, common: CommonAttentionMetadata
    ) -> tuple[torch.Tensor, ...] | None:
        """Block-outer: what kernel_page_slots derives this cache's slots from."""
        if not self.block_outer:
            return None
        return (
            common.slot_mapping,
            common.query_start_loc,
            common.seq_lens,
            common.block_table_tensor,
        )

    def _kernel_page_slots(self, *sources: torch.Tensor) -> torch.Tensor:
        return kernel_page_slots(
            *sources,
            out=self.slot_mapping,
            max_requests=self.vllm_config.scheduler_config.max_num_seqs,
        )

    def _update_draft_slots(self, metadata: SdsaPagesMetadata) -> None:
        """Block-outer: a draft decode step's slots, from its refreshed slot
        mapping and lengths (one launch, recorded by the step's CUDA graph)."""
        if metadata.block_outer:
            assert metadata.slot_sources is not None
            self._kernel_page_slots(*metadata.slot_sources)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SdsaPagesMetadata:
        return SdsaPagesMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=self.kernel_page_slots(common_attn_metadata),
            block_outer=self.block_outer,
            slot_sources=self.slot_sources(common_attn_metadata),
        )

    def update_draft_decode_metadata(self, metadata: SdsaPagesMetadata) -> None:
        """Draft decode steps share this metadata (in-place prep); block-outer
        derives the step's kernel-page slots again."""
        assert self.supports_draft_decode_metadata_update
        self._update_draft_slots(metadata)


@dataclass
class SdsaIndexerMetadata(SdsaPagesMetadata):
    """Decode requests come first, `decode_rows` tokens each (1 + k with k
    drafts; unequal ones as one-row requests), with their pages in
    `block_table`; the prefill plan covers the rest of the batch. A decode
    request takes the dense or the fused selector (SdsaConfig.decode_fused):
    its length for the one it does not take is 0, and a selector that takes
    none has no lengths. `fused_ends` are its rows' ends in its 128-row tile.
    The step's query tokens go to query rows query_slots: decode tokens to
    their own rows, then prefill tokens to their rows in the plan's tiles.
    `table_rows` are the step's requests whose pages `block_table` holds, row
    by row, when unequal decodes are flattened (None: its first num_decodes),
    so that the core takes the same rows of its own pages."""

    num_decodes: int
    decode_rows: int
    table_rows: torch.Tensor | None
    query_slots: torch.Tensor
    token_requests: torch.Tensor
    dense_lens: torch.Tensor | None
    fused_lens: torch.Tensor | None
    fused_ends: torch.Tensor
    sample_offsets: torch.Tensor
    prefill: SdsaPrefillPlan | None
    # in-place prep: the decode requests' lengths `dense_lens` was copied from
    # (a view of the batch's seq_lens) when the decodes are of equal length,
    # so update_draft_decode_metadata can refresh it in place.
    decode_lengths: torch.Tensor | None = None
    # DCP (sdsa/dcp.py), else None. Every token is a decode row: `dense_lens`
    # holds each group's local key count, `dcp_row_lens` each row's (its
    # Top-K's), `dcp_group_requests` each group's row of `block_table`.
    dcp_row_lens: torch.Tensor | None = None
    dcp_group_requests: torch.Tensor | None = None
    # DCP with prefill requests: per gather round, its prefill plan (its
    # tokens and tile rows numbered from 0; `prefill` is the first round's),
    # its gather of their context into TP's paging, and its first token among
    # the step's prefill tokens; else None.
    dcp_rounds: list[tuple[SdsaPrefillPlan, DcpPrefillGather, int]] | None = None


def core_decode_table(
    core: SdsaPagesMetadata, indexer: SdsaIndexerMetadata
) -> torch.Tensor:
    """The decode rows' K/V pages, row by row as the indexer's `block_table`:
    the indexer's, unless block-outer gives the core its own (their rows)."""
    if not core.block_outer:
        return indexer.block_table
    if indexer.table_rows is None:
        return core.block_table[: indexer.num_decodes]
    return core.block_table[indexer.table_rows]


class SdsaIndexerMetadataBuilder(SdsaPagesMetadataBuilder):
    # The JIT warm-up of the union core needs the block table's width.
    requires_block_table_width = True

    def __init__(self, *args, block_table_width: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Under DCP vLLM drops the threshold to 1 unless the builder takes
        # varlen decodes; DCP's decode rows do (uniform or one-row groups), and
        # a threshold of 1 would make every verify request a prefill.
        self._init_reorder_batch_threshold(
            1, supports_spec_as_decode=True, supports_dcp_with_varlen=True
        )
        assert self.reorder_batch_threshold is not None
        config, device = self.vllm_config, self.device
        # Decode requests, or their tokens when flattened.
        rows = config.scheduler_config.max_num_seqs * self.reorder_batch_threshold
        self.token_requests = torch.zeros(rows, dtype=torch.int32, device=device)
        self.decode_slots = torch.arange(rows, dtype=torch.int64, device=device)
        self.dense_lens, self.fused_lens = torch.zeros(2, rows).to(self.token_requests)
        self.fused_ends = torch.zeros(rows, 128).to(self.token_requests)
        capacity = _sample_capacity(config.model_config.max_model_len)
        self.sample_offsets = _sample_offsets(capacity, device)
        self.heads = config.model_config.get_num_attention_heads(config.parallel_config)
        # The SDSA layers of a model share one config; their indexer caches,
        # this builder's layers, hold it.
        context = config.compilation_config.static_forward_context
        self.sdsa_config = context[self.layer_names[0]].sdsa_config
        # In place only with the dense decode selector, whose metadata is a copy
        # of the lengths; the fused one redraws its sample offsets from OS
        # entropy on the host every build.
        self.supports_draft_decode_metadata_update = (
            self.sdsa_config.fused("decode") is False
        )
        self.dcp_world, self.dcp_rank = get_dcp_world_size_and_rank(
            config.parallel_config.decode_context_parallel_size > 1
            and self.kv_cache_spec.dcp_sharded
        )
        if self.dcp_world > 1:
            if self.sdsa_config.fused("decode") is not False:
                raise NotImplementedError("SDSA under DCP takes the dense selector")
            # Every token is a decode row; groups and rows index alike.
            dcp_rows = max(rows, config.scheduler_config.max_num_batched_tokens)
            self.dcp_slots = torch.arange(dcp_rows, dtype=torch.int64, device=device)
            (
                self.dcp_row_lens,
                self.dcp_group_lens,
                self.dcp_group_requests,
                self.dcp_token_requests,
            ) = torch.zeros(4, dcp_rows, dtype=torch.int32, device=device)
        # Steps with a prefill request the gather cannot hold (one-row path),
        # and steps gathered in more than one round.
        self.dcp_gather_fallbacks = self.dcp_gather_multi_rounds = 0
        # Local pages a step's prefill gather may take (0: no gather).
        self.dcp_gather_capacity = (
            prefill_gather_capacity(DCP_GATHER_PAGE_BYTES, self.dcp_world)
            if self.dcp_world > 1
            else 0
        )
        # The JIT warm-up builds the union core's kernels at startup. The
        # config can pick the union core if it picks it for a small step.
        small_step_core = self.sdsa_config.prefill(
            heads=self.heads,
            context=PAGE,
            rows=PAGE,
            kv_cache_dtype=config.cache_config.cache_dtype,
        )
        if small_step_core == "union":
            group = union_group(self.heads)
            max_model_len = config.model_config.max_model_len
            columns = union_columns(group, self.sdsa_config.top_k, max_model_len)
            GROUP_UNION_MASKS_KERNEL.register_warmup(
                group=group,
                top_k=self.sdsa_config.top_k,
                max_model_len=max_model_len,
                table_pages=block_table_width,
                columns=columns,
            )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SdsaIndexerMetadata:
        common = common_attn_metadata
        if self.dcp_world > 1:
            return self._build_dcp(common)
        # vLLM's indexer builder (DeepseekV32IndexerMetadataBuilder) uses this
        # split too. It puts the decode requests first in the batch.
        assert self.reorder_batch_threshold is not None
        num_decodes, num_prefills, num_tokens, _ = split_decodes_and_prefills(
            common, decode_threshold=self.reorder_batch_threshold
        )
        query_lens = torch.diff(common.query_start_loc_cpu)
        rows = int(query_lens[:num_decodes].max()) if num_decodes else 1
        lengths = common.seq_lens[:num_decodes]
        decode_lengths: torch.Tensor | None = lengths
        table = common.block_table_tensor[:num_decodes]
        table_rows = None
        if ((query_lens[:num_decodes] != rows) & (query_lens[:num_decodes] > 0)).any():
            # Decodes of unequal lengths: each token a one-row decode of its own
            # length, as vLLM's indexer builder flattens them.
            starts = common.query_start_loc[: num_decodes + 1]
            request = torch.arange(num_decodes, device=self.device).repeat_interleave(
                starts.diff(), output_size=num_tokens
            )
            token = torch.arange(num_tokens, device=self.device)
            lengths = lengths[request] - starts[request + 1] + token + 1
            table, num_decodes, rows = table[request], num_tokens, 1
            decode_lengths = None
            table_rows = request
        rule = self.sdsa_config.fused("decode")
        fused = _fused(rule, lengths)
        dense_lens = fused_lens = None
        if rule is not True:
            dense_lens = self.dense_lens[:num_decodes]
            dense_lens.copy_(lengths.masked_fill(fused, 0))
        if rule is not False:
            fused_lens = self.fused_lens[:num_decodes]
            fused_lens.copy_(lengths.masked_fill(~fused, 0))
            column = torch.arange(128, device=self.device)
            ends = (fused_lens[:, None] - rows + 1 + column).clamp(min=0)
            self.fused_ends[:num_decodes] = ends.masked_fill(column >= rows, 0)
        tokens = self.token_requests[: num_decodes * rows]
        torch.arange(len(tokens), out=tokens).floor_divide_(rows)
        prefill = None
        if num_prefills or rule is not False:
            self.sample_offsets.copy_(
                _sample_offsets(len(self.sample_offsets), self.device)
            )
        if num_prefills:
            requests = slice(common.num_reqs - num_prefills, common.num_reqs)
            seq_lens = common.seq_lens_cpu_upper_bound
            assert seq_lens is not None
            prefill = SdsaPrefillPlan(
                first_row=num_decodes * rows,
                query_lens=tuple(query_lens[requests].tolist()),
                context_lens=tuple(seq_lens[requests].tolist()),
                seq_lens=common.seq_lens[requests],
                block_table=common.block_table_tensor[requests],
                table_rows=requests,
                sample_offsets=self.sample_offsets,
                heads=self.heads,
                config=self.sdsa_config,
                kv_cache_dtype=self.vllm_config.cache_config.cache_dtype,
            )
        return SdsaIndexerMetadata(
            num_actual_tokens=common.num_actual_tokens,
            block_table=table,
            slot_mapping=self.kernel_page_slots(common),
            block_outer=self.block_outer,
            slot_sources=self.slot_sources(common),
            num_decodes=num_decodes,
            decode_rows=rows,
            table_rows=table_rows,
            query_slots=(
                self.decode_slots[: len(tokens)]
                if prefill is None
                else prefill.query_slots
            ),
            token_requests=tokens,
            dense_lens=dense_lens,
            fused_lens=fused_lens,
            fused_ends=self.fused_ends.view(-1),
            sample_offsets=self.sample_offsets,
            prefill=prefill,
            decode_lengths=decode_lengths,
        )

    def _dcp_row_lengths(self, lengths: torch.Tensor, rows: int) -> torch.Tensor:
        """Rows of `rows`-token requests of `lengths` keys: each row's local
        key count. Row t of a request sees its first lengths - rows + t + 1."""
        offsets = torch.arange(rows - 1, -1, -1, device=lengths.device)
        positions = (lengths[:, None] - offsets.to(lengths.dtype)).flatten()
        return dcp_local_lengths(positions, self.dcp_rank, self.dcp_world)

    def _build_dcp(self, common: CommonAttentionMetadata) -> SdsaIndexerMetadata:
        """DCP (sdsa/dcp.py). Decode requests come first, as decode rows: a run
        of requests of one token count of at most MAX_ROWS (a decode step)
        groups each request's rows, others (unequal decodes) have one-row
        groups, each token a decode of its own length; their lengths count
        this rank's keys. Prefill requests take TP's prefill plan over their
        context gathered into TP's paging (dcp.py, "gather"), in rounds of
        requests the gather buffer holds (one plan each, run in turn); only a
        request the buffer cannot hold alone sends the step to the one-row
        path (every token a one-row group)."""
        from flashinfer.sdsa.shapes import MAX_ROWS

        num_reqs, num_tokens = common.num_reqs, common.num_actual_tokens
        query_start = common.query_start_loc_cpu[: num_reqs + 1]
        query_lens = torch.diff(query_start)
        assert self.reorder_batch_threshold is not None
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            common, decode_threshold=self.reorder_batch_threshold
        )
        rounds = None
        if num_prefills and self.dcp_gather_capacity > 0:
            seq_lens_cpu = common.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            context_lens = seq_lens_cpu[num_decodes:num_reqs].tolist()
            rounds = prefill_gather_rounds(
                context_lens, self.dcp_world, self.dcp_gather_capacity
            )
            if rounds is None:
                self.dcp_gather_fallbacks += 1
                count = self.dcp_gather_fallbacks
                if count & (count - 1) == 0:  # 1, 2, 4, ...
                    logger.warning(
                        "SDSA DCP%d: a prefill request of %d positions does not fit "
                        "the gather buffer alone (%d local pages): one-row path "
                        "(%d such steps so far)",
                        self.dcp_world,
                        max(context_lens),
                        self.dcp_gather_capacity,
                        count,
                    )
            elif len(rounds) > 1:
                self.dcp_gather_multi_rounds += 1
                count = self.dcp_gather_multi_rounds
                if count & (count - 1) == 0:
                    logger.info(
                        "SDSA DCP%d: %d prefill requests gathered in %d rounds (%d "
                        "such steps so far)",
                        self.dcp_world,
                        num_prefills,
                        len(rounds),
                        count,
                    )
        if rounds is None:  # every request as decode rows
            num_decodes, num_decode_tokens = num_reqs, num_tokens
        decode_lens = query_lens[:num_decodes]
        rows = int(decode_lens.max()) if num_decodes else 1
        seq_lens = common.seq_lens[:num_decodes]
        decode_lengths = None
        # A full CUDA graph's padding requests have no tokens; as TP's builder
        # does, they stay groups of the batch's rows (lengths 0, no keys), so
        # a padded batch keeps the groups its graph was captured with.
        uniform = bool(((decode_lens == rows) | (decode_lens == 0)).all())
        if num_decodes and rows <= MAX_ROWS and uniform:
            groups, count = num_decodes, num_decodes * rows
            row_lens = self._dcp_row_lengths(seq_lens, rows)
            group_requests = torch.arange(groups, device=self.device)
            token_requests = torch.arange(count, device=self.device) // rows
            if rounds is None:
                decode_lengths = seq_lens
        else:
            groups = count = num_decode_tokens
            starts = common.query_start_loc[: num_decodes + 1]
            requests_ = torch.arange(num_decodes, device=self.device)
            requests_ = requests_.repeat_interleave(starts.diff(), output_size=count)
            token = torch.arange(count, device=self.device)
            lengths = seq_lens[requests_] - starts[requests_ + 1] + token + 1
            row_lens = dcp_local_lengths(lengths, self.dcp_rank, self.dcp_world)
            group_requests = token_requests = requests_
            rows = 1
        self.dcp_row_lens[:count].copy_(row_lens)
        self.dcp_group_lens[:groups].copy_(row_lens.view(groups, rows)[:, -1])
        self.dcp_group_requests[:groups].copy_(group_requests)
        self.dcp_token_requests[:count].copy_(token_requests)
        prefill, dcp_rounds = None, None
        query_slots = self.dcp_slots[:count]
        if rounds is not None:
            self.sample_offsets.copy_(
                _sample_offsets(len(self.sample_offsets), self.device)
            )
            # Each round's plan numbers its tokens and tile rows from 0; the
            # step's query rows are the decode rows, then each round's tiles.
            dcp_rounds, slots, row = [], [query_slots], count
            for first, last in rounds:
                requests = slice(num_decodes + first, num_decodes + last)
                lens = context_lens[first:last]
                gather = build_prefill_gather(
                    lens,
                    common.block_table_tensor[requests],
                    self.dcp_world,
                    self.dcp_gather_capacity,
                    self.device,
                )
                assert gather is not None
                plan = SdsaPrefillPlan(
                    first_row=0,
                    query_lens=tuple(query_lens[requests].tolist()),
                    context_lens=tuple(lens),
                    seq_lens=common.seq_lens[requests],
                    block_table=gather.table,
                    table_rows=None,
                    sample_offsets=self.sample_offsets,
                    heads=self.heads,
                    config=self.sdsa_config,
                    kv_cache_dtype=self.vllm_config.cache_config.cache_dtype,
                )
                token_start = int(query_start[requests.start]) - num_decode_tokens
                dcp_rounds.append((plan, gather, token_start))
                slots.append(plan.query_slots + row)
                row += len(plan.query_rows)
            prefill = dcp_rounds[0][0]
            query_slots = torch.cat(slots)
            logger.info_once(
                "SDSA DCP%d: prefill requests take TP's prefill path over their "
                "context gathered from the shards (up to %d local pages per "
                "round)",
                self.dcp_world,
                self.dcp_gather_capacity,
            )
        assert not self.block_outer, "block-outer KV is not DCP's (block_outer.py)"
        return SdsaIndexerMetadata(
            num_actual_tokens=common.num_actual_tokens,
            block_table=common.block_table_tensor[:num_reqs],
            slot_mapping=common.slot_mapping,
            block_outer=False,
            table_rows=None,
            num_decodes=groups,
            decode_rows=rows,
            query_slots=query_slots,
            token_requests=self.dcp_token_requests[:count],
            dense_lens=self.dcp_group_lens[:groups],
            fused_lens=None,
            fused_ends=self.fused_ends.view(-1),
            sample_offsets=self.sample_offsets,
            prefill=prefill,
            decode_lengths=decode_lengths,
            dcp_row_lens=self.dcp_row_lens[:count],
            dcp_group_requests=self.dcp_group_requests[:groups],
            dcp_rounds=dcp_rounds,
        )

    def update_draft_decode_metadata(self, metadata: SdsaIndexerMetadata) -> None:  # type: ignore[override]
        """Redo build()'s device writes for the batch's current lengths, with
        capture-safe ops only (in-place prep; dense decode selector). A draft
        decode step's lengths are a view of the drafter's seq_lens, which each
        step advances on the device, so the step's CUDA graph records this.

        Bit-identical to build(): with no request routed to the fused selector
        (rule False), build()'s ``lengths.masked_fill(fused, 0)`` is
        ``lengths``; ``token_requests`` gets the same arange // rows.
        """
        assert self.supports_draft_decode_metadata_update
        self._update_draft_slots(metadata)
        lengths = metadata.decode_lengths
        if lengths is None or metadata.prefill is not None:
            raise RuntimeError(
                "SDSA in-place draft decode metadata needs a decode-only batch "
                "of equal-length requests"
            )
        if metadata.dcp_row_lens is not None:
            assert metadata.dense_lens is not None
            rows = metadata.decode_rows
            metadata.dcp_row_lens.copy_(self._dcp_row_lengths(lengths, rows))
            metadata.dense_lens.copy_(metadata.dcp_row_lens.view(-1, rows)[:, -1])
            return
        if metadata.dense_lens is not None:
            metadata.dense_lens.copy_(lengths)
        tokens = metadata.token_requests
        torch.arange(len(tokens), out=tokens)
        if metadata.decode_rows != 1:
            tokens.floor_divide_(metadata.decode_rows)


class SdsaAttentionBackend(AttentionBackend):
    """Core attention over the tokens the indexer selected, in FlashAttention's
    cache layout; K/V BF16, FP8 E4M3, or packed NVFP4."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "nvfp4",
    ]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        # NVFP4 keeps K and V in separate head slots, each its packed values
        # followed by their block scales.
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_nvfp4:
            return spec
        return replace(
            spec,
            num_head_slots=2 * spec.num_kv_heads,
            state_content_bytes=nvfp4_kv_cache_full_dim(spec.head_size),
        )

    # Attention caches the K/V first, with SdsaAttentionImpl.do_kv_cache_update.
    forward_includes_kv_cache_update: bool = False

    # At SdsaPagesMetadata.slot_mapping.
    writes_kernel_block_slots: ClassVar[bool] = True

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        return [PAGE]  # the indexer's page; the Top-K maps keys to slots with it

    @staticmethod
    def get_name() -> str:
        return "NEMOTRON_SHORTCUT_SDSA"

    @staticmethod
    def get_impl_cls() -> type["SdsaAttentionImpl"]:
        return SdsaAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["SdsaPagesMetadataBuilder"]:
        return SdsaPagesMetadataBuilder

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size == SDSA_CORE_HEAD_SIZE

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 10

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # The core reads each layer's pages as one pool of token rows by slot.
        # Block-outer, that pool is a view of 32 KiB kernel pages strided over
        # the block rows (other layers' pages between, never addressed), and
        # the core's slots come from its own table (SdsaPagesMetadata). Both
        # layouts keep a page's heads apart (HND), which NVFP4 needs for its K
        # and V head slots and per-head block scales.
        return SDSA_KV_CACHE_LAYOUTS


class SdsaLayerCompactAttentionBackend(SdsaAttentionBackend):
    """The core where block-outer does not apply (block_outer_kv_supported):
    the layout is resolved by the backends' declarations, which cannot read
    the config, so the layer picks this class to keep the layer-compact one."""

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBHNC,)


def sdsa_attention_backend(vllm_config: VllmConfig) -> type[SdsaAttentionBackend]:
    """The core's backend: declaring block-outer only where it applies."""
    if block_outer_kv_supported(vllm_config):
        return SdsaAttentionBackend
    return SdsaLayerCompactAttentionBackend


# The core kernel runs one request per CTA row of its grid (grid z <= 65535).
_CORE_MAX_ROWS = 65535
# The kernel's smaller query tile (Q64). A token's heads may be split into
# requests of at most this many heads each.
_CORE_HEADS_PER_REQUEST = 64
# FlashInfer's recommended trtllm-gen workspace size (decode.py: "The
# recommended size is 128MB"); the launcher's multi-CTA scratch takes it all.
_CORE_WORKSPACE_BYTES = 128 << 20
# NVFP4 K/V converted to FP8 (rows of [K | V]): workspace shared by the decode
# and prefill conversions; one launch converts as many rows as fit.
_NVFP4_FAST_WORKSPACE_BYTES = 512 << 20
# Decode batches of at least this many requests that verify drafts convert
# each request's selected keys once (compact_nvfp4_kv_cache); smaller ones
# convert each row's (gather_nvfp4_kv_cache_by_position, one launch).
_NVFP4_UNION_MIN_DECODES = 16
# Most row groups (requests, or parts of a long prefill) per compaction launch;
# sizes its key bitmap (a bit per key of max_model_len per group).
_NVFP4_MAX_GROUPS = 256
# Rows per trtllm-gen launch over the converted K/V: 32 (decode) and 256
# (prefill), the launches of the earlier per-row conversion. trtllm-gen picks
# its kernel (split-KV or not, hence the summation order) by the launch's rows,
# so these keep the outputs bit-identical to it.
# VLLM_SDSA_DECODE_FMHA_NATURAL=1 instead runs each decode conversion launch's
# rows (top-k 2,048 and 5 drafts: <= 85 requests x 6 verify rows, or <= 512
# one-row draft requests) as one launch in trtllm-gen's own config for that
# many rows: one CTA per row once the rows fill the SMs (77+ rows on 152 SMs;
# no KV split, no partial results in the workspace), below that the KV split
# trtllm-gen picks for them, as for the last < 32 rows of every launch here.
_NVFP4_DECODE_FMHA_ROWS = 32
# A DCP row keeps about K / W keys, so the config of _NVFP4_DECODE_FMHA_ROWS
# rows (the KV split into ~K / 512 CTAs per row) would leave most CTAs without
# keys: DCP's FMHA launches (with LSE) take trtllm-gen's own config for their
# rows (one CTA per row from ~150 rows: no split, no softmax-statistics
# workspace) unless _DCP_FMHA_CONFIG_ROWS is set (experiments). One launch per
# conversion launch (up to this many rows; 510- and 1,200-row launches ran in
# the 128 MB workspace, [internal]): 256-row launches cost +14-16 us/run.
_DCP_FMHA_LAUNCH_ROWS = int(os.environ.get("VLLM_SDSA_DCP_FMHA_ROWS", "1024"))
_DCP_FMHA_CONFIG_ROWS = int(os.environ.get("VLLM_SDSA_DCP_FMHA_CONFIG", "0"))
# Opt-in (needs the pull combine): the FMHA runs with BMM2 scale 1 (exact) and
# the combine applies the real one (6 x v_scale) to the FP32 merge before its
# one rounding, in case the natural config rounds its output before scaling
# ([internal] tells).
_DCP_FMHA_UNIT_BMM2 = os.environ.get("VLLM_SDSA_DCP_FMHA_UNIT_BMM2", "0") == "1"
_NVFP4_PREFILL_FMHA_ROWS = 256
# Conversion launch tuning (tokens per program, warps); no numerical effect.
_NVFP4_CONVERT_TOKENS = 16
_NVFP4_CONVERT_WARPS = 4


def _nvfp4_prefill_launches(
    query_lens: tuple[int, ...],
    context_lens: tuple[int, ...],
    top_k: int,
    region_rows: int,
    max_rows: int,
    max_groups: int,
) -> tuple[list[tuple[int, int, int, int, int]], np.ndarray]:
    """Split prefill requests' tokens into compaction groups and launches.

    A group is a run of one request's tokens whose selected keys get one
    region of the FP8 workspace: all its tokens when the region fits, else
    runs of region_rows // top_k tokens. A group is dense (its region holds
    every key up to its context, by position) when its rows select at least
    as many keys as its context holds, else a union (its region holds each
    selected key once; at most rows * top_k of them). Launches take whole
    groups while their regions fit region_rows, their tokens max_rows and
    they number at most max_groups.

    Returns the launches as (first group, end group, first token, end token,
    largest region), and per group (request, first token, tokens, region
    offset in its launch, dense).

    >>> launches, groups = _nvfp4_prefill_launches(
    ...     (2816, 50), (200_000, 150_000), 2048, 1 << 20, 65535, 256
    ... )
    >>> launches
    [(0, 2, 0, 2866, 200000)]
    >>> groups.tolist()
    [[0, 0, 2816, 0, 1], [1, 2816, 50, 200000, 0]]
    >>> launches, _ = _nvfp4_prefill_launches(
    ...     (3000,), (900_000,), 2048, 300_000, 65535, 256
    ... )
    >>> len(launches), launches[0], launches[-1]
    (21, (0, 1, 0, 146, 299008), (20, 21, 2920, 3000, 163840))
    """
    groups = []
    token = 0
    for request, (tokens, context) in enumerate(zip(query_lens, context_lens)):
        if min(tokens * top_k, context) <= region_rows:
            run = tokens
        else:
            run = max(1, region_rows // top_k)
        run = max(1, min(run, max_rows))
        for first in range(0, tokens, run):
            count = min(run, tokens - first)
            dense = context <= count * top_k
            region = context if dense else count * top_k
            groups.append([request, token + first, count, region, int(dense)])
        token += tokens
    launches, begin, used, rows = [], 0, 0, 0
    for index, group in enumerate(groups):
        count, region = group[2], group[3]
        if index > begin and (
            used + region > region_rows
            or rows + count > max_rows
            or index - begin >= max_groups
        ):
            launches.append((begin, index))
            begin, used, rows = index, 0, 0
        group[3] = used  # the region's offset in its launch
        used += region
        rows += count
        group.append(region)
    launches.append((begin, len(groups)))
    table = np.array(groups, dtype=np.int64).reshape(-1, 6)
    result = []
    for begin, end in launches:
        part = table[begin:end]
        result.append(
            (
                begin,
                end,
                int(part[0, 1]),
                int(part[-1, 1] + part[-1, 2]),
                int(part[:, 5].max()),
            )
        )
    return result, table[:, :5]


class SdsaAttentionImpl(AttentionImpl):
    """MQA over each query's selected tokens. K and V are views of the cache's
    [K | V] rows as page-size-1 pages, so there is no paging and no plan.

    Each phase's core (SdsaConfig) attends in one of three ways. "token": a
    token runs FlashInfer's trtllm-gen head-dim-256 static token-sparse kernel
    as one or more requests, each with an equal share of its heads, whose page
    list is its selected slots, as vLLM's FlashInfer sparse MLA backend
    (FlashInferMLASparseImpl) gives that kernel its selections. "fa4": a token
    is a FlashAttention 4 batch over its selected slots. "union": a group of
    consecutive prefill tokens is an FA4 batch over the union of their
    selections (SdsaPrefillPlan.run), each token's bitmask over it its mask,
    the group's heads in one tile (PackGQA).
    K/V are BF16, FP8 E4M3 or packed NVFP4 with the layer's per-tensor scales;
    for FP8 and NVFP4 the query arrives quantized to FP8 by Attention with the
    layer's q scale, as in vLLM's FlashInfer backend. NVFP4 K/V take the token
    core: their selected tokens are first converted to FP8 scratch by key
    position (FlashInfer's compact_nvfp4_kv_cache, once per request, or
    gather_nvfp4_kv_cache_by_position, per row), divided by 6 to fit E4M3's
    range, which the BMM scales restore.
    """

    supports_quant_query_input = True
    # Only DCP asks for it (sdsa/dcp.py): trtllm-gen's LSE, base 2.
    can_return_lse_for_decode = True
    lse_base_on_e = False

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
        *,
        topk_indices_buffer: torch.Tensor,
        valid_counts_buffer: torch.Tensor,
        indexer_name: str,
        sdsa_config: SdsaConfig,
    ) -> None:
        if num_kv_heads != 1:
            raise ValueError("SDSA requires one KV head")
        if head_size != SDSA_CORE_HEAD_SIZE:
            raise NotImplementedError("SDSA core attention serves head size 256")
        # trtllm_fmha_kernel_launcher.cu: num_qo_heads / num_kv_heads <= 128.
        if num_heads > 128:
            raise NotImplementedError("SDSA core attention serves at most 128 heads")
        if kv_cache_dtype not in SdsaAttentionBackend.supported_kv_cache_dtypes:
            raise NotImplementedError(
                f"SDSA core does not support {kv_cache_dtype} K/V"
            )
        if alibi_slopes is not None or sliding_window is not None or sinks is not None:
            raise NotImplementedError(
                "SDSA does not support ALiBi, sliding window, or sinks"
            )
        if logits_soft_cap:
            raise NotImplementedError("SDSA does not support logits soft cap")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError("SDSA supports decoder self-attention only")
        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError("SDSA does not support KV sharing")
        self.num_heads = num_heads
        # The fewest core requests per token that each fit the Q64 tile.
        self.requests_per_token = next(
            n
            for n in range(1, num_heads + 1)
            if num_heads % n == 0 and num_heads // n <= _CORE_HEADS_PER_REQUEST
        )
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = 1
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = attn_type
        # The core attends in FP8 for FP8 and NVFP4 caches alike (NVFP4 K/V are
        # converted to FP8); nvfp4_kv adds the packed layout and the conversion.
        self.fp8_kv = is_quantized_kv_cache(kv_cache_dtype)
        self.nvfp4_kv = kv_cache_dtype == "nvfp4"
        if self.nvfp4_kv and not has_nvfp4_kv_conversion():
            raise NotImplementedError(
                "SDSA with NVFP4 K/V needs FlashInfer's conversion by key position "
                "(flashinfer.sdsa.token_sparse.compact_nvfp4_kv_cache and "
                "gather_nvfp4_kv_cache_by_position, FlashInfer 0.7.6 or later)"
            )
        self.topk_indices_buffer = topk_indices_buffer
        self.valid_counts_buffer = valid_counts_buffer
        self.indexer_name = indexer_name
        self.counter_bytes: int | None = None  # needs the device, known in forward
        vllm_config = get_current_vllm_config()
        drafts = vllm_config.num_speculative_tokens
        self.decode_core = sdsa_config.decode(
            heads=num_heads, drafts=drafts, kv_cache_dtype=kv_cache_dtype
        )
        # Key positions are below the context length; the compaction bitmap
        # takes a bit per possible key.
        self.max_keys = vllm_config.model_config.max_model_len + drafts + 1
        self.decode_rows = 1 + drafts
        if self.dcp_world_size > 1:
            if not self.nvfp4_kv:
                raise NotImplementedError("SDSA under DCP serves NVFP4 K/V")
            from vllm.v1.attention.ops.dcp import get_dcp_workspace_max_num_tokens

            # Each rank attends with every head over its keys (sdsa/dcp.py).
            self.dcp_heads = num_heads * self.dcp_world_size
            self.dcp_requests_per_token = next(
                n
                for n in range(1, self.dcp_heads + 1)
                if self.dcp_heads % n == 0
                and self.dcp_heads // n <= _CORE_HEADS_PER_REQUEST
            )
            self.dcp_max_tokens = get_dcp_workspace_max_num_tokens(vllm_config)
        # Rows per FMHA launch over a decode conversion launch's FP8 rows; 0 =
        # all of them in one launch, in trtllm-gen's own config for its rows.
        self.decode_fmha_rows = (
            0 if envs.VLLM_SDSA_DECODE_FMHA_NATURAL else _NVFP4_DECODE_FMHA_ROWS
        )
        # VLLM_SDSA_NVFP4_NATIVE: decode rows attend straight from the NVFP4
        # cache (sdsa/nvfp4_native.py) instead of the conversion + trtllm-gen
        # path below; VLLM_SDSA_NVFP4_NATIVE_CHECK (debug) compares the two on
        # eager decode launches. Read once per layer (host side).
        self.nvfp4_native = bool(envs.VLLM_SDSA_NVFP4_NATIVE) and self.nvfp4_kv
        self.nvfp4_native_check = (
            int(envs.VLLM_SDSA_NVFP4_NATIVE_CHECK) if self.nvfp4_kv else 0
        )
        self.nvfp4_native_calls = 0
        self.nvfp4_native_stats: dict[str, float] = {}
        # The worker records the resolved layout here after building the model.
        self.vllm_config = vllm_config
        self.block_outer: bool | None = None

    def _block_outer(self) -> bool:
        """Whether the resolved KV cache layout is block-outer."""
        if self.block_outer is None:
            if self.vllm_config.cache_config.kv_cache_layout is None:
                return _is_block_outer(self.vllm_config)
            self.block_outer = _is_block_outer(self.vllm_config)
        return self.block_outer

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        # (B, 1, N, 2*D) -> ((B, N, 1, D), (B, N, 1, D)), as FlashAttention's;
        # NVFP4 (B, 2, N, C) -> K and V head slots.
        if self.nvfp4_kv:
            key_cache, value_cache = kv_cache.transpose(1, 2).chunk(2, dim=-2)
        else:
            key_cache, value_cache = kv_cache.transpose(1, 2).split(
                self.head_size, dim=-1
            )
        if self._block_outer():
            # The slot mapping's manager slots do not address the core's kernel
            # pages: write at the slots its builder derived, which every step
            # that writes the core has (prefill_context_kv_only, which writes
            # draft layers without metadata, is DFlash's only).
            metadata = get_forward_context().attn_metadata
            own = metadata.get(layer.layer_name) if isinstance(metadata, dict) else None
            if not isinstance(own, SdsaPagesMetadata) or not own.block_outer:
                raise RuntimeError(
                    f"{layer.layer_name}: no kernel-page slots to write its "
                    "block-outer KV cache at"
                )
            slot_mapping = own.slot_mapping[: len(slot_mapping)]
        ops.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: SdsaPagesMetadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("SDSA does not support fused output quantization")
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.token_sparse import token_sparse_kv_indices

        from vllm.models.nemotron_shortcut.nvidia.sdsa.mask import sdsa_mask_mod
        from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

        # Requested before the profiling run returns, so their memory is counted.
        manager = current_workspace_manager()
        workspace = manager.get_persistent(
            "sdsa_core_workspace", (_CORE_WORKSPACE_BYTES,), torch.uint8, zero_init=True
        )
        # Zeroed once; the kernel leaves its split-KV semaphores zeroed.
        if self.counter_bytes is None:
            from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

            self.counter_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
                _CORE_MAX_ROWS, self.num_heads, num_compute_units(query.device.index)
            )
        counters = manager.get_persistent(
            ("sdsa_core_counters", self.num_heads),
            (self.counter_bytes,),
            torch.uint8,
            zero_init=True,
        )
        # The kernel reads a K and a V slot list per request; ours are one list
        # per token, repeated for each of its requests.
        max_tokens, top_k = self.topk_indices_buffer.shape
        layout = [((max_tokens, 2, top_k), torch.int32), ((max_tokens,), torch.int32)]
        # NVFP4 conversion: FP8 [K | V] rows, then one zero row.
        fast_rows = _NVFP4_FAST_WORKSPACE_BYTES // (2 * self.head_size)
        decode_region = self.decode_rows * top_k
        decode_groups = max(1, min(_NVFP4_MAX_GROUPS, fast_rows // decode_region))
        if self.nvfp4_kv:
            from flashinfer.sdsa.token_sparse import (
                compact_nvfp4_bitmap_numel,
                compact_nvfp4_scratch_numel,
            )

            layout.extend(
                [
                    ((fast_rows + 1, 1, 1, 2 * self.head_size), torch.float8_e4m3fn),
                    (
                        (
                            compact_nvfp4_scratch_numel(
                                _NVFP4_MAX_GROUPS, self.max_keys, fast_rows + 1
                            ),
                        ),
                        torch.int32,
                    ),
                ]
            )
            # Zeroed once; every compaction leaves it zeroed.
            bitmap = manager.get_persistent(
                ("sdsa_nvfp4_bitmap", self.max_keys),
                (compact_nvfp4_bitmap_numel(_NVFP4_MAX_GROUPS, self.max_keys),),
                torch.int32,
                zero_init=True,
            )
            # Decode request i is group i, at region i * decode_region of a launch.
            device = query.device
            group_ids = manager.get_persistent_resource(
                ("sdsa_nvfp4_group_ids", max_tokens),
                lambda: torch.arange(max_tokens, dtype=torch.int32, device=device),
            )
            decode_offsets = manager.get_persistent_resource(
                ("sdsa_nvfp4_decode_offsets", decode_groups, decode_region),
                lambda: (
                    torch.arange(decode_groups, dtype=torch.int64, device=device)
                    * decode_region
                ),
            )
        scratch = manager.get_simultaneous(*layout)
        block_tables, counts = scratch[:2]
        if self.nvfp4_kv:
            converted, compact_scratch = scratch[2:]
        if self.dcp_world_size > 1:
            # All heads' partial outputs and LSEs, and the core's counters at
            # the heads of a DCP request. The collectives' symmetric buffers
            # are allocated (on every rank at once) in the profiling run.
            heads = self.dcp_heads
            from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

            dcp_counters = manager.get_persistent(
                ("sdsa_core_counters", heads // self.dcp_requests_per_token),
                (
                    get_trtllm_gen_multi_ctas_kv_counter_bytes(
                        _CORE_MAX_ROWS,
                        heads // self.dcp_requests_per_token,
                        num_compute_units(query.device.index),
                    ),
                ),
                torch.uint8,
                zero_init=True,
            )
            dcp_out = manager.get_persistent(
                ("sdsa_dcp_partial", max_tokens, heads),
                (max_tokens, heads, self.head_size),
                torch.bfloat16,
            )
            dcp_lse = manager.get_persistent(
                ("sdsa_dcp_lse", max_tokens, heads), (max_tokens, heads), torch.float32
            )
            dcp_comm = get_sdsa_dcp_comm(
                self.dcp_max_tokens, self.num_heads, self.head_size, query.device
            )
            # One-row groups (draft steps, prefill tokens): row i of a launch
            # is group i, at region i * top_k.
            row_groups = min(_NVFP4_MAX_GROUPS, fast_rows // top_k)
            row_offsets = manager.get_persistent_resource(
                ("sdsa_dcp_row_offsets", row_groups, top_k),
                lambda: (
                    torch.arange(row_groups, dtype=torch.int64, device=device) * top_k
                ),
            )
            # The prefill gather's buffer (dcp.py), shared with the indexer's.
            gather_buffer = prefill_gather_buffers(
                DCP_GATHER_PAGE_BYTES, self.dcp_world_size, device
            )
        if attn_metadata is None:
            return output.zero_()
        num_tokens = attn_metadata.num_actual_tokens
        metadata = get_forward_context().attn_metadata
        assert isinstance(metadata, dict)
        indexer = metadata[self.indexer_name]
        assert isinstance(indexer, SdsaIndexerMetadata)
        decode_tokens = min(indexer.num_decodes * indexer.decode_rows, num_tokens)
        prefill = indexer.prefill
        decode_table = core_decode_table(attn_metadata, indexer)
        core_table = attn_metadata.block_table if attn_metadata.block_outer else None

        block_scales = None
        if self.nvfp4_kv:
            # (B, 2, N, C): the K and V head slots, values then block scales.
            key_cache, value_cache = kv_cache.chunk(2, dim=1)
            key_cache, key_scales = nvfp4_split_data_scale(key_cache)
            value_cache, value_scales = nvfp4_split_data_scale(value_cache)
            block_scales = (key_scales, value_scales)
            kv_dtype = torch.float8_e4m3fn
        else:
            # (B, 1, N, 2*D) -> token rows [K | V]; K and V as (B*N, 1, 1, D).
            kv_cache = kv_cache.transpose(1, 2)
            if kv_cache.stride(0) != kv_cache.shape[1] * kv_cache.stride(1):
                raise RuntimeError("SDSA core attention requires contiguous KV pages")
            rows = kv_cache.reshape(-1, 1, 1, 2 * self.head_size)
            if self.fp8_kv:
                rows = rows.view(torch.float8_e4m3fn)
            kv_dtype = rows.dtype
            key_cache, value_cache = rows.split(self.head_size, dim=-1)
        if query.dtype != kv_dtype:
            raise TypeError("SDSA core attention needs the query in the K/V dtype")
        bmm1_scale, bmm2_scale = self.scale, 1.0
        if self.fp8_kv:
            bmm1_scale *= layer._q_scale_float * layer._k_scale_float
            bmm2_scale = layer._v_scale_float
        if self.nvfp4_kv:
            # NVFP4's range is 6 * 448: the conversion divides by 6 to fit E4M3.
            bmm1_scale *= 6.0
            bmm2_scale *= 6.0
        decode_done = False
        if self.dcp_world_size > 1:
            assert block_scales is not None
            dcp_kw = dict(
                query=query,
                output=output,
                indexer=indexer,
                comm=dcp_comm,
                partial=dcp_out,
                partial_lse=dcp_lse,
                counters=dcp_counters,
                kv=(key_cache, value_cache),
                block_scales=block_scales,
                scales=(bmm1_scale, bmm2_scale),
                workspace=workspace,
                converted=converted,
                compact=(compact_scratch, bitmap, group_ids, decode_offsets),
                row_offsets=row_offsets,
                decode_groups=decode_groups,
                decode_region=decode_region,
                block_tables=block_tables,
                counts=counts,
                zero_row=fast_rows,
            )
            if prefill is not None and dcp_graphs.enabled():
                # A mixed step: the decode rows as a graph (sdsa/dcp_graphs.py).
                dcp_graphs.attend_decode_rows(self, layer.layer_name, dcp_kw)
            else:
                self._forward_dcp(**dcp_kw)
            if prefill is None:
                return output[:num_tokens]
            # Prefill tokens: TP's prefill path below (this rank's heads, no
            # combine), per gather round over its requests' context gathered
            # into TP's paging, exact as TP; their unions' sizes follow the
            # decode rows' kept counts.
            assert indexer.dcp_rounds and gather_buffer is not None
            page_bytes = kv_cache[0].numel()
            if kv_cache.stride(1) * kv_cache.shape[1] != page_bytes or not kv_cache[
                0
            ].is_contiguous():
                raise RuntimeError("SDSA DCP prefill needs contiguous KV pages")
            dcp_pages = torch.as_strided(
                kv_cache, (kv_cache.shape[0], page_bytes), (kv_cache.stride(0), 1)
            )
            decode_done = True

        def flash(q, out, page_table, lengths, **kwargs) -> None:
            # A 0-dim scale expands to stride 0 everywhere; for one row PyTorch
            # calls that contiguous, so FA4 passes it on and CuTe rejects the 0
            # last stride.
            v_descale = (
                layer._v_scale.reshape(1, 1).expand(len(lengths), 1)
                if self.fp8_kv
                else None
            )
            _flash_attn_fwd(
                q,
                key_cache,
                value_cache,
                page_table=page_table,
                seqused_k=lengths,
                softmax_scale=bmm1_scale,
                v_descale=v_descale,
                out=out,
                **kwargs,
            )

        def per_token(core, tokens, slots, lengths) -> None:
            """Each of `tokens` attends to its lengths[t] slots: as an FA4 batch
            whose page table is slots[t] ("fa4"), or as trtllm-gen requests of
            an equal share of its heads, whose K and V lists are slots[r]
            ("token")."""
            q = query[tokens].reshape(len(lengths), -1, self.head_size)
            out = output[tokens].view_as(q)
            if core == "fa4":
                flash(q[:, None], out[:, None], slots, lengths, num_splits=0)
                return
            trtllm_batch_decode_with_kv_cache(
                q,
                (key_cache, value_cache),
                workspace,
                slots,
                lengths,
                top_k,
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                out=out,
                backend="trtllm-gen",
                uses_shared_paged_kv_idx=False,
                multi_ctas_kv_counter_buffer=counters,
                sparse_top_k=top_k,
            )

        def converted_attention(tokens, tables, lengths, launch_rows) -> None:
            """trtllm-gen token-sparse attention of `tokens` (len(lengths)
            requests, `split` per token) over the converted FP8 K/V rows, in
            launches of launch_rows requests (0: one launch)."""
            keys, values = converted.chunk(2, dim=-1)
            q = query[tokens].reshape(len(lengths), -1, self.head_size)
            out = output[tokens].view_as(q)
            step = launch_rows or len(lengths) or 1
            if FMHA_FAST:
                # mixed fast: the same launches, without the wrapper's
                # per-launch argument checks and assembly.
                launch = SparseDecodeLauncher(
                    keys, values, workspace, counters, top_k, bmm1_scale, bmm2_scale
                )
                # The same row ranges as the loop below, as split views
                # (tables and lengths have len(lengths) rows, like q and out).
                launch.launch_all(q, out, tables, lengths, step)
                return
            from vllm.models.nemotron_shortcut.nvidia.mixed_fast import (
                fmha_config_setter,
                one_launch_split,
            )

            # one-launch FMHA: whole blocks as one launch configured as one
            # block (same kernel, KV split and reduction per row), then the rest.
            full = one_launch_split(len(lengths), step)
            ranges = ([(0, full, step)] if full else []) + [
                (first, min(first + step, len(lengths)), 0)
                for first in range(full, len(lengths), step)
            ]
            for first, stop, config in ranges:
                part = slice(first, stop)
                if config:
                    fmha_config_setter()(config)  # type: ignore[misc]
                try:
                    trtllm_batch_decode_with_kv_cache(
                        q[part],
                        (keys, values),
                        workspace,
                        tables[part],
                        lengths[part],
                        top_k,
                        bmm1_scale=bmm1_scale,
                        bmm2_scale=bmm2_scale,
                        out=out[part],
                        backend="trtllm-gen",
                        uses_shared_paged_kv_idx=False,
                        multi_ctas_kv_counter_buffer=counters,
                        sparse_top_k=top_k,
                    )
                finally:
                    if config:
                        fmha_config_setter()(0)  # type: ignore[misc]

        def decode_attention(tokens, tables, lengths) -> None:
            """converted_attention over a decode conversion launch's rows, in
            launches of self.decode_fmha_rows rows; 0 (the natural config) is
            one launch, which falls back to _NVFP4_DECODE_FMHA_ROWS-row blocks
            for good if FlashInfer refuses it (raised before any launch)."""
            if self.decode_fmha_rows:
                converted_attention(tokens, tables, lengths, self.decode_fmha_rows)
                return
            try:
                converted_attention(tokens, tables, lengths, 0)
            except (RuntimeError, ValueError) as e:
                logger.warning(
                    "SDSA decode FMHA in trtllm-gen's own config failed on %d "
                    "rows (%s): this layer takes %d-row blocks from now on",
                    len(lengths),
                    e,
                    _NVFP4_DECODE_FMHA_ROWS,
                )
                self.decode_fmha_rows = _NVFP4_DECODE_FMHA_ROWS
                converted_attention(tokens, tables, lengths, self.decode_fmha_rows)

        def native_decode(out_rows: torch.Tensor) -> None:
            """All decode rows attend straight from the NVFP4 cache, written to
            out_rows ([decode_tokens, heads, head_size] BF16); the conversion
            scratch (index lists, FP8 rows) is reused for the kernel's slots and
            split partials."""
            from vllm.models.nemotron_shortcut.nvidia.sdsa import nvfp4_native as nv

            rows = decode_tokens
            block_n, warps, stages, splits = nv.launch_config(
                self.num_heads, rows, num_compute_units(query.device.index)
            )
            slots, part = nv.scratch_views(
                block_tables, converted, rows, top_k, self.num_heads, splits
            )
            q = query[:rows].reshape(rows, self.num_heads, self.head_size)
            nv.nvfp4_native_decode(
                q if q.is_contiguous() else q.contiguous(),
                (key_cache, value_cache),
                block_scales,
                self.topk_indices_buffer[:rows],
                indexer.token_requests[:rows],
                decode_table,
                bmm1_scale,
                bmm2_scale,
                out_rows,
                top_k=top_k,
                slots=slots,
                part=part,
                splits=splits,
                block_n=block_n,
                num_warps=warps,
                num_stages=stages,
            )

        def native_check() -> None:
            """VLLM_SDSA_NVFP4_NATIVE_CHECK: the native kernel next to the
            conversion path's output on this eager launch; running statistics
            (bitwise-equal fraction, max / mean |diff|, decode union sizes)."""
            rows = decode_tokens
            ref = output[:rows].view(rows, self.num_heads, self.head_size)
            got = torch.empty_like(ref)
            native_decode(got)
            st = self.nvfp4_native_stats
            d = (got.float() - ref.float()).abs()
            st["checks"] = st.get("checks", 0) + 1
            st["values"] = st.get("values", 0) + ref.numel()
            st["bitwise"] = st.get("bitwise", 0) + int(
                (got.view(torch.int16) == ref.view(torch.int16)).sum()
            )
            st["sum_abs"] = st.get("sum_abs", 0.0) + float(d.sum())
            st["max_abs"] = max(st.get("max_abs", 0.0), float(d.max()))
            st["sum_ref_abs"] = st.get("sum_ref_abs", 0.0) + float(ref.float().abs().sum())
            n = indexer.decode_rows
            if n > 1:
                pos = self.topk_indices_buffer[: min(rows, 8 * n)].view(-1, n, top_k)
                for r in range(pos.shape[0]):
                    keys = pos[r][pos[r] >= 0]
                    st["union_keys"] = st.get("union_keys", 0) + int(torch.unique(keys).numel())
                    st["sel_keys"] = st.get("sel_keys", 0) + int(keys.numel())
                    st["union_reqs"] = st.get("union_reqs", 0) + 1
            if st["checks"] % 20 == 1:
                logger.info(
                    "SDSA NVFP4 native check (%d launches, %d values): bitwise %.4f, "
                    "mean |diff| %.3g (mean |out| %.3g), max |diff| %.3g; decode "
                    "union / selected keys %.3f over %d requests",
                    st["checks"],
                    st["values"],
                    st["bitwise"] / st["values"],
                    st["sum_abs"] / st["values"],
                    st["sum_ref_abs"] / st["values"],
                    st["max_abs"],
                    st.get("union_keys", 0) / max(1, st.get("sel_keys", 0)),
                    st.get("union_reqs", 0),
                )

        native_rows_done = False
        if self.nvfp4_native and decode_tokens and not decode_done:
            try:
                native_decode(
                    output[:decode_tokens].view(
                        decode_tokens, self.num_heads, self.head_size
                    )
                )
                native_rows_done = True
            except Exception as e:  # host-side refusal (compile, shapes)
                if torch.cuda.is_current_stream_capturing():
                    raise
                logger.warning(
                    "SDSA NVFP4 native decode failed on %d rows (%s): this layer "
                    "takes the conversion path from now on",
                    decode_tokens,
                    e,
                )
                self.nvfp4_native = False

        # Each decode token is `split` core requests. The token core splits a
        # token's heads to fit its Q64 tile, only while the split grid has at
        # most one request per SM and fits the table.
        split = self.requests_per_token if self.decode_core == "token" else 1
        if decode_tokens * split > min(
            num_compute_units(query.device.index), max_tokens
        ):
            split = 1
        tokens_per_launch = min(max_tokens, _CORE_MAX_ROWS) // split
        if native_rows_done:
            decode_tokens_left = 0
        elif self.nvfp4_kv and decode_tokens and not decode_done:
            from flashinfer.sdsa.token_sparse import (
                compact_nvfp4_kv_cache,
                gather_nvfp4_kv_cache_by_position,
            )

            # Decode request i owns tokens i * n .. i * n + n - 1 (token_requests).
            rows_per_request = indexer.decode_rows
            requests = -(-decode_tokens // rows_per_request)
            union = rows_per_request > 1 and requests >= _NVFP4_UNION_MIN_DECODES
            logger.info_once(
                "SDSA NVFP4 decode: %s conversion (%d+ requests x %d rows), "
                "FMHA launches of %s rows",
                "union (once per request)" if union else "per-row",
                _NVFP4_UNION_MIN_DECODES if union else 1,
                rows_per_request,
                self.decode_fmha_rows or "all (trtllm-gen's own config)",
            )
            if union:
                # Each request's selected keys once: its rows overlap.
                per_launch = min(decode_groups, tokens_per_launch // rows_per_request)
                for first in range(0, requests, per_launch):
                    end = min(first + per_launch, requests)
                    tokens = slice(
                        first * rows_per_request,
                        min(end * rows_per_request, decode_tokens),
                    )
                    num_rows = (tokens.stop - tokens.start) * split
                    _snv_compact(
                        compact_nvfp4_kv_cache,
                        (key_cache, value_cache),
                        block_scales,
                        self.topk_indices_buffer[tokens],
                        indexer.token_requests[tokens],
                        group_ids[first:end],
                        decode_table,
                        decode_offsets[: end - first],
                        out=converted,
                        block_tables=block_tables,
                        seq_lens=counts,
                        scratch=compact_scratch,
                        bitmap=bitmap,
                        max_keys=self.max_keys,
                        max_capacity=decode_region,
                        zero_row=fast_rows,
                        group_base=first,
                        requests_per_row=split,
                        tokens_per_program=_NVFP4_CONVERT_TOKENS,
                        num_warps=_NVFP4_CONVERT_WARPS,
                    )
                    decode_attention(
                        tokens, block_tables[:num_rows], counts[:num_rows]
                    )
            else:
                per_launch = min(tokens_per_launch, fast_rows // top_k)
                for start in range(0, decode_tokens, per_launch):
                    tokens = slice(start, min(start + per_launch, decode_tokens))
                    num_rows = (tokens.stop - tokens.start) * split
                    gather_nvfp4_kv_cache_by_position(
                        (key_cache, value_cache),
                        block_scales,
                        self.topk_indices_buffer[tokens],
                        indexer.token_requests[tokens],
                        decode_table,
                        out=converted,
                        block_tables=block_tables,
                        seq_lens=counts,
                        requests_per_row=split,
                        tokens_per_program=_NVFP4_CONVERT_TOKENS,
                        num_warps=_NVFP4_CONVERT_WARPS,
                    )
                    decode_attention(
                        tokens, block_tables[:num_rows], counts[:num_rows]
                    )
            decode_tokens_left = 0
            if (
                self.nvfp4_native_check
                and not decode_done
                and not torch.cuda.is_current_stream_capturing()
            ):
                self.nvfp4_native_calls += 1
                if self.nvfp4_native_calls % self.nvfp4_native_check == 0:
                    native_check()
        else:
            decode_tokens_left = 0 if decode_done else decode_tokens
        for start in range(0, decode_tokens_left, tokens_per_launch):
            stop = min(start + tokens_per_launch, decode_tokens_left)
            num_rows = (stop - start) * split
            token_sparse_kv_indices(
                self.topk_indices_buffer[start:stop],
                indexer.token_requests[start:stop],
                decode_table,
                block_tables=block_tables,
                seq_lens=counts,
                requests_per_token=split,
            )
            slots = block_tables[:num_rows]
            if self.decode_core == "fa4":
                slots = slots[:, 0]
            per_token(self.decode_core, slice(start, stop), slots, counts[:num_rows])
        def nvfp4_prefill(plan, kv, scales, token_base, plan_counts) -> None:
            """TP's NVFP4 prefill core for `plan`'s tokens (the step's tokens
            from token_base) over the cache pages `kv` / `scales`; their union
            sizes are plan_counts' rows."""
            from flashinfer.sdsa.token_sparse import compact_nvfp4_kv_cache

            # The step's plan, made by its first layer: each request's selected
            # keys once, its tokens' rows holding key positions.
            assert plan.keep_positions
            if plan.nvfp4_launches is None:
                launches, groups = _nvfp4_prefill_launches(
                    plan.query_lens,
                    plan.context_lens,
                    top_k,
                    fast_rows,
                    min(max_tokens, _CORE_MAX_ROWS),
                    _NVFP4_MAX_GROUPS,
                )
                device = query.device
                token_groups = np.repeat(
                    np.arange(len(groups), dtype=np.int32), groups[:, 2]
                )
                columns = [groups[:, i].copy() for i in (0, 3, 4)]
                plan.nvfp4_launches = [
                    launches,
                    async_tensor_h2d(token_groups, device, torch.int32),
                    async_tensor_h2d(columns[0].astype(np.int32), device),
                    async_tensor_h2d(columns[1], device, torch.int64),
                    async_tensor_h2d(columns[2].astype(np.int32), device),
                ]
            launches, token_groups, requests, offsets, dense = plan.nvfp4_launches
            logger.info_once(
                "SDSA NVFP4 prefill: once-per-request conversion (dense when a "
                "chunk's rows x %d >= its context, else union), FMHA launches of "
                "%s rows",
                top_k,
                _NVFP4_PREFILL_FMHA_ROWS or "all",
            )
            for begin, end, first, stop, region in launches:
                num_rows = stop - first
                _snv_compact(
                    compact_nvfp4_kv_cache,
                    kv,
                    scales,
                    plan.unions[first:stop],
                    token_groups[first:stop],
                    requests[begin:end],
                    plan.core_pages(core_table),
                    offsets[begin:end],
                    out=converted,
                    block_tables=block_tables,
                    seq_lens=counts,
                    scratch=compact_scratch,
                    bitmap=bitmap,
                    max_keys=self.max_keys,
                    max_capacity=region,
                    zero_row=fast_rows,
                    group_base=begin,
                    group_dense=dense[begin:end],
                    # Valid counts: TP ranks all-gather only the rows' columns
                    # that short contexts can fill; later ones may be stale.
                    lengths=plan_counts[first:stop],
                    tokens_per_program=_NVFP4_CONVERT_TOKENS,
                    num_warps=_NVFP4_CONVERT_WARPS,
                )
                converted_attention(
                    slice(token_base + first, token_base + stop),
                    block_tables[:num_rows],
                    counts[:num_rows],
                    _NVFP4_PREFILL_FMHA_ROWS,
                )

        def gathered_kv(gather):
            """DCP: the round's requests' core K/V gathered into TP's paging."""
            pages = gather_prefill_pages(
                dcp_comm.group,
                dcp_pages,
                gather,
                gather_buffer,
                core_page_regions(self.head_size, PAGE),
            )
            keys, values = pages.view(-1, *kv_cache.shape[1:]).chunk(2, dim=1)
            keys, key_scales = nvfp4_split_data_scale(keys)
            values, value_scales = nvfp4_split_data_scale(values)
            return (keys, values), (key_scales, value_scales)

        if self.dcp_world_size > 1 and prefill is not None:
            assert indexer.dcp_rounds is not None
            for plan, gather, token_start in indexer.dcp_rounds:
                kv, scales = gathered_kv(gather)
                base = decode_tokens + token_start
                nvfp4_prefill(plan, kv, scales, base, self.valid_counts_buffer[base:])
        elif prefill is not None and self.nvfp4_kv:
            nvfp4_prefill(
                prefill,
                (key_cache, value_cache),
                block_scales,
                decode_tokens,
                self.valid_counts_buffer,
            )
        elif prefill is not None:
            tokens, unions = slice(decode_tokens, num_tokens), prefill.unions
            sizes = self.valid_counts_buffer[: len(unions)]
            if prefill.core == "union":
                flash(
                    query[tokens].view(-1, self.num_heads, self.head_size),
                    output[tokens].view(-1, self.num_heads, self.head_size),
                    unions,
                    sizes,
                    cu_seqlens_q=prefill.batch_starts,
                    max_seqlen_q=prefill.group,
                    mask_mod=sdsa_mask_mod,
                    aux_tensors=[prefill.mask],
                )
            else:  # each one-token group's union is its token's slots
                for start in range(0, len(unions), _CORE_MAX_ROWS):
                    part = slice(start, start + _CORE_MAX_ROWS)
                    slots, first = unions[part], decode_tokens + start
                    if prefill.core == "token":  # as the K and the V list
                        slots = block_tables[: len(slots)]
                        slots.copy_(unions[part, None, :top_k])
                    tokens = slice(first, first + len(slots))
                    per_token(prefill.core, tokens, slots, sizes[part])
        return output[:num_tokens]

    def _dcp_native_check(
        self,
        q: torch.Tensor,
        ref_out: torch.Tensor,
        ref_lse: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor],
        block_scales: tuple[torch.Tensor, torch.Tensor],
        indexer: SdsaIndexerMetadata,
        kept: torch.Tensor,
        num_rows: int,
        rows_per_request: int,
        top_k: int,
        bmm1_scale: float,
        bmm2_scale: float,
    ) -> None:
        """VLLM_SDSA_NVFP4_NATIVE_CHECK under DCP (debug, eager launches
        only): the native kernel next to the conversion path's partial
        outputs and LSEs of this rank's rows with kept keys; running
        bitwise-equal fraction, mean / max |diff|, LSE max |diff| and the
        decode rows' kept union / selected keys, logged every 20 checks."""
        from vllm.models.nemotron_shortcut.nvidia.sdsa import nvfp4_native as nv

        heads = q.shape[1]
        block_n, warps, stages, splits = nv.launch_config(
            heads, num_rows, num_compute_units(q.device.index)
        )
        got = torch.empty_like(ref_out)
        got_lse = torch.empty_like(ref_lse)
        nv.nvfp4_native_decode(
            q if q.is_contiguous() else q.contiguous(),
            kv,
            block_scales,
            self.topk_indices_buffer[:num_rows],
            indexer.token_requests[:num_rows],
            indexer.block_table,
            bmm1_scale,
            bmm2_scale,
            got,
            lengths=kept,
            lse=got_lse,
            top_k=top_k,
            splits=splits,
            block_n=block_n,
            num_warps=warps,
            num_stages=stages,
        )
        live = kept > 0
        ref, new = ref_out[live].float(), got[live].float()
        st = self.nvfp4_native_stats
        d = (new - ref).abs()
        fin = torch.isfinite(ref_lse[live])
        st["checks"] = st.get("checks", 0) + 1
        st["values"] = st.get("values", 0) + ref.numel()
        st["bitwise"] = st.get("bitwise", 0) + int(
            (got[live].view(torch.int16) == ref_out[live].view(torch.int16)).sum()
        )
        st["sum_abs"] = st.get("sum_abs", 0.0) + float(d.sum())
        st["max_abs"] = max(st.get("max_abs", 0.0), float(d.max()) if d.numel() else 0.0)
        st["sum_ref_abs"] = st.get("sum_ref_abs", 0.0) + float(ref.abs().sum())
        if bool(fin.any()):
            ld = (got_lse[live][fin] - ref_lse[live][fin]).abs().max()
            st["lse_max"] = max(st.get("lse_max", 0.0), float(ld))
        if rows_per_request > 1:
            n = min(num_rows // rows_per_request, 8)
            pos = self.topk_indices_buffer[: n * rows_per_request]
            ks = kept[: n * rows_per_request]
            for r in range(n):
                sel = [
                    pos[r * rows_per_request + i, : int(ks[r * rows_per_request + i])]
                    for i in range(rows_per_request)
                ]
                keys = torch.cat(sel)
                st["union_keys"] = st.get("union_keys", 0) + int(torch.unique(keys).numel())
                st["sel_keys"] = st.get("sel_keys", 0) + int(keys.numel())
        if st["checks"] % 20 == 1:
            logger.info(
                "SDSA DCP NVFP4 native check (%d launches, %d values): bitwise %.4f, "
                "mean |diff| %.3g (mean |out| %.3g), max |diff| %.3g, LSE max |diff| "
                "%.3g; decode kept union / selected keys %.3f",
                st["checks"],
                st["values"],
                st["bitwise"] / max(1, st["values"]),
                st["sum_abs"] / max(1, st["values"]),
                st["sum_ref_abs"] / max(1, st["values"]),
                st["max_abs"],
                st.get("lse_max", 0.0),
                st.get("union_keys", 0) / max(1, st.get("sel_keys", 0)),
            )

    def _forward_dcp(
        self,
        *,
        query: torch.Tensor,
        output: torch.Tensor,
        indexer: SdsaIndexerMetadata,
        comm,
        partial: torch.Tensor,
        partial_lse: torch.Tensor,
        counters: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor],
        block_scales: tuple[torch.Tensor, torch.Tensor],
        scales: tuple[float, float],
        workspace: torch.Tensor,
        converted: torch.Tensor,
        compact: tuple[torch.Tensor, ...],
        row_offsets: torch.Tensor,
        decode_groups: int,
        decode_region: int,
        block_tables: torch.Tensor,
        counts: torch.Tensor,
        zero_row: int,
        union: bool | None = None,
    ) -> None:
        """DCP (sdsa/dcp.py): every row attends with all heads over this
        rank's share of its Top-K (local positions at the front of the Top-K
        buffer's row, their number in the valid-counts buffer), each kept key
        converted from NVFP4 once per request (rows of one request) or per row;
        the ranks' outputs merge by their LSEs and this rank keeps its heads,
        in `output`."""
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.sdsa.token_sparse import compact_nvfp4_kv_cache

        from vllm.models.nemotron_shortcut.nvidia.mixed_fast import (
            fmha_config_setter,
            one_launch_split,
        )

        rows_per_request = indexer.decode_rows
        requests = indexer.num_decodes
        num_rows = requests * rows_per_request
        if num_rows == 0:
            return
        max_tokens, top_k = self.topk_indices_buffer.shape
        split = self.dcp_requests_per_token
        heads = self.dcp_heads // split
        query_all = comm.gather_query(
            query[:num_rows].view(num_rows, self.num_heads, self.head_size)
        )
        keys, values = converted.chunk(2, dim=-1)
        bmm1_scale, bmm2_scale = scales
        out_scale = 1.0
        if _DCP_FMHA_UNIT_BMM2 and getattr(comm, "supports_output_scale", False):
            bmm2_scale, out_scale = 1.0, bmm2_scale
        out, lse = partial[:num_rows], partial_lse[:num_rows]
        # The combine may want them in its own (symmetric) buffers.
        own = getattr(comm, "partial_buffers", lambda rows: None)(num_rows)
        if own is not None:
            out, lse = own
        kept = self.valid_counts_buffer

        def attend(tokens: slice, tables: torch.Tensor, lengths: torch.Tensor):
            q = query_all[tokens].reshape(len(lengths), heads, self.head_size)
            o = out[tokens].view_as(q)
            stats = lse[tokens].view(len(lengths), heads)
            step = _DCP_FMHA_CONFIG_ROWS
            for begin in range(0, len(lengths), _DCP_FMHA_LAUNCH_ROWS):
                end = min(begin + _DCP_FMHA_LAUNCH_ROWS, len(lengths))
                full = one_launch_split(end - begin, step) if step else 0
                ranges = ([(begin, begin + full, step)] if full else []) + [
                    (first, min(first + (step or end), end), 0)
                    for first in range(begin + full, end, step or end)
                ]
                for first, stop, config in ranges:
                    part = slice(first, stop)
                    if config:
                        fmha_config_setter()(config)  # type: ignore[misc]
                    try:
                        trtllm_batch_decode_with_kv_cache(
                            q[part],
                            (keys, values),
                            workspace,
                            tables[part],
                            lengths[part],
                            top_k,
                            bmm1_scale=bmm1_scale,
                            bmm2_scale=bmm2_scale,
                            out=o[part],
                            backend="trtllm-gen",
                            uses_shared_paged_kv_idx=False,
                            multi_ctas_kv_counter_buffer=counters,
                            sparse_top_k=top_k,
                            lse=stats[part],
                        )
                    finally:
                        if config:
                            fmha_config_setter()(0)  # type: ignore[misc]

        tokens_per_launch = min(max_tokens, _CORE_MAX_ROWS) // split
        compact_scratch, bitmap, group_ids, decode_offsets = compact
        native = False
        if self.nvfp4_native and split == 1:
            # VLLM_SDSA_NVFP4_NATIVE: every row attends over its kept keys
            # straight from the NVFP4 cache (sdsa/nvfp4_native.py), with its
            # base-2 LSE for the merge; no conversion launches.
            from vllm.models.nemotron_shortcut.nvidia.sdsa import nvfp4_native as nv

            capturing = torch.cuda.is_current_stream_capturing()
            try:
                block_n, warps, stages, splits = nv.launch_config(
                    heads, num_rows, num_compute_units(query.device.index)
                )
                slots, part = nv.scratch_views(
                    block_tables, converted, num_rows, top_k, heads, splits
                )
                q = query_all[:num_rows].reshape(num_rows, heads, self.head_size)
                nv.nvfp4_native_decode(
                    q if q.is_contiguous() else q.contiguous(),
                    kv,
                    block_scales,
                    self.topk_indices_buffer[:num_rows],
                    indexer.token_requests[:num_rows],
                    indexer.block_table,
                    bmm1_scale,
                    bmm2_scale,
                    out[:num_rows].view(num_rows, heads, self.head_size),
                    lengths=kept[:num_rows],
                    lse=lse[:num_rows].view(num_rows, heads),
                    top_k=top_k,
                    slots=slots,
                    part=part,
                    splits=splits,
                    block_n=block_n,
                    num_warps=warps,
                    num_stages=stages,
                )
                native = True
            except Exception as e:  # host-side refusal (compile, shapes)
                if capturing:
                    raise
                logger.warning(
                    "SDSA DCP NVFP4 native decode failed on %d rows (%s): this "
                    "layer takes the conversion path from now on",
                    num_rows,
                    e,
                )
                self.nvfp4_native = False
        convert: dict = dict(
            out=converted,
            block_tables=block_tables,
            seq_lens=counts,
            scratch=compact_scratch,
            bitmap=bitmap,
            max_keys=self.max_keys,
            zero_row=zero_row,
            requests_per_row=split,
            tokens_per_program=_NVFP4_CONVERT_TOKENS,
            num_warps=_NVFP4_CONVERT_WARPS,
        )
        if union is None:  # MDG's padded calls pass the unpadded batch's choice
            union = rows_per_request > 1 and requests >= _NVFP4_UNION_MIN_DECODES
        if native:
            pass
        elif union:
            # Each request's kept keys once: its rows overlap.
            per_launch = min(decode_groups, tokens_per_launch // rows_per_request)
            for first in range(0, requests, per_launch):
                end = min(first + per_launch, requests)
                tokens = slice(first * rows_per_request, end * rows_per_request)
                count = (tokens.stop - tokens.start) * split
                compact_nvfp4_kv_cache(
                    kv,
                    block_scales,
                    self.topk_indices_buffer[tokens],
                    indexer.token_requests[tokens],
                    group_ids[first:end],
                    indexer.block_table,
                    decode_offsets[: end - first],
                    max_capacity=decode_region,
                    group_base=first,
                    lengths=kept[tokens],
                    **convert,
                )
                attend(tokens, block_tables[:count], counts[:count])
        else:
            # Each row its own group: only its kept keys are converted.
            per_launch = min(len(row_offsets), tokens_per_launch)
            for start in range(0, num_rows, per_launch):
                stop = min(start + per_launch, num_rows)
                tokens = slice(start, stop)
                count = (stop - start) * split
                compact_nvfp4_kv_cache(
                    kv,
                    block_scales,
                    self.topk_indices_buffer[tokens],
                    group_ids[start:stop],
                    indexer.token_requests[tokens],
                    indexer.block_table,
                    row_offsets[: stop - start],
                    max_capacity=top_k,
                    group_base=start,
                    lengths=kept[tokens],
                    **convert,
                )
                attend(tokens, block_tables[:count], counts[:count])
        if (
            not native
            and self.nvfp4_native_check
            and split == 1
            and not torch.cuda.is_current_stream_capturing()
        ):
            self.nvfp4_native_calls += 1
            if self.nvfp4_native_calls % self.nvfp4_native_check == 0:
                self._dcp_native_check(
                    query_all[:num_rows].reshape(num_rows, heads, self.head_size),
                    out[:num_rows].view(num_rows, heads, self.head_size),
                    lse[:num_rows].view(num_rows, heads),
                    kv,
                    block_scales,
                    indexer,
                    kept[:num_rows],
                    num_rows,
                    rows_per_request,
                    top_k,
                    bmm1_scale,
                    bmm2_scale,
                )
        # A row may keep none of its Top-K here: weight it 0 in the merge (one
        # fill per run, not per launch; the one-wave combine reads the kept
        # counts itself).
        into = own is not None and out_scale == 1.0 and getattr(comm, "combines_into", False)
        if not (into and getattr(comm, "folds_lse_mask", lambda rows: False)(num_rows)):
            lse.masked_fill_(kept[:num_rows, None] == 0, float("-inf"))
        dest = output[:num_rows].view(num_rows, -1)
        if into:
            comm.combine(out, lse, dest=dest)
            return
        merged = (
            comm.combine(out, lse, out_scale)
            if out_scale != 1.0
            else comm.combine(out, lse)
        )
        dest.copy_(merged.view(num_rows, -1))
