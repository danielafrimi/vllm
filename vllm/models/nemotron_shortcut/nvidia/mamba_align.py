# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compact Mamba align copies (VLLM_NM4_MAMBA_ALIGN_COMPACT) and their verify
mode (VLLM_NM4_MAMBA_ALIGN_COMPACT_VERIFY), moved here from
vllm/v1/worker/mamba_utils.py. Core keeps the flags, the verify fields and
the two `if compact:` branches, which import this module at call time;
importing it installs the methods below on MambaSpecDecodeGPUContext."""
import torch

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.worker.replayssm_utils import mamba_state_copy_boundary
from vllm.v1.worker.mamba_utils import (
    _ALIGN_COMPACT_VERIFY,
    _memcpy_u64_tiled,
    _TEMPORAL_TILES,
    logger,
    MambaSpecDecodeGPUContext,
)


class _CompactAlignMethods:
    """Methods of MambaSpecDecodeGPUContext, installed on it at the end of this module."""

    def _precopy_compact(
        self,
        num_reqs: int,
        state_idx_gpu: torch.Tensor,
        src_col_gpu: torch.Tensor,
        token_bias_gpu: torch.Tensor,
        idx_mapping: torch.Tensor | None,
    ) -> None:
        precopy_mamba_align_compact_kernel[(self.num_states, _TEMPORAL_TILES)](
            state_idx_gpu,
            src_col_gpu,
            token_bias_gpu,
            self.block_table_ptrs,
            self.block_table_stride_req,
            self.state_base_addrs,
            self.state_block_strides,
            self.state_elem_sizes,
            self.state_inner_sizes,
            self.state_conv_widths,
            self.state_group_indices,
            self.state_dim_row_count,
            self.state_dim_row_stride,
            idx_mapping,
            num_reqs,
            COPY_BLOCK_SIZE=1024,
            CONV_STATE_DIM_FIRST=is_conv_state_dim_first(),
            HAS_IDX_MAPPING=idx_mapping is not None,
            ZERO_TEMPORAL_TOKEN_BIAS=self.replayssm is not None,
            TEMPORAL_TILES=_TEMPORAL_TILES,
            SCAN_BLOCK=_COMPACT_SCAN_BLOCK,
            SKIP_TEMPORAL_STATE_COPY=self.frv is not None,
        )

    def _postprocess_compact(
        self,
        num_reqs: int,
        num_accepted_tokens_gpu: torch.Tensor,
        state_idx_gpu: torch.Tensor,
        new_num_computed_tokens_gpu: torch.Tensor,
        idx_mapping: torch.Tensor,
    ) -> None:
        accepted_snapshot = self.num_accepted_tokens_snapshot
        accepted_snapshot.copy_(num_accepted_tokens_gpu)
        postprocess_mamba_align_compact_kernel[(self.num_states, _TEMPORAL_TILES)](
            accepted_snapshot,
            state_idx_gpu,
            new_num_computed_tokens_gpu,
            self.block_table_ptrs,
            self.block_table_stride_req,
            self.state_base_addrs,
            self.state_block_strides,
            self.state_elem_sizes,
            self.state_inner_sizes,
            self.state_conv_widths,
            self.state_group_indices,
            self.state_dim_row_count,
            self.state_dim_row_stride,
            num_accepted_tokens_gpu,
            idx_mapping,
            num_reqs,
            block_size=self.block_size,
            COPY_BLOCK_SIZE=1024,
            CONV_STATE_DIM_FIRST=is_conv_state_dim_first(),
            SKIP_TEMPORAL_STATE_COPY=self.replayssm is not None or self.frv is not None,
            TEMPORAL_TILES=_TEMPORAL_TILES,
            SCAN_BLOCK=_COMPACT_SCAN_BLOCK,
        )

    # ---- VLLM_NM4_MAMBA_ALIGN_COMPACT_VERIFY (debug: host syncs) ----
    def _verify_blocks(
        self, req_slots: torch.Tensor, cols: torch.Tensor
    ) -> list[torch.Tensor]:
        """Physical block ids of (req slot, block column) for each state."""
        by_group = [
            bt[req_slots, cols].long() if req_slots.numel() else req_slots.long()
            for bt in self.verify_block_tables
        ]
        return [by_group[g] for g in self.verify_state_groups]

    def _verify_gather(self, blocks: list[torch.Tensor]) -> list[torch.Tensor]:
        return [s[b].clone() for s, b in zip(self.verify_states, blocks)]

    def _verify_scatter(
        self, blocks: list[torch.Tensor], values: list[torch.Tensor]
    ) -> None:
        for s, b, v in zip(self.verify_states, blocks, values):
            if b.numel():
                s[b] = v

    @staticmethod
    def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
        if a.numel() == 0 and b.numel() == 0:
            return True
        return torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )

    def _verify_precopy(
        self,
        num_reqs: int,
        state_idx_gpu: torch.Tensor,
        src_col_gpu: torch.Tensor,
        token_bias_gpu: torch.Tensor,
        idx_mapping: torch.Tensor | None,
    ) -> None:
        args = (num_reqs, state_idx_gpu, src_col_gpu, token_bias_gpu, idx_mapping)
        with gpu_sync_allowed():
            if idx_mapping is not None:
                reqs = idx_mapping[:num_reqs].long()
                reqs = reqs[reqs >= 0]
            else:
                reqs = torch.arange(num_reqs, device=state_idx_gpu.device)
            src = src_col_gpu[reqs].long()
            dst = state_idx_gpu[reqs].long()
            need = (src >= 0) & (src != dst)
            blocks = self._verify_blocks(reqs[need], dst[need])
            saved = self._verify_gather(blocks)
            self.run_fused_precopy(*args, compact=False)
            ref = self._verify_gather(blocks)
            self._verify_scatter(blocks, saved)
            self._precopy_compact(*args)
            got = self._verify_gather(blocks)
            bad = [i for i, (a, b) in enumerate(zip(ref, got))
                   if not self._bits_equal(a, b)]
            if bad:
                logger.error(
                    "NM4 mamba align compact verify precopy MISMATCH: states %s, "
                    "requests %s; keeping the fused kernel's result",
                    bad[:8],
                    reqs[need].tolist()[:16],
                )
                self._verify_scatter(blocks, ref)
            _verify_record("precopy", int(need.sum().item()), len(bad))

    def _verify_postprocess(
        self,
        num_reqs: int,
        num_accepted_tokens_gpu: torch.Tensor,
        state_idx_gpu: torch.Tensor,
        new_num_computed_tokens_gpu: torch.Tensor,
        idx_mapping: torch.Tensor,
    ) -> None:
        args = (
            num_reqs,
            num_accepted_tokens_gpu,
            state_idx_gpu,
            new_num_computed_tokens_gpu,
            idx_mapping,
        )
        with gpu_sync_allowed():
            bs = self.block_size
            reqs = idx_mapping[:num_reqs].long()
            reqs = reqs[reqs >= 0]
            acc = num_accepted_tokens_gpu[reqs].long()
            src = state_idx_gpu[reqs].long()
            new_computed = new_num_computed_tokens_gpu[reqs].long()
            running = new_computed - acc + 1
            aligned = torch.div(new_computed, bs, rounding_mode="floor") * bs
            bias = aligned - running
            dest = torch.div(aligned, bs, rounding_mode="floor") - 1
            act = (aligned >= running) & ((src != dest) | (bias != 0))
            blocks = self._verify_blocks(reqs[act], dest[act])
            saved = self._verify_gather(blocks)
            acc_before = num_accepted_tokens_gpu.clone()
            self.run_fused_postprocess_align(*args, compact=False)
            ref = self._verify_gather(blocks)
            ref_acc = num_accepted_tokens_gpu.clone()
            self._verify_scatter(blocks, saved)
            num_accepted_tokens_gpu.copy_(acc_before)
            self._postprocess_compact(*args)
            got = self._verify_gather(blocks)
            bad = [i for i, (a, b) in enumerate(zip(ref, got))
                   if not self._bits_equal(a, b)]
            bad_acc = not torch.equal(ref_acc, num_accepted_tokens_gpu)
            if bad or bad_acc:
                logger.error(
                    "NM4 mamba align compact verify postprocess MISMATCH: states "
                    "%s, accepted counts differ %s, requests %s; keeping the "
                    "fused kernel's result",
                    bad[:8],
                    bad_acc,
                    reqs[act].tolist()[:16],
                )
                self._verify_scatter(blocks, ref)
                num_accepted_tokens_gpu.copy_(ref_acc)
            _verify_record(
                "postprocess", int(act.sum().item()), len(bad) + int(bad_acc)
            )


_COMPACT_SCAN_BLOCK = 256


_verify_state: dict[str, dict[str, int]] = {
    kind: {"left": _ALIGN_COMPACT_VERIFY, "calls": 0, "copy_calls": 0, "reqs": 0,
           "bad": 0}
    for kind in ("precopy", "postprocess")
}


def _verify_active(kind: str) -> bool:
    st = _verify_state[kind]
    return st["left"] > 0 and st["calls"] < 50 * _ALIGN_COMPACT_VERIFY


def _verify_record(kind: str, num_copy_reqs: int, bad: int) -> None:
    st = _verify_state[kind]
    st["calls"] += 1
    st["reqs"] += num_copy_reqs
    st["bad"] += bad
    if num_copy_reqs:
        st["copy_calls"] += 1
        st["left"] -= 1
    if st["calls"] == 1 or not _verify_active(kind):
        logger.info(
            "NM4 mamba align compact verify %s %s: calls %d, calls with copies "
            "%d, copied requests %d, mismatches %d",
            kind,
            "DONE" if not _verify_active(kind) else "started",
            st["calls"],
            st["copy_calls"],
            st["reqs"],
            st["bad"],
        )


@triton.jit
def _copy_mamba_state_block_nr(
    state_idx,
    bt_row_idx,
    src_col,
    dst_col,
    token_bias,
    block_table_ptrs_ptr,
    block_table_stride_req,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    tile_idx,
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
):
    """`_copy_mamba_state_block` with if/else instead of early returns, so the
    compact kernels can call it inside their request loop (Triton rejects or
    cannot inline a callee that returns early there). Same loads, addresses
    and copies, branch for branch."""
    state_base_addr = tl.load(state_base_addrs_ptr + state_idx)
    state_block_stride = tl.load(state_block_strides_ptr + state_idx)
    state_elem_size = tl.load(state_elem_sizes_ptr + state_idx)
    state_inner_size = tl.load(state_inner_sizes_ptr + state_idx)
    conv_width = tl.load(state_conv_widths_ptr + state_idx)

    group_idx = tl.load(state_group_indices_ptr + state_idx).to(tl.int64)
    group_base_addr = tl.load(block_table_ptrs_ptr + group_idx)
    block_table_typed = group_base_addr.to(tl.pointer_type(tl.int32))
    block_table_base = block_table_typed + bt_row_idx * block_table_stride_req

    dest_block_id = tl.load(block_table_base + dst_col).to(tl.int64)
    dst_addr = state_base_addr + dest_block_id * state_block_stride

    is_conv_state = conv_width > 0

    if is_conv_state:
        if tile_idx == 0:
            src_block_id = tl.load(block_table_base + src_col).to(tl.int64)
            src_block_addr = state_base_addr + src_block_id * state_block_stride
            num_dst_tokens = conv_width - token_bias
            if CONV_STATE_DIM_FIRST:
                dim_rows = tl.load(state_dim_row_count_ptr + state_idx)
                row_stride = tl.load(state_dim_row_stride_ptr + state_idx)
                offsets = tl.arange(0, COPY_BLOCK_SIZE)
                for token_idx in range(0, num_dst_tokens):
                    for row_base in range(0, dim_rows, COPY_BLOCK_SIZE):
                        rows = row_base + offsets
                        mask = rows < dim_rows
                        src_byte_addr = (
                            src_block_addr
                            + rows * row_stride
                            + (token_idx + token_bias) * state_elem_size
                        )
                        dst_byte_addr = (
                            dst_addr + rows * row_stride + token_idx * state_elem_size
                        )
                        if state_elem_size == 2:
                            src_u16 = src_byte_addr.to(tl.pointer_type(tl.uint16))
                            dst_u16 = dst_byte_addr.to(tl.pointer_type(tl.uint16))
                            data_u16 = tl.load(src_u16, mask=mask)
                            tl.store(dst_u16, data_u16, mask=mask)
                        elif state_elem_size == 4:
                            src_u32 = src_byte_addr.to(tl.pointer_type(tl.uint32))
                            dst_u32 = dst_byte_addr.to(tl.pointer_type(tl.uint32))
                            data_u32 = tl.load(src_u32, mask=mask)
                            tl.store(dst_u32, data_u32, mask=mask)
                        else:
                            for byte_idx in range(0, state_elem_size):
                                src_u8 = (src_byte_addr + byte_idx).to(
                                    tl.pointer_type(tl.uint8)
                                )
                                dst_u8 = (dst_byte_addr + byte_idx).to(
                                    tl.pointer_type(tl.uint8)
                                )
                                data_u8 = tl.load(src_u8, mask=mask)
                                tl.store(dst_u8, data_u8, mask=mask)
            else:
                token_bytes = state_inner_size * state_elem_size
                if (src_block_id != dest_block_id) | (token_bias == 0):
                    src_addr = src_block_addr + token_bias.to(tl.int64) * token_bytes
                    copy_size = num_dst_tokens.to(tl.int64) * token_bytes
                    _memcpy_u64_tiled(
                        src_addr,
                        dst_addr,
                        copy_size,
                        tile_idx,
                        COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,
                        NUM_TILES=1,
                    )
                else:
                    for token_idx in range(0, num_dst_tokens):
                        src_token = (
                            src_block_addr + (token_idx + token_bias) * token_bytes
                        )
                        dst_token = dst_addr + token_idx * token_bytes
                        _memcpy_u64_tiled(
                            src_token,
                            dst_token,
                            token_bytes,
                            tile_idx,
                            COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,
                            NUM_TILES=1,
                        )
    else:
        actual_src_block_id = tl.load(block_table_base + src_col + token_bias).to(
            tl.int64
        )
        src_addr = state_base_addr + actual_src_block_id * state_block_stride
        copy_size = state_inner_size * state_elem_size
        _memcpy_u64_tiled(
            src_addr,
            dst_addr,
            copy_size,
            tile_idx,
            COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,
            NUM_TILES=TEMPORAL_TILES,
        )


@triton.jit(do_not_specialize=["num_reqs"])
def precopy_mamba_align_compact_kernel(
    mamba_state_idx_ptr,
    src_col_ptr,
    token_bias_ptr,
    block_table_ptrs_ptr,
    block_table_stride_req: tl.int64,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    idx_mapping_ptr,
    num_reqs,
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
    HAS_IDX_MAPPING: tl.constexpr,
    ZERO_TEMPORAL_TOKEN_BIAS: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
    SCAN_BLOCK: tl.constexpr,
    SKIP_TEMPORAL_STATE_COPY: tl.constexpr = False,  # VLLM_NM4_GDP_FRV
):
    """`precopy_mamba_align_fused_kernel` with the request scan in the CTA.

    Grid: (num_states, TEMPORAL_TILES). Each CTA tests every batch row with
    the fused kernel's condition and copies its (state, tile) slice for the
    rows that cross a block, in batch order, through the same
    `_copy_mamba_state_block`. The copies are the same bytes; the grid has
    num_reqs times fewer CTAs, most of which found nothing to copy.
    """
    state_idx = tl.program_id(0)
    tile_idx = tl.program_id(1)
    if SKIP_TEMPORAL_STATE_COPY:
        if tl.load(state_conv_widths_ptr + state_idx) == 0:
            return
    # Conv states copy in tile 0 only (`_copy_mamba_state_block`).
    if tile_idx > 0:
        if tl.load(state_conv_widths_ptr + state_idx) > 0:
            return
    lanes = tl.arange(0, SCAN_BLOCK)
    for start in range(0, num_reqs, SCAN_BLOCK):
        batch = start + lanes
        valid = batch < num_reqs
        if HAS_IDX_MAPPING:
            req = tl.load(idx_mapping_ptr + batch, mask=valid, other=-1)
            valid = valid & (req >= 0)
        else:
            req = batch
        src = tl.load(src_col_ptr + req, mask=valid, other=-1)
        dst = tl.load(mamba_state_idx_ptr + req, mask=valid, other=-1)
        todo = (valid & (src >= 0) & (src != dst)).to(tl.int32)
        num_todo = tl.sum(todo, axis=0)
        if num_todo > 0:
            rank = tl.cumsum(todo, axis=0) * todo
            for k in range(0, num_todo):
                pick = rank == k + 1
                req_idx = tl.sum(tl.where(pick, req, 0), axis=0)
                src_col = tl.sum(tl.where(pick, src, 0), axis=0)
                dst_col = tl.sum(tl.where(pick, dst, 0), axis=0)
                token_bias = tl.load(token_bias_ptr + req_idx)
                if ZERO_TEMPORAL_TOKEN_BIAS:
                    conv_width = tl.load(state_conv_widths_ptr + state_idx)
                    token_bias = tl.where(conv_width > 0, token_bias, 0)
                _copy_mamba_state_block_nr(
                    state_idx,
                    req_idx,
                    src_col,
                    dst_col,
                    token_bias,
                    block_table_ptrs_ptr,
                    block_table_stride_req,
                    state_base_addrs_ptr,
                    state_block_strides_ptr,
                    state_elem_sizes_ptr,
                    state_inner_sizes_ptr,
                    state_conv_widths_ptr,
                    state_group_indices_ptr,
                    state_dim_row_count_ptr,
                    state_dim_row_stride_ptr,
                    tile_idx,
                    COPY_BLOCK_SIZE,
                    CONV_STATE_DIM_FIRST,
                    TEMPORAL_TILES,
                )


@triton.jit(do_not_specialize=["num_reqs"])
def postprocess_mamba_align_compact_kernel(
    num_accepted_tokens_ptr,
    mamba_state_idx_ptr,
    new_num_computed_ptr,
    block_table_ptrs_ptr,
    block_table_stride_req: tl.int64,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    num_accepted_tokens_out_ptr,
    idx_mapping_ptr,
    num_reqs,
    block_size: tl.constexpr,
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
    SKIP_TEMPORAL_STATE_COPY: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
    SCAN_BLOCK: tl.constexpr,
):
    """`postprocess_mamba_fused_kernel` (HAS_IDX_MAPPING,
    PRECOMPUTED_NEW_COMPUTED) with the request scan in the CTA.

    Grid: (num_states, TEMPORAL_TILES). Same decisions, the same
    accepted-count reset (by the (0, 0) CTA, reading the snapshot like the
    fused kernel) and the same copies in batch order.
    """
    state_idx = tl.program_id(0)
    tile_idx = tl.program_id(1)
    conv_width = tl.load(state_conv_widths_ptr + state_idx)
    is_writer = (state_idx == 0) & (tile_idx == 0)
    # Conv states copy in tile 0 only; the writer CTA always runs.
    if tile_idx > 0:
        if conv_width > 0:
            return
    if SKIP_TEMPORAL_STATE_COPY:
        state_live = conv_width > 0
    else:
        state_live = conv_width == conv_width
    lanes = tl.arange(0, SCAN_BLOCK)
    for start in range(0, num_reqs, SCAN_BLOCK):
        batch = start + lanes
        valid = batch < num_reqs
        req = tl.load(idx_mapping_ptr + batch, mask=valid, other=-1)
        valid = valid & (req >= 0)
        num_accepted = tl.load(num_accepted_tokens_ptr + req, mask=valid, other=1)
        src_block = tl.load(mamba_state_idx_ptr + req, mask=valid, other=0)
        new_num_computed = tl.load(new_num_computed_ptr + req, mask=valid, other=0)
        num_tokens_running_state = new_num_computed - num_accepted + 1
        needs_copy, accept_token_bias, dest_block = mamba_state_copy_boundary(
            num_tokens_running_state,
            new_num_computed,
            block_size,
        )
        needs_copy = valid & needs_copy
        same_block = src_block == dest_block
        if is_writer:
            tl.store(
                num_accepted_tokens_out_ptr + req, 1, mask=needs_copy & same_block
            )
        todo = needs_copy & ((src_block != dest_block) | (accept_token_bias != 0))
        todo = todo & state_live
        todo = todo.to(tl.int32)
        num_todo = tl.sum(todo, axis=0)
        if num_todo > 0:
            rank = tl.cumsum(todo, axis=0) * todo
            for k in range(0, num_todo):
                pick = rank == k + 1
                req_idx = tl.sum(tl.where(pick, req, 0), axis=0)
                src_col = tl.sum(tl.where(pick, src_block, 0), axis=0)
                dst_col = tl.sum(tl.where(pick, dest_block, 0), axis=0)
                token_bias = tl.sum(tl.where(pick, accept_token_bias, 0), axis=0)
                _copy_mamba_state_block_nr(
                    state_idx,
                    req_idx,
                    src_col,
                    dst_col,
                    token_bias,
                    block_table_ptrs_ptr,
                    block_table_stride_req,
                    state_base_addrs_ptr,
                    state_block_strides_ptr,
                    state_elem_sizes_ptr,
                    state_inner_sizes_ptr,
                    state_conv_widths_ptr,
                    state_group_indices_ptr,
                    state_dim_row_count_ptr,
                    state_dim_row_stride_ptr,
                    tile_idx,
                    COPY_BLOCK_SIZE,
                    CONV_STATE_DIM_FIRST,
                    TEMPORAL_TILES,
                )


# Install the methods on the core class (core calls them only after importing this module).
for _name, _attr in list(vars(_CompactAlignMethods).items()):
    if not _name.startswith("__"):
        setattr(MambaSpecDecodeGPUContext, _name, _attr)
