# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA under decode context parallelism (DCP): the decode path.

With `--decode-context-parallel-size W` and W equal to the TP size, the DCP
ranks are the TP ranks and each rank's SDSA caches (core K/V and indexer keys)
hold the keys at positions `rank, rank + W, ...` (interleave 1): local key `j`
is position `W * j + rank`, at local position `j` of the request's pages. A
query row then, on every rank:

1. scores its rank's keys (the indexer runs every row on every rank, over a
   quarter of the keys: per GPU the same bytes as TP's split by request) and
   takes their exact local Top-K;
2. finds the exact global K-th largest score T by a radix select over the
   ranks' local Top-K scores: four rounds, each a 256-bin histogram of one
   byte of the scores' order keys (among the keys that match the bytes found
   so far), all-gathered (FP16 counts, exact up to K) and summed. Every global
   Top-K key is in its owner's local Top-K, so T is the global one. The rank
   keeps its keys above T and its share of the keys equal to T: the ranks'
   tie counts are known to all, and the ties a row needs are split as evenly
   as they allow (lower ranks first for the remainder), which keeps the
   ranks' attention work balanced when many keys tie. Which tied keys TP's
   selector keeps is unspecified too (gvr_2 is exact up to ties);
3. attends with all query heads (gathered in FP8: the query arrives quantized
   with the layer's per-tensor scale, so these are the bits TP attends with)
   over its kept keys, converted once from NVFP4 to FP8, and returns each
   row's LSE (base 2, FP32) with its BF16 partial output;
4. merges the ranks' partial outputs in FP32 by their LSEs and keeps its own
   heads (an all-to-all of partial outputs and LSEs).

The merge reorders the softmax sums, so outputs are not bit-identical to TP's.
Nothing here runs unless DCP is on.
"""

from __future__ import annotations

import dataclasses
import functools
import os
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.models.nemotron_shortcut.nvidia.sdsa import dcp_push as _push
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

# The Lamport one-shot all-gather takes at most this many bytes per rank
# (CustomAllreduce's MNNVL all-gather limit at 4 ranks).
_CUSTOM_ALL_GATHER_BYTES = 4 << 20
# Radix select: 4 rounds of 8 bits cover a 32-bit order key.
RADIX_BINS = 256
RADIX_ROUNDS = 4
# Rows per selection exchange: one Lamport all-gather of FP16 histograms.
MAX_EXCHANGE_ROWS = _CUSTOM_ALL_GATHER_BYTES // (2 * RADIX_BINS)
# Backends (defaults: the faster in [internal] at B=128-200 x 1-6 rows). The query
# gather: "lamport" (the TP group's Lamport all-gather + a head transpose;
# 20 us for 2.4 MB/rank) or "direct" (vLLM's symmetric-memory multicast
# gather, 91 us there: it runs min(tokens, ranks) CTAs, sized for MLA's
# one-token decode). The combine: "direct" (vLLM's symmetric-memory A2A) or
# "nccl" (vLLM's NCCL A2A combine); both ~85 us at B200x6.
_QUERY_GATHER = os.environ.get("VLLM_SDSA_DCP_QUERY_GATHER", "lamport")
_COMBINE = os.environ.get("VLLM_SDSA_DCP_COMBINE", "direct")


def dcp_local_lengths(lengths: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """The keys among the first `lengths` positions that rank `rank` of `world`
    holds at interleave 1: positions p < lengths with p % world == rank.

    >>> dcp_local_lengths(torch.tensor([0, 1, 4, 5, 7]), 1, 4).tolist()
    [0, 1, 1, 2, 2]
    """
    return torch.div(lengths - rank + world - 1, world, rounding_mode="floor").clamp(
        min=0
    )


@triton.jit
def _order_keys(values):
    """uint32 keys that order like the FP32 `values` (no NaNs), -0.0 like +0.0.
    No value's key is 0, which marks an empty slot."""
    bits = values.to(tl.uint32, bitcast=True)
    bits = tl.where(values == 0.0, tl.zeros_like(bits), bits)
    sign = tl.full(bits.shape, 0x80000000, tl.uint32)
    ones = tl.full(bits.shape, 0xFFFFFFFF, tl.uint32)
    return tl.where((bits & sign) != 0, bits ^ ones, bits | sign)


@triton.jit
def _threshold_bin(
    gathered, rank_stride, row_stride, row, need, W: tl.constexpr, BINS: tl.constexpr
):
    """The bin of a row's summed histograms that holds its need-th largest key:
    (bin, keys in higher bins, each rank's count in the bin). The bin is -1 if
    the row has fewer than `need` keys."""
    ranks = tl.arange(0, W)
    bins = tl.arange(0, BINS)
    counts = tl.load(
        gathered + ranks[:, None] * rank_stride + row * row_stride + bins[None, :]
    ).to(tl.int32)
    total = tl.sum(counts, axis=0)
    at_or_above = tl.sum(total, axis=0) - tl.cumsum(total, axis=0) + total
    found = tl.sum((at_or_above >= need).to(tl.int32), axis=0) - 1
    above = tl.sum(tl.where(bins > found, total, 0), axis=0)
    at_rank = tl.sum(tl.where(bins[None, :] == found, counts, 0), axis=1)
    return found, above, at_rank


@triton.jit
def _tie_share(ties, needed, rank, W: tl.constexpr, K: tl.constexpr):
    """Rank `rank`'s share of `needed` tied keys, rank w holding ties[w]: the
    smallest level x with sum(min(ties, x)) >= needed; every rank takes
    min(ties, x - 1), and the first ranks that hold x or more one more each
    until `needed` is met."""
    ranks = tl.arange(0, W)
    lo = needed * 0
    hi = lo + K
    for _ in tl.static_range(12):  # 2**12 > K
        mid = (lo + hi) // 2
        enough = tl.sum(tl.minimum(ties, mid), axis=0) >= needed
        hi = tl.where(enough, mid, hi)
        lo = tl.where(enough, lo, mid + 1)
    base = tl.minimum(ties, lo - 1)
    rest = needed - tl.sum(base, axis=0)
    full = (ties >= lo).to(tl.int32)
    extra = tl.where((full != 0) & (tl.cumsum(full, axis=0) - full < rest), 1, 0)
    return tl.sum(tl.where(ranks == rank, base + extra, 0), axis=0)


@triton.jit
def _dcp_radix_kernel(
    scores,
    scores_stride,
    local_top,
    top_stride,
    keys,
    keys_stride,
    gathered,
    rank_stride,
    hist,
    hist_stride,
    state,
    K: tl.constexpr,
    W: tl.constexpr,
    BINS: tl.constexpr,
    ROUND: tl.constexpr,
):
    """One radix round of a row: round 0 turns the row's local Top-K scores
    into order keys (0: empty slot) and counts their top bytes; round r > 0
    first takes the previous round's threshold digit from the gathered
    histograms, then counts the next byte of the keys that match the digits
    so far. state[row] holds (digits so far, keys still needed below them);
    needed -1: the row has fewer than K keys, all of them kept."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, K)
    if ROUND == 0:
        positions = tl.load(local_top + row * top_stride + cols)
        valid = positions >= 0
        values = tl.load(
            scores + row * scores_stride + tl.maximum(positions, 0),
            mask=valid,
            other=0.0,
        )
        key = _order_keys(values)
        key = tl.where(valid, key, tl.zeros_like(key))
        tl.store(keys + row * keys_stride + cols, key.to(tl.int32, bitcast=True))
        prefix = row.to(tl.int32) * 0
        need = prefix + K
        match = valid
    else:
        prefix = tl.load(state + row * 2)
        need = tl.load(state + row * 2 + 1)
        found, above, _ = _threshold_bin(
            gathered, rank_stride, BINS, row, need, W, BINS
        )
        live = need > 0
        hit = live & (found >= 0)
        prefix = tl.where(hit, prefix * BINS + found, prefix)
        need = tl.where(hit, need - above, tl.where(live, -1, need))
        key = tl.load(keys + row * keys_stride + cols).to(tl.uint32, bitcast=True)
        top_bits = (key >> (32 - 8 * ROUND)).to(tl.int32)
        match = (key != 0) & (top_bits == prefix) & (need > 0)
    digit = ((key >> (24 - 8 * ROUND)) & 255).to(tl.int32)
    digit = tl.where(match, digit, 0)
    counts = tl.histogram(digit, BINS, mask=match)
    tl.store(hist + row * hist_stride + tl.arange(0, BINS), counts.to(tl.float16))
    tl.store(state + row * 2, prefix)
    tl.store(state + row * 2 + 1, need)


@triton.jit
def _dcp_keep_kernel(
    keys,
    keys_stride,
    local_top,
    top_stride,
    gathered,
    rank_stride,
    state,
    out,
    out_stride,
    counts,
    rank,
    K: tl.constexpr,
    W: tl.constexpr,
    BINS: tl.constexpr,
    CLEAR: tl.constexpr,
):
    """After the last round: T is the digits found plus the last round's
    threshold digit. Keep this rank's keys above T and its share of the keys
    equal to T (in slot order); write their local positions to the front of
    out[row] (-1 after them with CLEAR) and their count to counts[row]."""
    row = tl.program_id(0).to(tl.int64)
    prefix = tl.load(state + row * 2)
    need = tl.load(state + row * 2 + 1)
    found, above, at_rank = _threshold_bin(
        gathered, rank_stride, BINS, row, need, W, BINS
    )
    every = need < 0
    threshold = (prefix.to(tl.uint32) << 8) | tl.maximum(found, 0).to(tl.uint32)
    share = _tie_share(at_rank, need - above, rank, W, K)
    cols = tl.arange(0, K)
    key = tl.load(keys + row * keys_stride + cols).to(tl.uint32, bitcast=True)
    valid = key != 0
    tie = valid & (key == threshold)
    tie_index = tl.cumsum(tie.to(tl.int32), axis=0) - tie.to(tl.int32)
    keep = valid & ((key > threshold) | (tie & (tie_index < share)) | every)
    keep_int = keep.to(tl.int32)
    slot = tl.cumsum(keep_int, axis=0) - keep_int
    kept = tl.sum(keep_int, axis=0)
    positions = tl.load(local_top + row * top_stride + cols)
    tl.store(out + row * out_stride + slot, positions, mask=keep)
    if CLEAR:
        tl.store(out + row * out_stride + cols, -1, mask=cols >= kept)
    tl.store(counts + row, kept)


def keep_global_top_k(
    comm: SdsaDcpComm,
    scores: torch.Tensor,
    local_top: torch.Tensor,
    keys: torch.Tensor,
    hist: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    clear: bool = False,
) -> None:
    """Each row's share of its exact global Top-K (sdsa/dcp.py step 2): this
    rank's kept local positions to the front of `out`, their count to
    `counts`. `local_top` holds each row's local Top-K positions into its
    `scores` row (-1: empty); `keys` ([rows, K] int32), `hist` ([rows, 256]
    FP16) and `state` ([rows, 2] int32) are scratch. One radix round's
    exchange per Lamport all-gather (at most MAX_EXCHANGE_ROWS rows)."""
    rows, top_k = local_top.shape
    if not rows:
        return
    fused = comm.fused_select
    if fused is not None and rows <= fused.max_rows:
        fused(scores, local_top, out, counts, clear, keys=keys)
        return
    assert rows <= MAX_EXCHANGE_ROWS and hist.dtype == torch.float16
    args = dict(K=top_k, W=comm.world, BINS=RADIX_BINS)
    gathered = hist
    for round_ in range(RADIX_ROUNDS):
        # Round 0 gathers the scores at random positions of the row: more
        # warps keep more of those loads in flight.
        _dcp_radix_kernel[(rows,)](
            scores,
            scores.stride(0),
            local_top,
            local_top.stride(0),
            keys,
            keys.stride(0),
            gathered,
            rows * RADIX_BINS,
            hist,
            hist.stride(0),
            state,
            ROUND=round_,
            num_warps=8 if round_ == 0 else 4,
            **args,
        )
        gathered = comm.all_gather_rows(hist)
    _dcp_keep_kernel[(rows,)](
        keys,
        keys.stride(0),
        local_top,
        local_top.stride(0),
        gathered,
        rows * RADIX_BINS,
        state,
        out,
        out.stride(0),
        counts,
        comm.rank,
        CLEAR=clear,
        num_warps=4,
        **args,
    )


@triton.jit
def _dcp_signal_kernel(epoch, peer_flags, rank, W: tl.constexpr):
    """Advance the combine's epoch and publish it as this rank's flag on every
    rank, after the stream's earlier writes (the partial outputs)."""
    value = tl.load(epoch) + 1
    tl.store(epoch, value)
    for peer in tl.static_range(W):
        flags = tl.load(peer_flags + peer).to(tl.pointer_type(tl.int32))
        tl.atomic_xchg(flags + rank, value.to(tl.int32), sem="release", scope="sys")


@triton.jit
def _dcp_pull_combine_kernel(
    peer_out,
    peer_lse,
    flags,
    epoch,
    out,
    out_stride,
    rank,
    errors,
    spin_limit,
    out_scale,
    H: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
):
    """Once every rank's flag reaches this call's epoch, merge this rank's
    heads of a row from all ranks' partial outputs (read over NVLink): FP32
    weights exp2(lse - max) / sum, zero-weight sources not read, as vLLM's
    direct A2A combine; the FP32 sum times out_scale is rounded once."""
    row = tl.program_id(0).to(tl.int64)
    want = tl.load(epoch).to(tl.int32)
    ranks = tl.arange(0, W)
    zero = tl.zeros([W], tl.int32)
    seen = tl.atomic_add(flags + ranks, zero, sem="acquire", scope="sys")
    ready = tl.min((seen >= want).to(tl.int32), axis=0)
    spins = 0
    while (ready == 0) & (spins < spin_limit):
        seen = tl.atomic_add(flags + ranks, zero, sem="acquire", scope="sys")
        ready = tl.min((seen >= want).to(tl.int32), axis=0)
        spins += 1
    if ready == 0:
        tl.atomic_add(errors, 1)
    heads = rank * H + tl.arange(0, H)
    dims = tl.arange(0, D)
    lse_row = row * (W * H) + heads
    top = tl.full([H], float("-inf"), tl.float32)
    for source in tl.static_range(W):
        lses = tl.load(peer_lse + source).to(tl.pointer_type(tl.float32))
        value = tl.load(lses + lse_row)
        value = tl.where((value != value) | (value == float("inf")), float("-inf"), value)
        top = tl.maximum(top, value)
    top = tl.where(top == float("-inf"), 0.0, top)
    total = tl.zeros([H], tl.float32)
    for source in tl.static_range(W):
        lses = tl.load(peer_lse + source).to(tl.pointer_type(tl.float32))
        value = tl.load(lses + lse_row)
        value = tl.where((value != value) | (value == float("inf")), float("-inf"), value)
        total += tl.exp2(value - top)
    inverse = tl.where(total > 0.0, 1.0 / total, 0.0)
    acc = tl.zeros([H, D], tl.float32)
    for source in tl.static_range(W):
        lses = tl.load(peer_lse + source).to(tl.pointer_type(tl.float32))
        value = tl.load(lses + lse_row)
        value = tl.where((value != value) | (value == float("inf")), float("-inf"), value)
        weight = tl.exp2(value - top) * inverse
        outs = tl.load(peer_out + source).to(tl.pointer_type(tl.bfloat16))
        part = tl.load(
            outs + row * (W * H * D) + heads[:, None] * D + dims[None, :],
            mask=(weight > 0.0)[:, None],
            other=0.0,
        )
        acc += part.to(tl.float32) * weight[:, None]
    acc = acc * out_scale
    local = tl.arange(0, H)
    tl.store(
        out + row * out_stride + local[:, None] * D + dims[None, :],
        acc.to(out.dtype.element_ty),
    )


class _PullCombine:
    """The combine as a pull (experimental, VLLM_SDSA_DCP_COMBINE=pull): the
    FMHA writes its partial outputs and LSEs into symmetric memory; after an
    epoch handshake (release / acquire, system scope) each rank reads its
    heads' partials from all ranks over NVLink and merges them in FP32. No
    send-side copy. The next call's FMHA overwrites the buffers only after the
    next query gather, which every rank enters after this combine's reads."""

    def __init__(self, group, device, max_num_tokens, heads_per_rank, head_dim):
        from vllm.v1.attention.ops.cp_common import DirectCPWorkspace

        self.world, self.rank = group.world_size, group.rank_in_group
        self.heads, self.head_dim = heads_per_rank, head_dim
        self.max_num_tokens = max_num_tokens
        workspace = DirectCPWorkspace(group.device_group, device, 1)
        heads = self.world * heads_per_rank
        out, self.peer_out = workspace._allocate(
            (1, max_num_tokens, heads, head_dim), torch.bfloat16
        )
        lse, self.peer_lse = workspace._allocate((1, max_num_tokens, heads), torch.float32)
        flags, self.peer_flags = workspace._allocate((1, self.world), torch.int32)
        self.out, self.lse, self.flags = out[0], lse[0], flags[0]
        self.workspace = workspace
        self.epoch = torch.zeros(1, dtype=torch.int64, device=self.out.device)
        self.errors = torch.zeros(1, dtype=torch.int32, device=self.out.device)
        # About a second of waiting for a peer, then count an error and go on.
        self.spin_limit = 1 << 20

    def buffers(self, num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.out[:num_tokens], self.lse[:num_tokens]

    def __call__(
        self, partial: torch.Tensor, lse: torch.Tensor, scale: float = 1.0
    ) -> torch.Tensor:
        num_tokens = partial.shape[0]
        assert partial.data_ptr() == self.out.data_ptr()
        assert lse.data_ptr() == self.lse.data_ptr()
        _dcp_signal_kernel[(1,)](
            self.epoch, self.peer_flags[0], self.rank, W=self.world, num_warps=1
        )
        merged = partial.new_empty(num_tokens, self.heads, self.head_dim)
        _dcp_pull_combine_kernel[(num_tokens,)](
            self.peer_out[0],
            self.peer_lse[0],
            self.flags,
            self.epoch,
            merged,
            self.heads * self.head_dim,
            self.rank,
            self.errors,
            self.spin_limit,
            float(scale),
            H=self.heads,
            D=self.head_dim,
            W=self.world,
            num_warps=4,
        )
        return merged


class SdsaDcpComm:
    """The DCP collectives of SDSA's decode path, shared by its layers.

    `group` is the DCP group, whose ranks must be the TP group's in the same
    order (DCP reuses the TP ranks): rank r keeps the query heads TP gives it.
    """

    def __init__(
        self,
        max_num_tokens: int,
        heads_per_rank: int,
        head_dim: int,
        device: torch.device,
        use_direct: bool = True,
        query_gather: str = _QUERY_GATHER,
        combine: str = _COMBINE,
    ) -> None:
        from vllm.distributed.parallel_state import get_dcp_group, get_tp_group

        self.group = get_dcp_group()
        self.world, self.rank = self.group.world_size, self.group.rank_in_group
        tp = get_tp_group()
        if (tp.world_size, tp.rank_in_group, tp.ranks) != (
            self.world,
            self.rank,
            self.group.ranks,
        ):
            raise NotImplementedError(
                "SDSA DCP needs the DCP group to be the TP group "
                f"(TP {tp.ranks}, DCP {self.group.ranks})"
            )
        self.heads_per_rank, self.head_dim = heads_per_rank, head_dim
        self.query_backend, self.combine_backend = query_gather, combine
        self.query_gather = self.output_combine = self.pull = None
        self.fused_select = self.exact = None
        from . import dcp_fused

        if dcp_fused.WAVE:
            self.fused_select = dcp_fused.WaveSelect(self.group, device)
            self.exact = dcp_fused.WaveCombine(
                self.group,
                device,
                max_num_tokens,
                heads_per_rank,
                head_dim,
                select=self.fused_select,
            )
            combine = "exact"
        if dcp_fused.FUSED_SELECT:
            self.fused_select = dcp_fused.FusedSelect(self.group, device)
        if dcp_fused.FUSED_COMBINE:
            self.exact = dcp_fused.ExactPullCombine(
                self.group, device, max_num_tokens, heads_per_rank, head_dim
            )
            combine = "exact"
        if combine == "pull":
            self.pull = _PullCombine(
                self.group, device, max_num_tokens, heads_per_rank, head_dim
            )
        if use_direct and query_gather == "direct":
            from vllm.v1.attention.ops.dcp import get_direct_dcp_q_gather_workspace

            self.query_gather = get_direct_dcp_q_gather_workspace(
                self.group,
                device,
                max_num_tokens,
                heads_per_rank,
                head_dim,
                torch.float8_e4m3fn,
                1,
            )
        if use_direct and combine == "direct":
            from vllm.v1.attention.ops.dcp import get_direct_dcp_a2a_workspace

            self.output_combine = get_direct_dcp_a2a_workspace(
                self.group,
                device,
                max_num_tokens,
                heads_per_rank,
                head_dim,
                torch.bfloat16,
                1,
            )
        logger.info_once(
            "SDSA DCP%d: query gather %s, output combine %s, selection exchange %s",
            self.world,
            "direct (symmetric memory)" if self.query_gather else query_gather,
            "direct (symmetric memory)"
            if self.output_combine
            else "pull (symmetric memory)"
            if self.pull
            else "one-wave exact pull (symmetric memory, VLLM_SDSA_DCP_FUSED=2)"
            if dcp_fused.WAVE
            else "exact pull (symmetric memory, VLLM_SDSA_DCP_FUSED)"
            if self.exact
            else "NCCL A2A",
            "in-kernel, one wave (VLLM_SDSA_DCP_FUSED=2)"
            if dcp_fused.WAVE
            else "in-kernel (VLLM_SDSA_DCP_FUSED)"
            if self.fused_select
            else "custom all-gather"
            if self._has_custom_all_gather()
            else "NCCL",
            scope="global",
        )

    @staticmethod
    def _has_custom_all_gather() -> bool:
        from vllm.distributed import get_tp_group

        communicator = get_tp_group().device_communicator
        ca_comm = getattr(communicator, "ca_comm", None)
        return ca_comm is not None and not ca_comm.disabled

    def gather_query(self, query: torch.Tensor) -> torch.Tensor:
        """`[T, H, D]` FP8 query heads of this rank -> `[T, W * H, D]`."""
        workspace = self.query_gather
        num_tokens = query.shape[0]
        if workspace is not None and num_tokens <= workspace.max_num_tokens:
            return workspace.gather(query)
        if (
            self.query_backend == "lamport"
            and query.is_contiguous()
            and query[0].nbytes % 16 == 0
            and query.nbytes <= _CUSTOM_ALL_GATHER_BYTES
        ):
            from vllm.models.common.ops.sequence_parallel import sp_all_gather

            # FP8 bytes as FP32 words; the Lamport kernel delivers the word of
            # four FP8 values (0, 0, 0, -0) as (0, 0, 0, 0), the same products.
            words = sp_all_gather(query.view(num_tokens, -1).view(torch.float32))
            # [W, T] blocks of this rank's heads -> [T, W]: moved as 8-byte
            # words (an FP8 byte-wise copy costs 4x more at B200x6).
            blocks = words.view(torch.int64).view(self.world, num_tokens, -1)
            gathered = blocks.transpose(0, 1).reshape(num_tokens, -1)
            return gathered.view(query.dtype).view(
                num_tokens, self.world * query.shape[1], query.shape[2]
            )
        gathered = self.group.all_gather(query.view(torch.uint8), dim=1)
        return gathered.view(query.dtype)

    def partial_buffers(
        self, num_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Where the FMHA must write `num_tokens` rows of partial outputs and
        LSEs for combine() (the pull's symmetric buffers), else None."""
        pull = self.exact or self.pull
        if pull is None or num_tokens > pull.max_num_tokens:
            return None
        return pull.buffers(num_tokens)

    @property
    def combines_into(self) -> bool:
        """combine() can write into a given output (`dest`)."""
        return self.exact is not None

    def folds_lse_mask(self, num_tokens: int) -> bool:
        """combine() of `num_tokens` rows in the partial buffers weighs 0 a
        rank that kept none of a row's Top-K by itself (no LSE mask needed)."""
        folds = getattr(self.exact, "folds_mask", None)
        return folds is not None and folds(num_tokens)

    @property
    def supports_output_scale(self) -> bool:
        """combine() can scale the FP32 merge before its one rounding (pull)."""
        return self.pull is not None

    def combine(
        self,
        partial: torch.Tensor,
        lse: torch.Tensor,
        scale: float = 1.0,
        dest: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`[T, W * H, D]` partial outputs and `[T, W * H]` base-2 LSEs -> this
        rank's `[T, H, D]`, merged in FP32 (times `scale`, pull only; into
        `dest`, `[T, H * D]`, exact pull only)."""
        exact = self.exact
        if exact is not None and partial.data_ptr() == exact.out.data_ptr():
            assert scale == 1.0
            return exact(partial, lse, dest)
        assert dest is None
        if self.pull is not None and partial.data_ptr() == self.pull.out.data_ptr():
            return self.pull(partial, lse, scale)
        assert scale == 1.0, "only the pull combine applies an output scale"
        workspace = self.output_combine
        if workspace is not None and partial.shape[0] <= workspace.max_num_tokens:
            return workspace.lse_reduce(partial, lse, False)
        from vllm.v1.attention.ops.dcp import dcp_a2a_lse_reduce

        return dcp_a2a_lse_reduce(
            partial, lse, cp_group=self.group, is_lse_base_on_e=False
        )

    def all_gather_rows(self, x: torch.Tensor) -> torch.Tensor:
        """`[rows, C]` -> `[W, rows, C]` (one Lamport all-gather's worth)."""
        from vllm.models.common.ops.sequence_parallel import sp_all_gather

        return sp_all_gather(x).view(self.world, *x.shape)


@functools.cache
def get_sdsa_dcp_comm(
    max_num_tokens: int, heads_per_rank: int, head_dim: int, device: Any
) -> SdsaDcpComm:
    return SdsaDcpComm(max_num_tokens, heads_per_rank, head_dim, torch.device(device))


def select_dcp(
    *,
    comm: SdsaDcpComm,
    packed_query: torch.Tensor,
    query_scales: torch.Tensor | None,
    key_cache: torch.Tensor,
    key_scales: torch.Tensor | None,
    block_table: torch.Tensor,
    group_lengths: torch.Tensor,
    group_requests: torch.Tensor,
    rows_per_group: int,
    row_lengths: torch.Tensor,
    scores: torch.Tensor,
    local_top: torch.Tensor,
    keys: torch.Tensor,
    hist: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    topk_workspace: torch.Tensor,
) -> None:
    """Each row's share of its exact global Top-K, as local key positions.

    Rows come in groups of `rows_per_group` consecutive rows of one request
    (`group_requests`, rows of `block_table`), scored over the group's
    `group_lengths` local keys; row r selects among its `row_lengths[r]`.
    `scores`, `local_top`, `keys`, `hist` and `state` are scratch of at least
    a panel's rows (`scores` as wide as the most local keys); `out` gets each
    row's kept local positions (then stale entries) and `counts` their
    number."""
    from flashinfer.sdsa import indexer_scores
    from flashinfer.topk_varlen.kernels.gvr2_topk_host import run_varlen

    groups = len(group_lengths)
    top_k = out.shape[1]
    panel_rows = min(scores.shape[0], MAX_EXCHANGE_ROWS)
    panel_groups = max(1, panel_rows // rows_per_group)
    for first in range(0, groups, panel_groups):
        last = min(first + panel_groups, groups)
        rows = slice(first * rows_per_group, last * rows_per_group)
        count = rows.stop - rows.start
        panel = scores[:count]
        indexer_scores(
            packed_query[rows],
            key_cache,
            block_table,
            group_lengths[first:last],
            requests=group_requests[first:last],
            scores=panel,
            query_scales=None if query_scales is None else query_scales[rows],
            key_scales=key_scales,
        )
        top = local_top[:count]
        run_varlen(
            panel,
            None,
            row_lengths[rows],
            top,
            next_n=1,
            max_seq_len=panel.shape[1],
            workspace=topk_workspace,
            top_k=top_k,
        )
        keep_global_top_k(
            comm,
            panel,
            top,
            keys[:count],
            hist[:count],
            state[:count],
            out[rows],
            counts[rows],
        )


# Prefill under DCP ("gather", stage 2): a step's prefill requests run TP's
# prefill path unchanged (SdsaPrefillPlan's selection, then the NVFP4 prefill
# core, for this rank's query heads) over their whole context, gathered from
# the ranks' shards into a workspace paged as TP's caches: the same bytes in
# the same pages as TP's, so prefill rows are TP's to the bit. Per SDSA layer
# and cache (indexer keys in `select`, core K/V in the core): pack the
# requests' local pages, all-gather them, interleave them into TP's pages.
# Workspace page g of a request holds its positions PAGE g .. PAGE g + PAGE - 1:
# position p is local position p // W of rank p % W, so the page takes slots
# (PAGE / W) (g % W) .. + PAGE / W - 1 of local page g // W from every rank.
# The gather buffers: W M workspace pages, W M received and M packed local
# pages, M = prefill_gather_capacity (1.5 GiB: ~2.5M positions of context per
# round). A step whose prefills need more gathers them in rounds of requests
# (`prefill_gather_rounds`); only a request the buffer cannot hold alone takes
# the decode-row path (every token a one-row group; exact, slower).
PREFILL_GATHER_BYTES = (
    int(os.environ.get("VLLM_SDSA_DCP_PREFILL_GATHER_MB", "1536")) << 20
)
# NVFP4 V scales: TRT-LLM's HND swizzle transposes the token and scale-group
# axes within each run of this many tokens (FlashInfer's _token_sparse_nvfp4).
_V_SCALE_SWIZZLE_TOKENS = 4


def prefill_gather_capacity(page_bytes: int, world: int) -> int:
    """Local pages M (summed over a step's prefill requests) that the gather
    buffers hold, for pages of at most `page_bytes`."""
    return PREFILL_GATHER_BYTES // ((2 * world + 1) * page_bytes)


def prefill_gather_buffers(
    page_bytes: int, world: int, device: torch.device
) -> torch.Tensor | None:
    """The gather's persistent buffer (requested on every call, the profiling
    run included, so its memory is counted), or None if gathering is off."""
    from vllm.v1.worker.workspace import current_workspace_manager

    capacity = prefill_gather_capacity(page_bytes, world)
    if capacity <= 0:
        return None
    return current_workspace_manager().get_persistent(
        "sdsa_dcp_prefill_gather",
        ((2 * world + 1) * capacity * page_bytes,),
        torch.uint8,
    )


def prefill_gather_rounds(
    context_lens: list[int], world: int, capacity: int
) -> list[tuple[int, int]] | None:
    """Consecutive runs [first, last) of prefill requests of `context_lens`
    positions whose local pages fit `capacity` together, in order; None if a
    request alone does not fit.

    >>> prefill_gather_rounds([193072, 191024, 190500], 4, 1600)
    [(0, 2), (2, 3)]
    >>> prefill_gather_rounds([3000, 64], 4, 1600)
    [(0, 2)]
    >>> prefill_gather_rounds([1048576], 4, 1600) is None
    True
    """
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import PAGE

    pages = (np.asarray(context_lens, dtype=np.int64) + PAGE - 1) // PAGE
    local = ((pages + world - 1) // world).tolist()
    if not local or max(local) > capacity:
        return None
    rounds, first, used = [], 0, 0
    for index, need in enumerate(local):
        if used + need > capacity:
            rounds.append((first, index))
            first, used = index, 0
        used += need
    rounds.append((first, len(local)))
    return rounds


@dataclasses.dataclass
class DcpPrefillGather:
    """One step's gather plan (built by the indexer's metadata builder):
    `pack_pages` [M] are the cache pages of the prefill requests' local pages,
    in order; `sources` [N] give workspace page g's packed local page j and
    quarter q as j * W + q; `table` maps each prefill request's TP pages to
    workspace pages (the prefill plan's block table)."""

    pack_pages: torch.Tensor
    sources: torch.Tensor
    table: torch.Tensor
    num_local: int
    num_pages: int


def build_prefill_gather(
    context_lens: list[int],
    block_table: torch.Tensor,
    world: int,
    capacity: int,
    device: torch.device,
) -> DcpPrefillGather | None:
    """The gather plan for prefill requests of `context_lens` positions (upper
    bounds; this step's tokens included) whose local pages are the rows of
    `block_table`; None if more than `capacity` local pages.

    >>> import numpy as np
    >>> plan = build_prefill_gather(
    ...     [130, 64], torch.tensor([[7, 8], [5, 0]]), 4, 10, torch.device("cpu")
    ... )
    >>> plan.pack_pages.tolist(), plan.sources.tolist(), plan.table.tolist()
    ([7, 5], [0, 1, 2, 4], [[0, 1, 2], [3, 0, 0]])
    """
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import PAGE
    from vllm.utils.torch_utils import async_tensor_h2d

    pages = (np.asarray(context_lens, dtype=np.int64) + PAGE - 1) // PAGE
    local = (pages + world - 1) // world
    num_pages, num_local = int(pages.sum()), int(local.sum())
    if num_local > capacity or num_pages == 0:
        return None
    requests = np.arange(len(pages))
    page_first = np.cumsum(pages) - pages
    local_first = np.cumsum(local) - local
    page = np.arange(num_pages) - np.repeat(page_first, pages)
    table = np.zeros((len(pages), int(pages.max())), dtype=np.int32)
    table[np.repeat(requests, pages), page] = np.arange(num_pages)
    sources = (np.repeat(local_first, pages) + page // world) * world + page % world
    local_rows = np.repeat(requests, local)
    local_cols = np.arange(num_local) - np.repeat(local_first, local)
    rows = async_tensor_h2d(local_rows.astype(np.int64), device, torch.int64)
    cols = async_tensor_h2d(local_cols.astype(np.int64), device, torch.int64)
    return DcpPrefillGather(
        pack_pages=block_table[rows, cols],
        sources=async_tensor_h2d(sources.astype(np.int32), device, torch.int32),
        table=async_tensor_h2d(table, device, torch.int32),
        num_local=num_local,
        num_pages=num_pages,
    )


@triton.jit
def _dcp_interleave_kernel(
    received,
    received_bytes,
    out,
    out_bytes,
    sources,
    num_local,
    PAGE_WORDS: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    W: tl.constexpr,
    A_WORD: tl.constexpr,
    A_WORDS: tl.constexpr,
    B_WORD: tl.constexpr,
    B_WORDS: tl.constexpr,
    C_WORD: tl.constexpr,
    C_WORDS: tl.constexpr,
    D_WORD: tl.constexpr,
    D_WORDS: tl.constexpr,
    S_BYTE: tl.constexpr,
    S_BYTES: tl.constexpr,
    SWIZZLE: tl.constexpr,
):
    """Workspace page g from the received pages [W, M, page]: token t comes
    from rank t % W, slot (PAGE / W) q + t // W of packed local page j
    (sources[g] = j W + q). Regions A-D hold *_WORDS 4-byte words per token
    (from word *_WORD of the page); region S holds S_BYTES scale bytes per
    token in TRT-LLM's HND swizzle over runs of SWIZZLE tokens."""
    g = tl.program_id(0).to(tl.int64)
    code = tl.load(sources + g)
    local = (code // W).to(tl.int64)
    quarter = code % W
    token = tl.arange(0, PAGE_TOKENS)
    slot = quarter * (PAGE_TOKENS // W) + token // W
    source = (token % W).to(tl.int64) * num_local + local
    src = received + source[:, None] * PAGE_WORDS
    dst = out + g * PAGE_WORDS
    if A_WORDS > 0:
        w = tl.arange(0, A_WORDS)[None, :]
        x = tl.load(src + A_WORD + slot[:, None] * A_WORDS + w)
        tl.store(dst + A_WORD + token[:, None] * A_WORDS + w, x)
    if B_WORDS > 0:
        w = tl.arange(0, B_WORDS)[None, :]
        x = tl.load(src + B_WORD + slot[:, None] * B_WORDS + w)
        tl.store(dst + B_WORD + token[:, None] * B_WORDS + w, x)
    if C_WORDS > 0:
        w = tl.arange(0, C_WORDS)[None, :]
        x = tl.load(src + C_WORD + slot[:, None] * C_WORDS + w)
        tl.store(dst + C_WORD + token[:, None] * C_WORDS + w, x)
    if D_WORDS > 0:
        w = tl.arange(0, D_WORDS)[None, :]
        x = tl.load(src + D_WORD + slot[:, None] * D_WORDS + w)
        tl.store(dst + D_WORD + token[:, None] * D_WORDS + w, x)
    if S_BYTES > 0:
        per_group: tl.constexpr = S_BYTES // SWIZZLE
        d = tl.arange(0, S_BYTES)[None, :]
        inner = (d // per_group) * S_BYTES + (d % per_group) * SWIZZLE
        s_slot = slot[:, None]
        s_token = token[:, None]
        src_off = (s_slot // SWIZZLE) * (SWIZZLE * S_BYTES) + inner + s_slot % SWIZZLE
        dst_off = (s_token // SWIZZLE) * (SWIZZLE * S_BYTES) + inner + s_token % SWIZZLE
        src_bytes = received_bytes + source[:, None] * (4 * PAGE_WORDS) + S_BYTE
        x = tl.load(src_bytes + src_off)
        tl.store(out_bytes + g * (4 * PAGE_WORDS) + S_BYTE + dst_off, x)


def indexer_page_regions(key_bytes: int, scale_bytes: int, page: int) -> dict:
    """An indexer page: `page` keys of key_bytes, then their scale_bytes each."""
    regions = {"A": (0, key_bytes)}
    if scale_bytes:
        regions["B"] = (page * key_bytes, scale_bytes)
    return regions


def core_page_regions(head_size: int, page: int) -> dict:
    """An NVFP4 core page: K then V, each `page` tokens' packed values then
    their scales (K linear, V in TRT-LLM's HND swizzle)."""
    data, scales = head_size // 2, head_size // 16
    side = page * (data + scales)
    return {
        "A": (0, data),
        "B": (page * data, scales),
        "C": (side, data),
        "S": (side + page * data, scales),
    }


def gather_prefill_pages(
    group: Any,
    pages: torch.Tensor,
    plan: DcpPrefillGather,
    buffer: torch.Tensor,
    regions: dict,
) -> torch.Tensor:
    """The workspace pages (uint8 `[capacity, page_bytes]`, the plan's first N
    filled) from this rank's cache pages `[num_pages, page_bytes]` (uint8;
    rows may be strided): pack, all-gather (NCCL), interleave. The buffer is
    [W C core pages: workspace][W C: received][C: packed]; the workspace view
    keeps one address and shape (launch replays key on layouts)."""
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import PAGE

    if _push.PAGES:  # VLLM_NM4_DCP_AG: the same bytes over symmetric memory
        out = _push.gather_pages(group, pages, plan, buffer, regions)
        if out is not None:
            return out
    world = group.world_size
    page_bytes = pages.shape[1]
    num_local, num_pages = plan.num_local, plan.num_pages
    region = buffer.numel() // (2 * world + 1) * world
    assert page_bytes % 4 == 0 and world * num_local * page_bytes <= region
    assert num_local * page_bytes <= buffer.numel() - 2 * region
    out = buffer[: region // page_bytes * page_bytes].view(-1, page_bytes)
    received = buffer[region : region + world * num_local * page_bytes]
    received = received.view(world * num_local, page_bytes)
    packed = buffer[2 * region : 2 * region + num_local * page_bytes]
    packed = packed.view(num_local, page_bytes)
    torch.index_select(pages, 0, plan.pack_pages, out=packed)
    communicator = group.device_communicator
    pynccl = getattr(communicator, "pynccl_comm", None)
    if pynccl is not None and not pynccl.disabled:
        pynccl.all_gather(received, packed)
    else:
        torch.distributed.all_gather_into_tensor(
            received, packed, group=group.device_group
        )
    words = {}
    for name in "ABCD":
        offset, size = regions.get(name, (0, 0))
        assert offset % 4 == 0 and size % 4 == 0
        words[f"{name}_WORD"], words[f"{name}_WORDS"] = offset // 4, size // 4
    s_offset, s_size = regions.get("S", (0, 0))
    _dcp_interleave_kernel[(num_pages,)](
        received.view(torch.int32),
        received,
        out.view(torch.int32),
        out,
        plan.sources,
        num_local,
        PAGE_WORDS=page_bytes // 4,
        PAGE_TOKENS=PAGE,
        W=world,
        S_BYTE=s_offset,
        S_BYTES=s_size,
        SWIZZLE=_V_SCALE_SWIZZLE_TOKENS,
        num_warps=4,
        **words,
    )
    return out
