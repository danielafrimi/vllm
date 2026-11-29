# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA DCP: the decode path's selection and combine with in-kernel exchanges.

Opt-in (`VLLM_SDSA_DCP_FUSED`: "1" both, "select" or "combine" one of them);
both produce exactly what sdsa/dcp.py's default path produces.

Selection (`FusedSelect`): sdsa/dcp.py keep_global_top_k (four radix rounds,
each a launch plus a Lamport all-gather of its histograms, then the keep
launch) as one launch. A row's program pushes each round's 256-bin histogram
straight into every rank's exchange buffer, two 12-bit counts and an 8-bit
round tag per 32-bit word, and reads the ranks' histograms of that round
from its own buffer once every word carries the round's tag (no flags, no
fences: a word is written whole). Same order keys, same digits, same keep
rule and tie split, so the kept local positions (and their order) and their
counts are those of keep_global_top_k. The round tags come from a per-row
call counter that every rank advances in the same calls; a buffer slot is
rewritten two rounds after its previous use, so a stale word never carries
the tag a reader waits for. A row's program waits only for the same row's
programs on the other ranks, which the hardware dispatches in the same
(launch) order, so the oldest waiting row always runs on every rank.

Combine (`ExactPullCombine`): the pull combine (the FMHA writes its partial
outputs and LSEs into symmetric memory; after an epoch handshake every rank
reads its heads from all ranks over NVLink) with the direct A2A combine's
arithmetic (dcp_direct_a2a_lse_reduce.cu wait_lse_combine_kernel): the same
FP32 operations in the same order (sequential LSE sum, IEEE reciprocal,
exp2 as ex2.approx.f32, weights skipped when zero, FMA accumulation over the
ranks in rank order, one rounding to BF16), written straight into the
attention output.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from .dcp import RADIX_BINS, _order_keys, _tie_share

logger = init_logger(__name__)

_MODE = os.environ.get("VLLM_SDSA_DCP_FUSED", "0")
FUSED_SELECT = _MODE in ("1", "select")
FUSED_COMBINE = _MODE in ("1", "combine")
# "2": the one-wave select and combine (WaveSelect, WaveCombine, below).
WAVE = _MODE == "2"
# Rows per fused selection launch (exchange buffer: 4 KiB per row per rank).
FUSED_SELECT_MAX_ROWS = int(os.environ.get("VLLM_SDSA_DCP_FUSED_ROWS", "2048"))
# Combine arithmetic variants, for the exactness check only (default: the
# direct combine's code as nvcc compiles it, without fast math).
_EXP2 = int(os.environ.get("VLLM_SDSA_DCP_FUSED_EXP2", "0"))
_FMA = os.environ.get("VLLM_SDSA_DCP_FUSED_FMA", "1") == "1"
# Polls of a peer before counting an error and going on: tens of seconds, as
# a rank's first call may wait for a peer still compiling the kernel.
_SPIN_LIMIT = 1 << 24
# Launch tuning (no numerical effect).
_SELECT_WARPS = int(os.environ.get("VLLM_SDSA_DCP_FUSED_SELECT_WARPS", "4"))
# A register cap lets more rows' programs run at once (each waits on its peers).
_SELECT_MAXNREG = int(os.environ.get("VLLM_SDSA_DCP_FUSED_SELECT_MAXNREG", "0")) or None
_COMBINE_WARPS = int(os.environ.get("VLLM_SDSA_DCP_FUSED_COMBINE_WARPS", "4"))


@triton.jit
def _send_hist(
    xbuf_ptrs, hist, tag, region, rank, row, MAXR: tl.constexpr, W: tl.constexpr,
    BINS: tl.constexpr,
):
    """This rank's histogram of a row to every rank's exchange buffer: bins
    2j and 2j + 1 as 12-bit counts under an 8-bit tag in word j."""
    lo, hi = tl.split(tl.reshape(hist, (BINS // 2, 2)))
    word = (tag << 24) | (hi << 12) | lo
    words = tl.arange(0, BINS // 2)
    offset = ((region * W + rank) * MAXR + row) * (BINS // 2) + words
    for peer in tl.static_range(W):
        dst = tl.load(xbuf_ptrs + peer).to(tl.pointer_type(tl.int32))
        tl.store(dst + offset, word)


@triton.jit
def _recv_hist(
    xbuf, tag, region, row, errors, spin_limit, MAXR: tl.constexpr,
    W: tl.constexpr, BINS: tl.constexpr,
):
    """All ranks' histograms of a row (`[W, BINS]` counts) once each word in
    this rank's buffer carries `tag`."""
    ranks = tl.arange(0, W)[:, None]
    words = tl.arange(0, BINS // 2)[None, :]
    ptrs = xbuf + ((region * W + ranks) * MAXR + row) * (BINS // 2) + words
    got = tl.load(ptrs, volatile=True)
    ready = tl.min(tl.min((((got >> 24) & 255) == tag).to(tl.int32), axis=1), axis=0)
    spins = 0
    while (ready == 0) & (spins < spin_limit):
        got = tl.load(ptrs, volatile=True)
        ready = tl.min(
            tl.min((((got >> 24) & 255) == tag).to(tl.int32), axis=1), axis=0
        )
        spins += 1
    if ready == 0:
        tl.atomic_add(errors, 1)
    lo = got & 4095
    hi = (got >> 12) & 4095
    return tl.reshape(tl.join(lo, hi), (W, BINS))


@triton.jit
def _bin_of(counts, need, BINS: tl.constexpr):
    """sdsa/dcp.py _threshold_bin on `[W, BINS]` counts."""
    bins = tl.arange(0, BINS)
    total = tl.sum(counts, axis=0)
    at_or_above = tl.sum(total, axis=0) - tl.cumsum(total, axis=0) + total
    found = tl.sum((at_or_above >= need).to(tl.int32), axis=0) - 1
    above = tl.sum(tl.where(bins > found, total, 0), axis=0)
    at_rank = tl.sum(tl.where(bins[None, :] == found, counts, 0), axis=1)
    return found, above, at_rank


@triton.jit
def _dcp_fused_select_kernel(
    scores,
    scores_stride,
    local_top,
    top_stride,
    out,
    out_stride,
    counts,
    xbuf,
    xbuf_ptrs,
    calls,
    errors,
    spin_limit,
    rank,
    K: tl.constexpr,
    W: tl.constexpr,
    BINS: tl.constexpr,
    MAXR: tl.constexpr,
    CLEAR: tl.constexpr,
):
    """sdsa/dcp.py _dcp_radix_kernel rounds 0-3 and _dcp_keep_kernel for one
    row, the rounds' histograms exchanged in-kernel (module docstring)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, K)
    positions = tl.load(local_top + row * top_stride + cols)
    valid = positions >= 0
    values = tl.load(
        scores + row * scores_stride + tl.maximum(positions, 0),
        mask=valid,
        other=0.0,
    )
    key = _order_keys(values)
    key = tl.where(valid, key, tl.zeros_like(key))
    call = tl.load(calls + row)
    seq = call * 4
    prefix = seq * 0
    need = prefix + K
    match = valid
    for round_ in tl.static_range(4):
        if round_ > 0:
            got = _recv_hist(
                xbuf, (seq + round_) & 255, (round_ - 1) % 2, row, errors,
                spin_limit, MAXR, W, BINS,
            )
            found, above, _ = _bin_of(got, need, BINS)
            live = need > 0
            hit = live & (found >= 0)
            prefix = tl.where(hit, prefix * BINS + found, prefix)
            need = tl.where(hit, need - above, tl.where(live, -1, need))
            top_bits = (key >> (32 - 8 * round_)).to(tl.int32)
            match = (key != 0) & (top_bits == prefix) & (need > 0)
        digit = ((key >> (24 - 8 * round_)) & 255).to(tl.int32)
        digit = tl.where(match, digit, 0)
        hist = tl.histogram(digit, BINS, mask=match)
        _send_hist(
            xbuf_ptrs, hist, (seq + round_ + 1) & 255, round_ % 2, rank, row,
            MAXR, W, BINS,
        )
    got = _recv_hist(xbuf, (seq + 4) & 255, 1, row, errors, spin_limit, MAXR, W, BINS)
    found, above, at_rank = _bin_of(got, need, BINS)
    every = need < 0
    threshold = (prefix.to(tl.uint32) << 8) | tl.maximum(found, 0).to(tl.uint32)
    share = _tie_share(at_rank, need - above, rank, W, K)
    # As _dcp_keep_kernel: valid keys are the nonzero ones; the positions are
    # read again (fewer live registers across the rounds: more rows resident).
    valid = key != 0
    positions = tl.load(local_top + row * top_stride + cols)
    tie = valid & (key == threshold)
    tie_index = tl.cumsum(tie.to(tl.int32), axis=0) - tie.to(tl.int32)
    keep = valid & ((key > threshold) | (tie & (tie_index < share)) | every)
    keep_int = keep.to(tl.int32)
    slot = tl.cumsum(keep_int, axis=0) - keep_int
    kept = tl.sum(keep_int, axis=0)
    tl.store(out + row * out_stride + slot, positions, mask=keep)
    if CLEAR:
        tl.store(out + row * out_stride + cols, -1, mask=cols >= kept)
    tl.store(counts + row, kept)
    tl.store(calls + row, call + 1)


class FusedSelect:
    """keep_global_top_k in one launch (module docstring). Buffers: per rank
    `[2, W, max_rows, BINS / 2]` int32 words in symmetric memory (a region
    per round parity), a call counter per row."""

    def __init__(self, group, device, max_rows: int = FUSED_SELECT_MAX_ROWS):
        from vllm.v1.attention.ops.cp_common import DirectCPWorkspace

        self.world, self.rank = group.world_size, group.rank_in_group
        self.max_rows = max_rows
        workspace = DirectCPWorkspace(group.device_group, device, 1)
        shape = (1, 2, self.world, max_rows, RADIX_BINS // 2)
        xbuf, self.peer_xbuf = workspace._allocate(shape, torch.int32)
        self.xbuf, self.workspace = xbuf[0], workspace
        self.calls = torch.zeros(max_rows, dtype=torch.int32, device=xbuf.device)
        self.errors = torch.zeros(1, dtype=torch.int32, device=xbuf.device)
        self.num_warps, self.maxnreg = _SELECT_WARPS, _SELECT_MAXNREG

    def __call__(
        self,
        scores: torch.Tensor,
        local_top: torch.Tensor,
        out: torch.Tensor,
        counts: torch.Tensor,
        clear: bool = False,
        keys: torch.Tensor | None = None,
    ) -> None:
        rows, top_k = local_top.shape
        assert rows <= self.max_rows and top_k < 4096
        cap = {} if self.maxnreg is None else {"maxnreg": self.maxnreg}
        _dcp_fused_select_kernel[(rows,)](
            scores,
            scores.stride(0),
            local_top,
            local_top.stride(0),
            out,
            out.stride(0),
            counts,
            self.xbuf,
            self.peer_xbuf[0],
            self.calls,
            self.errors,
            _SPIN_LIMIT,
            self.rank,
            K=top_k,
            W=self.world,
            BINS=RADIX_BINS,
            MAXR=self.max_rows,
            CLEAR=clear,
            num_warps=self.num_warps,
            **cap,
        )


@triton.jit
def _ex2(x, EXP2: tl.constexpr):
    """exp2 as CUDA's exp2f (no fast math): ex2.approx.f32 (EXP2 0); the
    flush-to-zero form (1) and Triton's own exp2 (2) for the check."""
    if EXP2 == 0:
        return tl.inline_asm_elementwise(
            "ex2.approx.f32 $0, $1;", "=r,r", [x], dtype=tl.float32,
            is_pure=True, pack=1,
        )
    elif EXP2 == 1:
        return tl.inline_asm_elementwise(
            "ex2.approx.ftz.f32 $0, $1;", "=r,r", [x], dtype=tl.float32,
            is_pure=True, pack=1,
        )
    else:
        return tl.exp2(x)


@triton.jit
def _dcp_exact_combine_kernel(
    peer_out,
    peer_lse,
    flags,
    epoch,
    dest,
    dest_stride,
    rank,
    errors,
    spin_limit,
    H: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    EXP2: tl.constexpr,
    FMA: tl.constexpr,
):
    """This rank's heads of a row from all ranks' partials (module
    docstring); the direct combine's per-(row, head) arithmetic."""
    row = tl.program_id(0).to(tl.int64)
    want = tl.load(epoch).to(tl.int32)
    ranks = tl.arange(0, W)
    seen = tl.atomic_add(flags + ranks, tl.zeros([W], tl.int32), sem="acquire", scope="sys")
    ready = tl.min((seen >= want).to(tl.int32), axis=0)
    spins = 0
    while (ready == 0) & (spins < spin_limit):
        seen = tl.atomic_add(
            flags + ranks, tl.zeros([W], tl.int32), sem="acquire", scope="sys"
        )
        ready = tl.min((seen >= want).to(tl.int32), axis=0)
        spins += 1
    if ready == 0:
        tl.atomic_add(errors, 1)
    heads = rank * H + tl.arange(0, H)
    dims = tl.arange(0, D)
    lse_ptrs = tl.load(peer_lse + ranks).to(tl.pointer_type(tl.float32))
    value = tl.load(lse_ptrs[:, None] + row * (W * H) + heads[None, :])
    value = tl.where(
        (value != value) | (value == float("inf")), float("-inf"), value
    )
    top = tl.max(value, axis=0)
    top = tl.where(top == float("-inf"), 0.0, top)
    scaled = _ex2(value - top[None, :], EXP2)
    total = tl.zeros([H], tl.float32)
    for source in tl.static_range(W):
        total += tl.sum(tl.where(ranks[:, None] == source, scaled, 0.0), axis=0)
    inverse = tl.where(total > 0.0, tl.math.div_rn(tl.full([H], 1.0, tl.float32), total), 0.0)
    weights = scaled * inverse[None, :]
    acc = tl.zeros([H, D], tl.float32)
    for source in tl.static_range(W):
        weight = tl.sum(tl.where(ranks[:, None] == source, weights, 0.0), axis=0)
        used = (weight != 0.0)[:, None]
        outs = tl.load(peer_out + source).to(tl.pointer_type(tl.bfloat16))
        part = tl.load(
            outs + row * (W * H * D) + heads[:, None] * D + dims[None, :],
            mask=used,
            other=0.0,
        ).to(tl.float32)
        if FMA:
            acc = tl.where(used, tl.fma(part, weight[:, None], acc), acc)
        else:
            acc = tl.where(used, acc + part * weight[:, None], acc)
    local = tl.arange(0, H)
    tl.store(
        dest + row * dest_stride + local[:, None] * D + dims[None, :],
        acc.to(dest.dtype.element_ty),
    )


class ExactPullCombine:
    """The pull combine (sdsa/dcp.py _PullCombine's buffers and handshake)
    with the direct combine's arithmetic, into a given output."""

    def __init__(self, group, device, max_num_tokens, heads_per_rank, head_dim):
        from .dcp import _PullCombine

        self.pull = _PullCombine(
            group, device, max_num_tokens, heads_per_rank, head_dim
        )
        self.max_num_tokens = max_num_tokens
        self.out, self.lse = self.pull.out, self.pull.lse
        self.num_warps = _COMBINE_WARPS

    def buffers(self, num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pull.buffers(num_tokens)

    def __call__(
        self,
        partial: torch.Tensor,
        lse: torch.Tensor,
        dest: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from .dcp import _dcp_signal_kernel

        pull = self.pull
        num_tokens = partial.shape[0]
        assert partial.data_ptr() == pull.out.data_ptr()
        assert lse.data_ptr() == pull.lse.data_ptr()
        if dest is None:
            dest = partial.new_empty(num_tokens, pull.heads * pull.head_dim)
        assert dest.shape[0] == num_tokens and dest.stride(-1) == 1
        assert dest[0].numel() == pull.heads * pull.head_dim
        _dcp_signal_kernel[(1,)](
            pull.epoch, pull.peer_flags[0], pull.rank, W=pull.world, num_warps=1
        )
        _dcp_exact_combine_kernel[(num_tokens,)](
            pull.peer_out[0],
            pull.peer_lse[0],
            pull.flags,
            pull.epoch,
            dest,
            dest.stride(0),
            pull.rank,
            pull.errors,
            _SPIN_LIMIT,
            H=pull.heads,
            D=pull.head_dim,
            W=pull.world,
            EXP2=_EXP2,
            FMA=_FMA,
            num_warps=self.num_warps,
        )
        return dest


# One wave (VLLM_SDSA_DCP_FUSED=2).
#
# Selection (WaveSelect): FusedSelect's exchange as two launches. The first is
# sdsa/dcp.py's radix round 0 (a row's local Top-K scores gathered from its
# score row, turned into order keys and stored, their top bytes counted) plus
# the push of that histogram to every rank as FusedSelect's round 0. It never
# waits, so it can hold the registers and warps the random gather wants. The
# second runs rounds 1-3 and the keep from the stored keys (re-read every
# round, never held across a wait): a program of few registers, so all rows
# of a call are resident at once and pay the exchange latencies once, not
# once per residency wave. Tags, regions, keys, digits, keep rule and tie
# split are FusedSelect's. It also stores each row's kept count in symmetric
# memory for WaveCombine.
#
# Combine (WaveCombine): ExactPullCombine's handshake and arithmetic with all
# of a row's loads issued at once (LSEs, the sources' kept counts, partials:
# no load waits for a weight; a zero weight still skips its source in the
# arithmetic), and the backend's LSE mask (a rank that kept none of a row's
# Top-K weighs 0) taken from the kept counts instead of written into the LSEs.
_WAVE_GATHER_WARPS = int(os.environ.get("VLLM_SDSA_DCP_WAVE_GATHER_WARPS", "8"))
_WAVE_SELECT_WARPS = int(os.environ.get("VLLM_SDSA_DCP_WAVE_SELECT_WARPS", "2"))
_WAVE_SELECT_MAXNREG = (
    int(os.environ.get("VLLM_SDSA_DCP_WAVE_SELECT_MAXNREG", "0")) or None
)
_WAVE_COMBINE_WARPS = int(os.environ.get("VLLM_SDSA_DCP_WAVE_COMBINE_WARPS", "4"))
_WAVE_COMBINE_ROWS = int(os.environ.get("VLLM_SDSA_DCP_WAVE_COMBINE_ROWS", "1"))
# Flag polls: 0 an acquire RMW (as the pull combine), 1 an acquire load.
_WAVE_SPIN = int(os.environ.get("VLLM_SDSA_DCP_WAVE_SPIN", "0"))


@triton.jit
def _wave_gather_kernel(
    scores,
    scores_stride,
    local_top,
    top_stride,
    keys,
    keys_stride,
    xbuf_ptrs,
    calls,
    rank,
    K: tl.constexpr,
    W: tl.constexpr,
    BINS: tl.constexpr,
    MAXR: tl.constexpr,
):
    """sdsa/dcp.py _dcp_radix_kernel round 0 for one row; its histogram goes
    to every rank as FusedSelect's round 0."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, K)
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
    digit = ((key >> 24) & 255).to(tl.int32)
    digit = tl.where(valid, digit, 0)
    hist = tl.histogram(digit, BINS, mask=valid)
    call = tl.load(calls + row)
    _send_hist(xbuf_ptrs, hist, (call * 4 + 1) & 255, 0, rank, row, MAXR, W, BINS)


@triton.jit
def _wave_exchange_kernel(
    keys,
    keys_stride,
    local_top,
    top_stride,
    out,
    out_stride,
    counts,
    kept_sym,
    xbuf,
    xbuf_ptrs,
    calls,
    errors,
    spin_limit,
    rank,
    K: tl.constexpr,
    W: tl.constexpr,
    BINS: tl.constexpr,
    MAXR: tl.constexpr,
    CLEAR: tl.constexpr,
):
    """_dcp_fused_select_kernel's rounds 1-3 and keep for one row, the keys
    read from `keys` (stored by _wave_gather_kernel) in every round."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, K)
    call = tl.load(calls + row)
    seq = call * 4
    prefix = seq * 0
    need = prefix + K
    for round_ in tl.static_range(1, 4):
        got = _recv_hist(
            xbuf, (seq + round_) & 255, (round_ - 1) % 2, row, errors,
            spin_limit, MAXR, W, BINS,
        )
        found, above, _ = _bin_of(got, need, BINS)
        live = need > 0
        hit = live & (found >= 0)
        prefix = tl.where(hit, prefix * BINS + found, prefix)
        need = tl.where(hit, need - above, tl.where(live, -1, need))
        key = tl.load(keys + row * keys_stride + cols).to(tl.uint32, bitcast=True)
        top_bits = (key >> (32 - 8 * round_)).to(tl.int32)
        match = (key != 0) & (top_bits == prefix) & (need > 0)
        digit = ((key >> (24 - 8 * round_)) & 255).to(tl.int32)
        digit = tl.where(match, digit, 0)
        hist = tl.histogram(digit, BINS, mask=match)
        _send_hist(
            xbuf_ptrs, hist, (seq + round_ + 1) & 255, round_ % 2, rank, row,
            MAXR, W, BINS,
        )
    got = _recv_hist(xbuf, (seq + 4) & 255, 1, row, errors, spin_limit, MAXR, W, BINS)
    found, above, at_rank = _bin_of(got, need, BINS)
    every = need < 0
    threshold = (prefix.to(tl.uint32) << 8) | tl.maximum(found, 0).to(tl.uint32)
    share = _tie_share(at_rank, need - above, rank, W, K)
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
    tl.store(kept_sym + row, kept)
    tl.store(calls + row, call + 1)


class WaveSelect:
    """keep_global_top_k as the one-wave pair of launches (section comment):
    FusedSelect's exchange buffers and call counters, plus each rank's kept
    counts in symmetric memory (`peer_kept`, for WaveCombine)."""

    def __init__(self, group, device, max_rows: int = FUSED_SELECT_MAX_ROWS):
        from vllm.v1.attention.ops.cp_common import DirectCPWorkspace

        self.world, self.rank = group.world_size, group.rank_in_group
        self.max_rows = max_rows
        workspace = DirectCPWorkspace(group.device_group, device, 1)
        shape = (1, 2, self.world, max_rows, RADIX_BINS // 2)
        xbuf, self.peer_xbuf = workspace._allocate(shape, torch.int32)
        kept, self.peer_kept = workspace._allocate((1, max_rows), torch.int32)
        self.xbuf, self.kept, self.workspace = xbuf[0], kept[0], workspace
        self.calls = torch.zeros(max_rows, dtype=torch.int32, device=xbuf.device)
        self.errors = torch.zeros(1, dtype=torch.int32, device=xbuf.device)
        self.gather_warps = _WAVE_GATHER_WARPS
        self.num_warps, self.maxnreg = _WAVE_SELECT_WARPS, _WAVE_SELECT_MAXNREG

    def __call__(
        self,
        scores: torch.Tensor,
        local_top: torch.Tensor,
        out: torch.Tensor,
        counts: torch.Tensor,
        clear: bool = False,
        keys: torch.Tensor | None = None,
    ) -> None:
        rows, top_k = local_top.shape
        assert rows <= self.max_rows and top_k < 4096
        assert keys is not None and keys.dtype == torch.int32
        assert keys.shape[0] >= rows and keys.shape[1] >= top_k
        assert keys.stride(1) == 1
        _wave_gather_kernel[(rows,)](
            scores,
            scores.stride(0),
            local_top,
            local_top.stride(0),
            keys,
            keys.stride(0),
            self.peer_xbuf[0],
            self.calls,
            self.rank,
            K=top_k,
            W=self.world,
            BINS=RADIX_BINS,
            MAXR=self.max_rows,
            num_warps=self.gather_warps,
        )
        cap = {} if self.maxnreg is None else {"maxnreg": self.maxnreg}
        _wave_exchange_kernel[(rows,)](
            keys,
            keys.stride(0),
            local_top,
            local_top.stride(0),
            out,
            out.stride(0),
            counts,
            self.kept,
            self.xbuf,
            self.peer_xbuf[0],
            self.calls,
            self.errors,
            _SPIN_LIMIT,
            self.rank,
            K=top_k,
            W=self.world,
            BINS=RADIX_BINS,
            MAXR=self.max_rows,
            CLEAR=clear,
            num_warps=self.num_warps,
            **cap,
        )


@triton.jit
def _ld_acquire(ptrs):
    """An acquire load (system scope) of each 32-bit word."""
    return tl.inline_asm_elementwise(
        "ld.acquire.sys.global.b32 $0, [$1];", "=r,l", [ptrs], dtype=tl.int32,
        is_pure=False, pack=1,
    )


@triton.jit
def _wave_flags_ready(flags, want, W: tl.constexpr, SPIN: tl.constexpr):
    ranks = tl.arange(0, W)
    if SPIN == 1:
        seen = _ld_acquire(flags + ranks)
    else:
        seen = tl.atomic_add(
            flags + ranks, tl.zeros([W], tl.int32), sem="acquire", scope="sys"
        )
    return tl.min((seen >= want).to(tl.int32), axis=0)


@triton.jit
def _wave_fma(acc, part, weights, ranks, source: tl.constexpr, FMA: tl.constexpr):
    """_dcp_exact_combine_kernel's step for one source (its weight 0: skipped)."""
    weight = tl.sum(tl.where(ranks[:, None] == source, weights, 0.0), axis=0)
    used = (weight != 0.0)[:, None]
    part = part.to(tl.float32)
    if FMA:
        return tl.where(used, tl.fma(part, weight[:, None], acc), acc)
    return tl.where(used, acc + part * weight[:, None], acc)


@triton.jit
def _wave_combine_kernel(
    peer_out,
    peer_lse,
    peer_kept,
    flags,
    epoch,
    dest,
    dest_stride,
    num_rows,
    rank,
    errors,
    spin_limit,
    H: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    EXP2: tl.constexpr,
    FMA: tl.constexpr,
    MASK: tl.constexpr,
    ROWS: tl.constexpr,
    SPIN: tl.constexpr,
):
    """_dcp_exact_combine_kernel for ROWS rows (the last one repeated past
    num_rows), each row's loads issued before its weights exist; MASK: a
    source whose kept count (peer_kept) is 0 has LSE -inf."""
    tl.static_assert(W == 4)
    first = tl.program_id(0).to(tl.int64) * ROWS
    want = tl.load(epoch).to(tl.int32)
    ready = _wave_flags_ready(flags, want, W, SPIN)
    spins = 0
    while (ready == 0) & (spins < spin_limit):
        ready = _wave_flags_ready(flags, want, W, SPIN)
        spins += 1
    if ready == 0:
        tl.atomic_add(errors, 1)
    ranks = tl.arange(0, W)
    heads = rank * H + tl.arange(0, H)
    dims = tl.arange(0, D)
    local = tl.arange(0, H)
    lse_ptrs = tl.load(peer_lse + ranks).to(tl.pointer_type(tl.float32))
    out0 = tl.load(peer_out + 0).to(tl.pointer_type(tl.bfloat16))
    out1 = tl.load(peer_out + 1).to(tl.pointer_type(tl.bfloat16))
    out2 = tl.load(peer_out + 2).to(tl.pointer_type(tl.bfloat16))
    out3 = tl.load(peer_out + 3).to(tl.pointer_type(tl.bfloat16))
    for i in tl.static_range(ROWS):
        row = tl.minimum(first + i, num_rows - 1)
        offs = row * (W * H * D) + heads[:, None] * D + dims[None, :]
        value = tl.load(lse_ptrs[:, None] + row * (W * H) + heads[None, :])
        part0 = tl.load(out0 + offs)
        part1 = tl.load(out1 + offs)
        part2 = tl.load(out2 + offs)
        part3 = tl.load(out3 + offs)
        if MASK:
            kept_ptrs = tl.load(peer_kept + ranks).to(tl.pointer_type(tl.int32))
            kept = tl.load(kept_ptrs + row)
            value = tl.where(kept[:, None] == 0, float("-inf"), value)
        value = tl.where(
            (value != value) | (value == float("inf")), float("-inf"), value
        )
        top = tl.max(value, axis=0)
        top = tl.where(top == float("-inf"), 0.0, top)
        scaled = _ex2(value - top[None, :], EXP2)
        total = tl.zeros([H], tl.float32)
        for source in tl.static_range(W):
            total += tl.sum(tl.where(ranks[:, None] == source, scaled, 0.0), axis=0)
        inverse = tl.where(
            total > 0.0, tl.math.div_rn(tl.full([H], 1.0, tl.float32), total), 0.0
        )
        weights = scaled * inverse[None, :]
        acc = tl.zeros([H, D], tl.float32)
        acc = _wave_fma(acc, part0, weights, ranks, 0, FMA)
        acc = _wave_fma(acc, part1, weights, ranks, 1, FMA)
        acc = _wave_fma(acc, part2, weights, ranks, 2, FMA)
        acc = _wave_fma(acc, part3, weights, ranks, 3, FMA)
        tl.store(
            dest + row * dest_stride + local[:, None] * D + dims[None, :],
            acc.to(dest.dtype.element_ty),
        )


class WaveCombine:
    """ExactPullCombine with every load of a row issued at once and the LSE
    mask taken from `select`'s kept counts (section comment). DCP4 only."""

    def __init__(
        self,
        group,
        device,
        max_num_tokens,
        heads_per_rank,
        head_dim,
        select: WaveSelect | None = None,
    ):
        from .dcp import _PullCombine

        if group.world_size != 4:
            raise NotImplementedError("WaveCombine needs 4 DCP ranks")
        self.pull = _PullCombine(
            group, device, max_num_tokens, heads_per_rank, head_dim
        )
        self.max_num_tokens = max_num_tokens
        self.out, self.lse = self.pull.out, self.pull.lse
        self.select = select
        self.num_warps, self.rows_per_program = _WAVE_COMBINE_WARPS, _WAVE_COMBINE_ROWS
        self.spin = _WAVE_SPIN

    def buffers(self, num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pull.buffers(num_tokens)

    def folds_mask(self, num_tokens: int) -> bool:
        """A `num_tokens`-row call's kept counts are `select`'s (its rows went
        through WaveSelect), so the LSEs need no mask."""
        return self.select is not None and 0 < num_tokens <= self.select.max_rows

    def __call__(
        self,
        partial: torch.Tensor,
        lse: torch.Tensor,
        dest: torch.Tensor | None = None,
        fold: bool | None = None,
    ) -> torch.Tensor:
        from .dcp import _dcp_signal_kernel

        pull = self.pull
        num_tokens = partial.shape[0]
        assert partial.data_ptr() == pull.out.data_ptr()
        assert lse.data_ptr() == pull.lse.data_ptr()
        if dest is None:
            dest = partial.new_empty(num_tokens, pull.heads * pull.head_dim)
        assert dest.shape[0] == num_tokens and dest.stride(-1) == 1
        assert dest[0].numel() == pull.heads * pull.head_dim
        if fold is None:
            fold = self.folds_mask(num_tokens)
        assert not fold or self.select is not None
        rows = self.rows_per_program
        _dcp_signal_kernel[(1,)](
            pull.epoch, pull.peer_flags[0], pull.rank, W=pull.world, num_warps=1
        )
        _wave_combine_kernel[(triton.cdiv(num_tokens, rows),)](
            pull.peer_out[0],
            pull.peer_lse[0],
            self.select.peer_kept[0] if fold else pull.peer_lse[0],
            pull.flags,
            pull.epoch,
            dest,
            dest.stride(0),
            num_tokens,
            pull.rank,
            pull.errors,
            _SPIN_LIMIT,
            H=pull.heads,
            D=pull.head_dim,
            W=pull.world,
            EXP2=_EXP2,
            FMA=_FMA,
            MASK=fold,
            ROWS=rows,
            SPIN=self.spin,
            num_warps=self.num_warps,
        )
        return dest
