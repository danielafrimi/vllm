# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""fast top-p: a faster, bit-identical top-p (no top-k) path for large batches.

The monolithic ``_topk_topp_kernel`` runs one program per row with
``num_programs = min(num_sm, batch)``. It needs about 231 registers per thread, so
one 8-warp CTA fits per SM and every vocab sweep and pivot-search pass runs
latency-bound. At 640 rows on 152 SMs, every SM processes 4-5 rows back to back.

This module splits the same computation into seven launches:

  1. ``_tpf_row_kernel`` (B): zeroth pass: tile-0 mean/std -> max_sample,
     outlier pivot
  2. ``_tpf_tile_stats_kernel`` (B, T): first pass, one program per vocab tile:
     max, finite min, sum(exp(x - max_sample)) partials
  3. ``_tpf_outlier_kernel`` (B, T): second pass, one program per vocab tile:
     softmax probs, outlier mask, outlier-mass partial and count; outliers are
     compacted within the tile into a staging row
  4. ``_tpf_search_kernel`` (B): per row: in-place compaction of the staging row
     into the original's outlier buffer layout, then the original p-pivot
     search over it
  5. ``_tpf_rare_kernel`` (B): only rows whose outlier mass is <= p: the
     original full-vocab search
  6. ``_tpf_mask_kernel`` (B, T): sixth pass, one program per vocab tile (plain
     mask), or the tile's boundary-duplicate count (rows with ties)
  7. ``_tpf_dup_mask_kernel`` (B, T): sixth pass with boundary-duplicate
     handling: "keep the first num_keep duplicates in index order", using the
     duplicate counts of the preceding tiles

Bit-identity with the monolithic kernel holds by construction:
  * every floating-point tile reduction is the original expression on the same
    tile shape (BLOCK_SIZE / BLOCK_SIZE_TRUNC, same num_warps, same load layout,
    which fixes the reduction order), so each tile partial has the same bits;
  * cross-tile accumulations (sum_exp, outlier mass, max/min, counts, pivot-search
    sums and min/count merges) are replayed sequentially in tile order with the
    original scalar expressions;
  * the compacted outlier buffer has the same contents at the same positions;
  * the pivot search, final pivot and per-element mask rule are the original code.
    The boundary-duplicate budget the original carries across tiles is rebuilt from
    per-tile duplicate counts (integers, so exact).

The two optional search shortcuts are also exact. ``SKIP_TILES`` skips buffer
tiles whose maximum is <= the pivot: their sum partial is +0.0 and their min/count
merge is a no-op. ``LAZY_CNT`` computes a tile's tie count only when the merge reads it.

Rows with an active top-k, batches handled by the split pipeline (<= 64 rows),
non-CUDA platforms and vocab sizes that are not multiples of 16 keep the
original path (with a multiple of 16 every row stride gets Triton's 16-byte
divisibility, so the tile kernels load with the monolithic kernel's vector width).
"""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

# rare-row rounds: the rare rows' pivot search in rounds over all vocab
# tiles in parallel (_tpf_rare_tiles_kernel / _tpf_rare_step_kernel), same bits.
RARE_MULTI = True
# BF16-input top-p: the sampler hands the BF16 logits to this path and gets
# the masked FP32 logits back in a new buffer, instead of copying them to FP32
# first (same values: BF16 -> FP32 is exact; see apply_top_p_fast's `out`).
BF16_IN = True


ENABLED = True


def supported(logits: torch.Tensor) -> bool:
    """Whether ``logits`` may take this path (see the module docstring)."""
    return (
        ENABLED
        and logits.is_cuda
        and current_platform.is_cuda()
        and logits.shape[-1] % 16 == 0
    )


@triton.jit
def _tpf_row_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    P,
    NORMAL_CDF_TO_SIGMA_TABLE,
    ROWSTAT,
    SRC,
    SRC_STRIDE_0,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    COPY: tl.constexpr = False,
    COPY_CHUNK: tl.constexpr = 2048,
):
    row = tl.program_id(0)
    p = tl.load(P + row)
    if p < 1.0:
        LOGITS_ROW = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0
        # Zeroth pass: Compute avg and std from a sample block
        offs = tl.arange(0, BLOCK_SIZE)
        mask_n = offs < VOCAB_SIZE
        if COPY:
            # BF16-input top-p: tile 0 of the FP32 copy, then reloaded as FP32 so
            # the reductions see the FP32 load layout. The copy runs in chunks of
            # its own shape: tensors it shared with the reload (offs, mask_n)
            # would take the BF16 load's layout and change the summation order.
            SRC_ROW = SRC + row.to(tl.int64) * SRC_STRIDE_0
            for c in tl.static_range(0, BLOCK_SIZE, COPY_CHUNK):
                offs_c = c + tl.arange(0, COPY_CHUNK)
                mask_c = offs_c < VOCAB_SIZE
                src = tl.load(SRC_ROW + offs_c, mask=mask_c, other=0.0)
                tl.store(LOGITS_ROW + offs_c, src.to(tl.float32), mask=mask_c)
            tl.debug_barrier()
        logits_blk0 = tl.load(LOGITS_ROW + offs, mask=mask_n, other=-float("inf")).to(
            tl.float32
        )
        finite_mask = (logits_blk0 > -float("inf")) & mask_n
        num_finite = tl.sum(finite_mask)
        finite_logits = tl.where(finite_mask, logits_blk0, 0.0)
        avg_logit = tl.where(num_finite > 0, tl.sum(finite_logits) / num_finite, 0.0)
        sq_avg_logit = tl.where(
            num_finite > 0,
            tl.sum(finite_logits * finite_logits) / num_finite,
            0.0,
        )
        std_logit = tl.sqrt(tl.maximum(sq_avg_logit - avg_logit * avg_logit, 0.0))
        max_sample = avg_logit + std_logit * 10.0

        idx = tl.cast(p * 200, tl.int32)
        idx = tl.maximum(0, tl.minimum(idx, 199))
        sigma = tl.load(NORMAL_CDF_TO_SIGMA_TABLE + idx)
        sigma = sigma + tl.abs(sigma) * -0.25
        outlier_pivot = avg_logit + std_logit * sigma

        tl.store(ROWSTAT + row * 2 + 0, max_sample)
        tl.store(ROWSTAT + row * 2 + 1, outlier_pivot)


@triton.jit
def _tpf_tile_stats_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    P,
    ROWSTAT,
    TSTAT,
    SRC,
    SRC_STRIDE_0,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    COPY: tl.constexpr = False,
    COPY_CHUNK: tl.constexpr = 2048,
):
    NUM_TILES: tl.constexpr = (VOCAB_SIZE + BLOCK_SIZE - 1) // BLOCK_SIZE
    row = tl.program_id(0)
    i = tl.program_id(1)
    p = tl.load(P + row)
    if COPY:
        # BF16-input top-p: tile i of the FP32 copy, every row (rows with p >= 1
        # are not masked but are returned), in chunks of their own shape (see
        # _tpf_row_kernel); reloaded as FP32 below.
        SRC_ROW = SRC + row.to(tl.int64) * SRC_STRIDE_0
        DST_ROW = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0
        for c in tl.static_range(0, BLOCK_SIZE, COPY_CHUNK):
            offs_c = i * BLOCK_SIZE + c + tl.arange(0, COPY_CHUNK)
            mask_c = offs_c < VOCAB_SIZE
            src = tl.load(SRC_ROW + offs_c, mask=mask_c, other=0.0)
            tl.store(DST_ROW + offs_c, src.to(tl.float32), mask=mask_c)
        tl.debug_barrier()
    if p < 1.0:
        max_sample = tl.load(ROWSTAT + row * 2 + 0)
        LOGITS_ROW = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0
        # First pass (one tile): max, finite min and sum_exp partials
        offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask_n = offs_n < VOCAB_SIZE
        logits_blk = tl.load(LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")).to(
            tl.float32
        )
        tile_max = tl.max(logits_blk)
        finite_blk = tl.where(logits_blk > -float("inf"), logits_blk, float("inf"))
        tile_min = tl.min(finite_blk)
        probs_blk = tl.exp(logits_blk - max_sample)
        probs_blk = tl.where(mask_n, probs_blk, 0.0)
        tile_sum = tl.sum(probs_blk)
        base = (row * NUM_TILES + i) * 3
        tl.store(TSTAT + base + 0, tile_sum)
        tl.store(TSTAT + base + 1, tile_max)
        tl.store(TSTAT + base + 2, tile_min)


@triton.jit
def _tpf_replay_first_pass(TSTAT, row, NUM_TILES: tl.constexpr):
    """Sequential (tile-order) replay of the first-pass accumulators."""
    TS = TSTAT + row * (NUM_TILES * 3)
    max_logit = -float("inf")
    min_logit = float("inf")
    sum_exp_logits = 0.0
    for j in tl.static_range(NUM_TILES):
        max_logit = tl.maximum(max_logit, tl.load(TS + j * 3 + 1))
        min_logit = tl.minimum(min_logit, tl.load(TS + j * 3 + 2))
        sum_exp_logits += tl.load(TS + j * 3 + 0)
    # If no finite logits exist (all -inf), clamp min to
    # max so the search converges to -inf (no masking).
    min_logit = tl.minimum(min_logit, max_logit)
    return max_logit, min_logit, sum_exp_logits


@triton.jit
def _tpf_outlier_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    P,
    ROWSTAT,
    TSTAT,
    OSUM,
    OCNT,
    STAGING,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    NUM_TILES: tl.constexpr = (VOCAB_SIZE + BLOCK_SIZE - 1) // BLOCK_SIZE
    row = tl.program_id(0)
    i = tl.program_id(1)
    p = tl.load(P + row)
    if p < 1.0:
        max_sample = tl.load(ROWSTAT + row * 2 + 0)
        outlier_pivot = tl.load(ROWSTAT + row * 2 + 1)
        TS = TSTAT + row * (NUM_TILES * 3)
        sum_exp_logits = 0.0
        for j in tl.static_range(NUM_TILES):
            sum_exp_logits += tl.load(TS + j * 3 + 0)
        outlier_prob = tl.exp(outlier_pivot - max_sample) / sum_exp_logits

        LOGITS_ROW = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0
        # Second pass (one tile): Calculate softmax and gather outliers
        offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask_n = offs_n < VOCAB_SIZE
        probs_blk = tl.load(LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")).to(
            tl.float32
        )
        probs_blk = tl.exp(probs_blk - max_sample)
        probs_blk = probs_blk / sum_exp_logits

        outlier_mask = (probs_blk > outlier_prob) & mask_n
        tile_osum = tl.sum(outlier_mask * probs_blk)
        tile_cnt = tl.sum(outlier_mask)
        tl.store(OSUM + row * NUM_TILES + i, tile_osum)
        tl.store(OCNT + row * NUM_TILES + i, tile_cnt)

        # Compact the tile's outliers (in index order) to the start of its
        # staging slot; _tpf_search_kernel moves each tile's run to its global
        # position (prefix of the counts), where the original's running
        # num_outliers offset puts it. The compaction runs in CHUNK-sized
        # pieces that recompute the probabilities from the L1-resident tile:
        # elementwise, so bit-identical, and it avoids a full-tile scan and
        # scatter that need ~160 registers (1 CTA/SM).
        STAGING_TILE = STAGING + row.to(tl.int64) * VOCAB_SIZE + i * BLOCK_SIZE
        coffs = tl.arange(0, CHUNK)
        base = 0
        for c in range(0, BLOCK_SIZE, CHUNK):
            offs_c = i * BLOCK_SIZE + c + coffs
            mask_c = offs_c < VOCAB_SIZE
            probs_c = tl.load(LOGITS_ROW + offs_c, mask=mask_c, other=-float("inf")).to(
                tl.float32
            )
            probs_c = tl.exp(probs_c - max_sample)
            probs_c = probs_c / sum_exp_logits
            outlier_c = (probs_c > outlier_prob) & mask_c
            pos_c = tl.cumsum(outlier_c.to(tl.int32)) - 1 + base
            tl.store(STAGING_TILE + pos_c, probs_c, mask=outlier_c)
            base += tl.sum(outlier_c.to(tl.int32))


@triton.jit
def _tpf_merge_min_larger(
    data, above_mask, min_larger, num_min_larger, sentinel, LAZY_CNT: tl.constexpr
):
    """_update_min_larger_stats, optionally skipping the tie count when unused."""
    tile_min = tl.min(tl.where(above_mask, data, sentinel))
    is_new = tile_min < min_larger
    is_same = tl.abs(tile_min - min_larger) < 1e-9
    if LAZY_CNT:
        # When neither is_new nor is_same holds, the original adds
        # tile_cnt * False == 0, so the count is not needed.
        if is_new | is_same:
            tile_eq = above_mask & (tl.abs(data - tile_min) < 1e-9)
            tile_cnt = tl.sum(tile_eq)
            num_min_larger = tl.where(
                is_new, tile_cnt, num_min_larger + tile_cnt * is_same
            )
    else:
        tile_eq = above_mask & (tl.abs(data - tile_min) < 1e-9)
        tile_cnt = tl.sum(tile_eq)
        num_min_larger = tl.where(is_new, tile_cnt, num_min_larger + tile_cnt * is_same)
    min_larger = tl.minimum(min_larger, tile_min)
    return min_larger, num_min_larger


@triton.jit
def _tpf_search_kernel(
    P,
    ROWSTAT,
    TSTAT,
    OSUM,
    OCNT,
    STAGING,
    TMAX,
    STATE_F,
    STATE_I,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE_TRUNC: tl.constexpr,
    MOVE_BLOCK: tl.constexpr,
    SKIP_TILES: tl.constexpr,
    LAZY_CNT: tl.constexpr,
    PREFETCH: tl.constexpr,
):
    NUM_TILES: tl.constexpr = (VOCAB_SIZE + BLOCK_SIZE - 1) // BLOCK_SIZE
    MAX_TRUNC_TILES: tl.constexpr = (
        VOCAB_SIZE + BLOCK_SIZE_TRUNC - 1
    ) // BLOCK_SIZE_TRUNC
    row = tl.program_id(0)
    p = tl.load(P + row)
    # mode: 0 = leave the row unmasked, 1 = plain mask (_tpf_mask_kernel),
    # 2 = full-vocab search needed (_tpf_rare_kernel), 3 = mask with
    # boundary-duplicate handling (_tpf_rare_kernel).
    mode = 0
    final_pivot = -float("inf")
    duplicate_logit = float("inf")
    num_duplicate_logit = tl.zeros((), dtype=tl.uint32)
    num_keep = tl.zeros((), dtype=tl.uint32)
    if p < 1.0:
        max_sample = tl.load(ROWSTAT + row * 2 + 0)
        outlier_pivot = tl.load(ROWSTAT + row * 2 + 1)
        max_logit, min_logit, sum_exp_logits = _tpf_replay_first_pass(
            TSTAT, row, NUM_TILES
        )
        outlier_prob = tl.exp(outlier_pivot - max_sample) / sum_exp_logits
        sum_outlier_probs = 0.0
        num_outliers = tl.zeros((), dtype=tl.uint32)
        for j in tl.static_range(NUM_TILES):
            sum_outlier_probs += tl.load(OSUM + row * NUM_TILES + j)
            num_outliers += tl.load(OCNT + row * NUM_TILES + j)

        max_range = tl.exp(max_logit - max_sample) / sum_exp_logits
        min_range = tl.exp(min_logit - max_sample) / sum_exp_logits

        p_pivot = 1.0
        num_iters = 0
        min_larger_prob = 1.0
        num_min_larger = tl.zeros((), dtype=tl.uint32)
        p_pivots_sum = 0.0

        if sum_outlier_probs > p:
            BUFFER_ROW = STAGING + row.to(tl.int64) * VOCAB_SIZE
            # Compact the per-tile outlier runs in place (tile 0 is already in
            # place; every run moves down, so a forward copy never overwrites
            # data that a later run still has to read; the barrier orders each
            # run's loads before its possibly overlapping stores).
            moffs = tl.arange(0, MOVE_BLOCK)
            dst = tl.load(OCNT + row * NUM_TILES + 0)
            for t in range(1, NUM_TILES):
                cnt = tl.load(OCNT + row * NUM_TILES + t)
                src = t * BLOCK_SIZE
                if dst != src:
                    for c in range(0, cnt, MOVE_BLOCK):
                        mmask = (c + moffs) < cnt
                        vals = tl.load(BUFFER_ROW + src + c + moffs, mask=mmask)
                        tl.debug_barrier()
                        tl.store(BUFFER_ROW + dst + c + moffs, vals, mask=mmask)
                dst += cnt
            tl.debug_barrier()

            min_range = outlier_prob
            search_range = tl.cast(num_outliers, tl.int32)
            search_iters = tl.cast(
                (num_outliers + BLOCK_SIZE_TRUNC - 1) // BLOCK_SIZE_TRUNC,
                tl.int32,
            )
            TMAX_ROW = TMAX + row * MAX_TRUNC_TILES

            found_pivot = 0
            while found_pivot == 0:
                p_pivot_0 = (max_range - min_range) * 0.5 + min_range
                p_pivots_sum_0 = 0.0
                min_larger_0 = 1.0
                num_min_larger_0 = tl.zeros((), dtype=tl.uint32)

                if PREFETCH:
                    offs_pf = tl.arange(0, BLOCK_SIZE_TRUNC)
                    probs_nxt = tl.load(
                        BUFFER_ROW + offs_pf, mask=offs_pf < search_range, other=0.0
                    )
                for i in range(0, search_iters):
                    if PREFETCH:
                        # Issue the next tile's load before reducing this one
                        # (same elements, same layout; only the timing moves).
                        probs_cur = probs_nxt
                        offs_pf = (i + 1) * BLOCK_SIZE_TRUNC + tl.arange(
                            0, BLOCK_SIZE_TRUNC
                        )
                        probs_nxt = tl.load(
                            BUFFER_ROW + offs_pf,
                            mask=offs_pf < search_range,
                            other=0.0,
                        )
                    visit = True
                    if SKIP_TILES:  # noqa: SIM102 (Triton kernel, as in the original)
                        # A tile with no element above the pivot adds +0.0 and
                        # is a no-op for the min/count merge (sentinel 1.0).
                        if num_iters > 0:
                            visit = tl.load(TMAX_ROW + i) > p_pivot_0
                    if visit:
                        if PREFETCH:
                            probs_blk = probs_cur
                        else:
                            offs_n = i * BLOCK_SIZE_TRUNC + tl.arange(
                                0, BLOCK_SIZE_TRUNC
                            )
                            mask_n_2 = offs_n < search_range
                            probs_blk = tl.load(
                                BUFFER_ROW + offs_n, mask=mask_n_2, other=0.0
                            )
                        if SKIP_TILES:  # noqa: SIM102 (Triton kernel, as in the original)
                            if num_iters == 0:
                                tl.store(TMAX_ROW + i, tl.max(probs_blk))

                        above_0 = probs_blk > p_pivot_0
                        p_pivots_sum_0 += tl.sum(probs_blk * above_0)

                        min_larger_0, num_min_larger_0 = _tpf_merge_min_larger(
                            probs_blk,
                            above_0,
                            min_larger_0,
                            num_min_larger_0,
                            1.0,
                            LAZY_CNT,
                        )

                # Check if the pivot satisfies termination condition
                if p_pivots_sum_0 >= p and (
                    p_pivots_sum_0 - (min_larger_0 * num_min_larger_0) < p
                ):
                    p_pivot = p_pivot_0
                    min_larger_prob = min_larger_0
                    num_min_larger = num_min_larger_0
                    p_pivots_sum = p_pivots_sum_0
                    found_pivot = 1

                # Update range
                if p_pivots_sum_0 > p:
                    min_range = p_pivot_0
                elif p_pivots_sum_0 < p:
                    max_range = p_pivot_0

                num_iters += 1
                if (max_range - min_range) < 1e-9 or num_iters >= 18:
                    p_pivot = (max_range + min_range) / 2.0
                    min_larger_prob = min_larger_0
                    num_min_larger = num_min_larger_0
                    p_pivots_sum = p_pivots_sum_0
                    found_pivot = 1

            duplicate_logit = tl.log(min_larger_prob * sum_exp_logits) + max_sample
            num_duplicate_logit = num_min_larger
            num_keep = num_duplicate_logit - tl.cast(
                (p_pivots_sum - p) / min_larger_prob, tl.uint32
            )

            # Top-p only path
            final_pivot = tl.log(p_pivot * sum_exp_logits) + max_sample

            # Sixth-pass guard: if the pivot >= max logit (or is NaN), no
            # token would survive the strict `>`; skip masking.
            if not (final_pivot < max_logit):
                mode = 0
            elif final_pivot != -float("inf"):
                if num_keep < num_duplicate_logit:  # noqa: SIM108 (Triton kernel, as in the original)
                    mode = 3
                else:
                    mode = 1
        else:
            mode = 2

    tl.store(STATE_F + row * 2 + 0, final_pivot)
    tl.store(STATE_F + row * 2 + 1, duplicate_logit)
    tl.store(STATE_I + row * 4 + 0, mode)
    tl.store(STATE_I + row * 4 + 1, num_keep.to(tl.int32, bitcast=True))
    tl.store(STATE_I + row * 4 + 2, num_duplicate_logit.to(tl.int32, bitcast=True))


@triton.jit
def _tpf_rare_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    P,
    ROWSTAT,
    TSTAT,
    STAGING,
    STATE_F,
    STATE_I,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Rows whose outlier mass is <= p (mode 2): the original full-vocab search."""
    NUM_TILES: tl.constexpr = (VOCAB_SIZE + BLOCK_SIZE - 1) // BLOCK_SIZE
    row = tl.program_id(0)
    mode = tl.load(STATE_I + row * 4 + 0)
    if mode == 2:
        LOGITS_ROW = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0
        p = tl.load(P + row)
        max_sample = tl.load(ROWSTAT + row * 2 + 0)
        max_logit, min_logit, sum_exp_logits = _tpf_replay_first_pass(
            TSTAT, row, NUM_TILES
        )
        max_range = tl.exp(max_logit - max_sample) / sum_exp_logits
        min_range = tl.exp(min_logit - max_sample) / sum_exp_logits

        p_pivot = 1.0
        num_iters = 0
        min_larger_prob = 1.0
        num_min_larger = tl.zeros((), dtype=tl.uint32)
        p_pivots_sum = 0.0

        BUFFER_ROW = STAGING + row.to(tl.int64) * VOCAB_SIZE
        # Re-populate the buffer with full softmax probabilities
        for i in range(0, NUM_TILES):
            offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask_n = offs_n < VOCAB_SIZE

            probs_blk = tl.load(
                LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")
            ).to(tl.float32)
            probs_blk = tl.exp(probs_blk - max_sample)
            probs_blk = probs_blk / sum_exp_logits
            tl.store(BUFFER_ROW + offs_n, probs_blk, mask=mask_n)
        tl.debug_barrier()

        found_pivot = 0
        while found_pivot == 0:
            p_pivot_0 = (max_range - min_range) * 0.5 + min_range
            p_pivots_sum_0 = 0.0
            min_larger_0 = 1.0
            num_min_larger_0 = tl.zeros((), dtype=tl.uint32)

            for i in range(0, NUM_TILES):
                offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                mask_n = offs_n < VOCAB_SIZE
                probs_blk = tl.load(BUFFER_ROW + offs_n, mask=mask_n, other=0.0)

                above_0 = probs_blk > p_pivot_0
                p_pivots_sum_0 += tl.sum(probs_blk * above_0)

                min_larger_0, num_min_larger_0 = _tpf_merge_min_larger(
                    probs_blk,
                    above_0,
                    min_larger_0,
                    num_min_larger_0,
                    1.0,
                    False,
                )

            # Check if the pivot satisfies termination condition
            if p_pivots_sum_0 >= p and (
                p_pivots_sum_0 - (min_larger_0 * num_min_larger_0) < p
            ):
                p_pivot = p_pivot_0
                min_larger_prob = min_larger_0
                num_min_larger = num_min_larger_0
                p_pivots_sum = p_pivots_sum_0
                found_pivot = 1

            # Update range
            if p_pivots_sum_0 > p:
                min_range = p_pivot_0
            elif p_pivots_sum_0 < p:
                max_range = p_pivot_0

            num_iters += 1
            if (max_range - min_range) < 1e-9 or num_iters >= 18:
                p_pivot = (max_range + min_range) / 2.0
                min_larger_prob = min_larger_0
                num_min_larger = num_min_larger_0
                p_pivots_sum = p_pivots_sum_0
                found_pivot = 1

        duplicate_logit = tl.log(min_larger_prob * sum_exp_logits) + max_sample
        num_duplicate_logit = num_min_larger
        num_keep = num_duplicate_logit - tl.cast(
            (p_pivots_sum - p) / min_larger_prob, tl.uint32
        )

        # Top-p only path
        final_pivot = tl.log(p_pivot * sum_exp_logits) + max_sample

        if not (final_pivot < max_logit):
            mode = 0
        elif final_pivot != -float("inf"):
            if num_keep < num_duplicate_logit:  # noqa: SIM108 (Triton kernel, as in the original)
                mode = 3
            else:
                mode = 1
        else:
            mode = 0

        tl.store(STATE_F + row * 2 + 0, final_pivot)
        tl.store(STATE_F + row * 2 + 1, duplicate_logit)
        tl.store(STATE_I + row * 4 + 0, mode)
        tl.store(STATE_I + row * 4 + 1, num_keep.to(tl.int32, bitcast=True))
        tl.store(STATE_I + row * 4 + 2, num_duplicate_logit.to(tl.int32, bitcast=True))


# rare-row rounds: the rare rows' pivot bisection (above) in rounds of K
# levels. Each round evaluates the 2**K - 1 pivots the next K bisection steps
# can visit (a binary tree from the current range, same fp32 expressions) on
# every vocab tile in parallel -- per tile the original tile sum, tile min and
# tie count, same tile shape / warps / load layout, so the same bits -- and a
# per-row step replays the K levels exactly as the original loop runs them:
# tile partials accumulated / merged in tile order, the same termination and
# range updates, the same 18-iteration cap (K * rounds = 18).
_RARE_K = 3
_RARE_NC = 7
_RARE_ROUNDS = 6
# per-row floats: sum_exp, max_range, min_range, p_pivot, min_larger_prob,
# p_pivots_sum, max_logit
_RF = 8
_RI = 4  # per-row ints: num_iters, found, num_min_larger (uint32 bits)


@triton.jit
def _tpf_rare_tiles_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    ROWSTAT,
    STATE_I,
    RF,
    CAND,
    PSUM,
    PMIN,
    PCNT,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NC: tl.constexpr,
):
    NUM_TILES: tl.constexpr = (VOCAB_SIZE + BLOCK_SIZE - 1) // BLOCK_SIZE
    row = tl.program_id(0)
    tile = tl.program_id(1)
    mode = tl.load(STATE_I + row * 4 + 0)
    if mode == 2:
        LOGITS_ROW = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0
        max_sample = tl.load(ROWSTAT + row * 2 + 0)
        sum_exp_logits = tl.load(RF + row * 8 + 0)
        offs_n = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask_n = offs_n < VOCAB_SIZE
        # the original's buffer value of each element (masked lanes read 0.0)
        probs_blk = tl.load(LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")).to(
            tl.float32
        )
        probs_blk = tl.exp(probs_blk - max_sample)
        probs_blk = probs_blk / sum_exp_logits
        probs_blk = tl.where(mask_n, probs_blk, 0.0)
        base = row * NC * NUM_TILES + tile
        for c in range(NC):
            p_pivot_0 = tl.load(CAND + row * NC + c)
            above_0 = probs_blk > p_pivot_0
            tile_sum = tl.sum(probs_blk * above_0)
            tile_min = tl.min(tl.where(above_0, probs_blk, 1.0))
            tile_eq = above_0 & (tl.abs(probs_blk - tile_min) < 1e-9)
            tile_cnt = tl.sum(tile_eq)
            tl.store(PSUM + base + c * NUM_TILES, tile_sum)
            tl.store(PMIN + base + c * NUM_TILES, tile_min)
            tl.store(PCNT + base + c * NUM_TILES, tile_cnt)


@triton.jit
def _tpf_rare_step_kernel(
    P,
    ROWSTAT,
    TSTAT,
    STATE_F,
    STATE_I,
    RF,
    RI,
    CAND,
    PSUM,
    PMIN,
    PCNT,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NC: tl.constexpr,
    K: tl.constexpr,
    FIRST: tl.constexpr,
):
    NUM_TILES: tl.constexpr = (VOCAB_SIZE + BLOCK_SIZE - 1) // BLOCK_SIZE
    row = tl.program_id(0)
    mode = tl.load(STATE_I + row * 4 + 0)
    if mode == 2:
        p = tl.load(P + row)
        max_sample = tl.load(ROWSTAT + row * 2 + 0)
        if FIRST:
            max_logit, min_logit, sum_exp_logits = _tpf_replay_first_pass(
                TSTAT, row, NUM_TILES
            )
            max_range = tl.exp(max_logit - max_sample) / sum_exp_logits
            min_range = tl.exp(min_logit - max_sample) / sum_exp_logits
            p_pivot = 1.0
            num_iters = 0
            min_larger_prob = 1.0
            num_min_larger = tl.zeros((), dtype=tl.uint32)
            p_pivots_sum = 0.0
            found_pivot = 0
        else:
            sum_exp_logits = tl.load(RF + row * 8 + 0)
            max_range = tl.load(RF + row * 8 + 1)
            min_range = tl.load(RF + row * 8 + 2)
            p_pivot = tl.load(RF + row * 8 + 3)
            min_larger_prob = tl.load(RF + row * 8 + 4)
            p_pivots_sum = tl.load(RF + row * 8 + 5)
            max_logit = tl.load(RF + row * 8 + 6)
            num_iters = tl.load(RI + row * 4 + 0)
            found_pivot = tl.load(RI + row * 4 + 1)
            num_min_larger = tl.load(RI + row * 4 + 2).to(tl.uint32, bitcast=True)
            node = 0
            for _lev in tl.static_range(K):
                if found_pivot == 0:
                    p_pivot_0 = tl.load(CAND + row * NC + node)
                    p_pivots_sum_0 = 0.0
                    min_larger_0 = 1.0
                    num_min_larger_0 = tl.zeros((), dtype=tl.uint32)
                    base = (row * NC + node) * NUM_TILES
                    for i in range(0, NUM_TILES):
                        p_pivots_sum_0 += tl.load(PSUM + base + i)
                        tile_min = tl.load(PMIN + base + i)
                        tile_cnt = tl.load(PCNT + base + i)
                        is_new = tile_min < min_larger_0
                        is_same = tl.abs(tile_min - min_larger_0) < 1e-9
                        num_min_larger_0 = tl.where(
                            is_new, tile_cnt, num_min_larger_0 + tile_cnt * is_same
                        )
                        min_larger_0 = tl.minimum(min_larger_0, tile_min)
                    if p_pivots_sum_0 >= p and (
                        p_pivots_sum_0 - (min_larger_0 * num_min_larger_0) < p
                    ):
                        p_pivot = p_pivot_0
                        min_larger_prob = min_larger_0
                        num_min_larger = num_min_larger_0
                        p_pivots_sum = p_pivots_sum_0
                        found_pivot = 1
                    if p_pivots_sum_0 > p:
                        min_range = p_pivot_0
                        node = 2 * node + 2
                    elif p_pivots_sum_0 < p:
                        max_range = p_pivot_0
                        node = 2 * node + 1
                    num_iters += 1
                    if (max_range - min_range) < 1e-9 or num_iters >= 18:
                        p_pivot = (max_range + min_range) / 2.0
                        min_larger_prob = min_larger_0
                        num_min_larger = num_min_larger_0
                        p_pivots_sum = p_pivots_sum_0
                        found_pivot = 1
        if found_pivot == 0:
            # the next round's pivots: the K-level tree from the current range
            # (node 2i+1: sum < p, max_range = pivot; 2i+2: sum > p, min_range = pivot)
            lo = min_range
            hi = max_range
            c0 = (hi - lo) * 0.5 + lo
            c1 = (c0 - lo) * 0.5 + lo
            c2 = (hi - c0) * 0.5 + c0
            c3 = (c1 - lo) * 0.5 + lo
            c4 = (c0 - c1) * 0.5 + c1
            c5 = (c2 - c0) * 0.5 + c0
            c6 = (hi - c2) * 0.5 + c2
            tl.store(CAND + row * NC + 0, c0)
            tl.store(CAND + row * NC + 1, c1)
            tl.store(CAND + row * NC + 2, c2)
            tl.store(CAND + row * NC + 3, c3)
            tl.store(CAND + row * NC + 4, c4)
            tl.store(CAND + row * NC + 5, c5)
            tl.store(CAND + row * NC + 6, c6)
            tl.store(RF + row * 8 + 0, sum_exp_logits)
            tl.store(RF + row * 8 + 1, max_range)
            tl.store(RF + row * 8 + 2, min_range)
            tl.store(RF + row * 8 + 3, p_pivot)
            tl.store(RF + row * 8 + 4, min_larger_prob)
            tl.store(RF + row * 8 + 5, p_pivots_sum)
            tl.store(RF + row * 8 + 6, max_logit)
            tl.store(RI + row * 4 + 0, num_iters)
            tl.store(RI + row * 4 + 1, found_pivot)
            tl.store(RI + row * 4 + 2, num_min_larger.to(tl.int32, bitcast=True))
        else:
            # the original's tail (mode leaves 2: later rounds skip the row)
            duplicate_logit = tl.log(min_larger_prob * sum_exp_logits) + max_sample
            num_duplicate_logit = num_min_larger
            num_keep = num_duplicate_logit - tl.cast(
                (p_pivots_sum - p) / min_larger_prob, tl.uint32
            )
            final_pivot = tl.log(p_pivot * sum_exp_logits) + max_sample
            if not (final_pivot < max_logit):
                mode = 0
            elif final_pivot != -float("inf"):
                if num_keep < num_duplicate_logit:  # noqa: SIM108 (Triton kernel, as in the original)
                    mode = 3
                else:
                    mode = 1
            else:
                mode = 0
            tl.store(STATE_F + row * 2 + 0, final_pivot)
            tl.store(STATE_F + row * 2 + 1, duplicate_logit)
            tl.store(STATE_I + row * 4 + 0, mode)
            tl.store(STATE_I + row * 4 + 1, num_keep.to(tl.int32, bitcast=True))
            tl.store(
                STATE_I + row * 4 + 2, num_duplicate_logit.to(tl.int32, bitcast=True)
            )


@triton.jit
def _tpf_mask_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    STATE_F,
    STATE_I,
    DCNT,
    OUT,
    OUT_STRIDE_0,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MASK_VALUE: tl.constexpr,
    COPY_REST: tl.constexpr = False,
):
    """Sixth pass, one program per tile. Mode 1: plain mask. Mode 3: count the
    tile's boundary-duplicate matches (for _tpf_dup_mask_kernel)."""
    NUM_TILES: tl.constexpr = (VOCAB_SIZE + BLOCK_SIZE - 1) // BLOCK_SIZE
    row = tl.program_id(0)
    i = tl.program_id(1)
    mode = tl.load(STATE_I + row * 4 + 0)
    if (mode == 1) | (mode == 3) | COPY_REST:
        LOGITS_ROW = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0
        OUT_ROW = OUT + row.to(tl.int64) * OUT_STRIDE_0
        offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask_n = offs_n < VOCAB_SIZE
        logits_blk = tl.load(LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")).to(
            tl.float32
        )
        if mode == 1:
            final_pivot = tl.load(STATE_F + row * 2 + 0)
            keep_mask = (logits_blk > final_pivot) & mask_n
            logits_blk = tl.where(keep_mask, logits_blk, MASK_VALUE)
            tl.store(OUT_ROW + offs_n, logits_blk, mask=mask_n)
        elif mode == 3:
            duplicate_logit = tl.load(STATE_F + row * 2 + 1)
            duplicate_mask = (tl.abs(logits_blk - duplicate_logit) < 1e-9) & mask_n
            tl.store(DCNT + row * NUM_TILES + i, tl.sum(duplicate_mask))
        else:
            # out of place (BF16-input top-p): unmasked rows are copied
            tl.store(OUT_ROW + offs_n, logits_blk, mask=mask_n)


@triton.jit
def _tpf_dup_mask_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    STATE_F,
    STATE_I,
    DCNT,
    OUT,
    OUT_STRIDE_0,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MASK_VALUE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Sixth pass with boundary-duplicate handling (mode 3), one program per tile.

    The original keeps the first `num_keep` duplicates in index order, carrying
    num_kept across tiles; before tile i that count is min(num_keep, matches in
    tiles < i), from the per-tile match counts. Within the tile the same running
    rule applies chunk by chunk (integer counts: exact).
    """
    NUM_TILES: tl.constexpr = (VOCAB_SIZE + BLOCK_SIZE - 1) // BLOCK_SIZE
    TILES_POW2: tl.constexpr = triton.next_power_of_2(NUM_TILES)
    row = tl.program_id(0)
    i = tl.program_id(1)
    mode = tl.load(STATE_I + row * 4 + 0)
    if mode == 3:
        final_pivot = tl.load(STATE_F + row * 2 + 0)
        duplicate_logit = tl.load(STATE_F + row * 2 + 1)
        num_keep = tl.load(STATE_I + row * 4 + 1).to(tl.uint32, bitcast=True)
        tidx = tl.arange(0, TILES_POW2)
        before = tl.load(DCNT + row * NUM_TILES + tidx, mask=tidx < i, other=0)
        num_kept = tl.minimum(num_keep, tl.sum(before).to(tl.uint32))
        LOGITS_ROW = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0
        OUT_ROW = OUT + row.to(tl.int64) * OUT_STRIDE_0
        coffs = tl.arange(0, CHUNK)
        for c in range(0, BLOCK_SIZE, CHUNK):
            offs_n = i * BLOCK_SIZE + c + coffs
            mask_n = offs_n < VOCAB_SIZE
            logits_blk = tl.load(
                LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")
            ).to(tl.float32)
            keep_mask = (logits_blk > final_pivot) & mask_n
            duplicate_mask = (tl.abs(logits_blk - duplicate_logit) < 1e-9) & mask_n
            duplicate_count = tl.cumsum(duplicate_mask) + num_kept
            duplicate_keep_mask = (duplicate_count <= num_keep) & duplicate_mask
            duplicate_remove_mask = duplicate_mask & ~duplicate_keep_mask
            num_kept += tl.sum(duplicate_keep_mask)
            keep_mask = keep_mask & (~duplicate_remove_mask)
            logits_blk = tl.where(keep_mask, logits_blk, MASK_VALUE)
            tl.store(OUT_ROW + offs_n, logits_blk, mask=mask_n)


_WORKSPACE: dict[tuple, dict[str, torch.Tensor]] = {}


def _workspace(
    device: torch.device, batch: int, vocab: int, num_tiles: int, num_trunc: int
) -> dict[str, torch.Tensor]:
    key = (device, vocab, num_tiles, num_trunc)
    ws = _WORKSPACE.get(key)
    if ws is None or ws["staging"].shape[0] < batch:
        f32 = dict(dtype=torch.float32, device=device)
        i32 = dict(dtype=torch.int32, device=device)
        ws = {
            "staging": torch.empty((batch, vocab), **f32),
            "rowstat": torch.empty((batch, 2), **f32),
            "tstat": torch.empty((batch, num_tiles, 3), **f32),
            "osum": torch.empty((batch, num_tiles), **f32),
            "ocnt": torch.empty((batch, num_tiles), **i32),
            "tmax": torch.empty((batch, num_trunc), **f32),
            "state_f": torch.empty((batch, 2), **f32),
            "state_i": torch.empty((batch, 4), **i32),
            "dcnt": torch.empty((batch, num_tiles), **i32),
            "rare_f": torch.empty((batch, _RF), **f32),
            "rare_i": torch.empty((batch, _RI), **i32),
            "cand": torch.empty((batch, _RARE_NC), **f32),
            "psum": torch.empty((batch, _RARE_NC, num_tiles), **f32),
            "pmin": torch.empty((batch, _RARE_NC, num_tiles), **f32),
            "pcnt": torch.empty((batch, _RARE_NC, num_tiles), **i32),
        }
        _WORKSPACE[key] = ws
    return ws


def reset_workspace() -> None:
    _WORKSPACE.clear()


def _record(events: list | None) -> None:
    """Tests only: per-launch timing (a CUDA event after each launch)."""
    if events is not None:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        events.append(ev)


def apply_top_p_fast(
    logits: torch.Tensor,
    p: torch.Tensor,
    mask_value: float,
    normal_cdf_to_sigma_table: torch.Tensor,
    block_size: int,
    block_size_trunc: int,
    num_warps: int,
    *,
    skip_tiles: bool = True,
    lazy_cnt: bool = True,
    prefetch: bool = False,
    move_block: int = 2048,
    chunk: int = 1024,
    debug: dict | None = None,
    events: list | None = None,
    rare_multi: bool | None = None,
    out: torch.Tensor | None = None,
    stop_before_mask: bool = False,
) -> dict[str, torch.Tensor] | None:
    """Mask `logits` in place exactly like `_topk_topp_kernel` with k=None.

    With `stop_before_mask`, return the workspace after the pivot search
    (per-row mode / pivot / tie state) without masking: callers that apply the
    masking rule themselves on load (VLLM_NM4_TOPP_FOLD).

    `block_size`, `block_size_trunc` and `num_warps` must be the values the
    monolithic dispatch uses on this device: they fix the per-tile reduction
    order, which bit-identity relies on.
    """
    assert logits.ndim == 2 and logits.stride(1) == 1
    # BF16-input top-p: with `out`, a BF16 `logits` is converted to FP32 into
    # `out` by the first two passes (instead of a separate copy) and masked there.
    if out is None:
        assert logits.dtype == torch.float32
        out = logits
    assert out.dtype == torch.float32 and out.shape == logits.shape
    assert out.stride(1) == 1
    assert logits.dtype in (torch.float32, torch.bfloat16)
    copy = out.data_ptr() != logits.data_ptr()
    assert copy or logits.dtype == torch.float32
    # the pipeline runs in place on `out`; with `copy`, the row and tile-stats
    # passes write the FP32 copy of `logits` into it as they go
    src, logits = logits, out
    assert p.dtype == torch.float32 and p.ndim == 1
    p = p.contiguous()
    batch, vocab = logits.shape
    num_tiles = triton.cdiv(vocab, block_size)
    num_trunc = triton.cdiv(vocab, block_size_trunc)
    ws = _workspace(logits.device, batch, vocab, num_tiles, num_trunc)
    stride0 = logits.stride(0)
    common = dict(VOCAB_SIZE=vocab, BLOCK_SIZE=block_size, num_warps=num_warps)

    _record(events)
    _tpf_row_kernel[(batch,)](
        logits,
        stride0,
        p,
        normal_cdf_to_sigma_table,
        ws["rowstat"],
        src,
        src.stride(0),
        COPY=copy,
        **common,
    )
    _record(events)
    _tpf_tile_stats_kernel[(batch, num_tiles)](
        logits,
        stride0,
        p,
        ws["rowstat"],
        ws["tstat"],
        src,
        src.stride(0),
        COPY=copy,
        **common,
    )
    _record(events)
    _tpf_outlier_kernel[(batch, num_tiles)](
        logits,
        stride0,
        p,
        ws["rowstat"],
        ws["tstat"],
        ws["osum"],
        ws["ocnt"],
        ws["staging"],
        CHUNK=min(chunk, block_size),
        **common,
    )
    _record(events)
    _tpf_search_kernel[(batch,)](
        p,
        ws["rowstat"],
        ws["tstat"],
        ws["osum"],
        ws["ocnt"],
        ws["staging"],
        ws["tmax"],
        ws["state_f"],
        ws["state_i"],
        BLOCK_SIZE_TRUNC=block_size_trunc,
        MOVE_BLOCK=min(move_block, block_size),
        SKIP_TILES=skip_tiles,
        LAZY_CNT=lazy_cnt,
        PREFETCH=prefetch,
        **common,
    )
    _record(events)
    if debug is not None:  # tests only: per-row path after the search kernel
        debug["mode_search"] = ws["state_i"][:batch, 0].clone()
    if RARE_MULTI if rare_multi is None else rare_multi:
        rare = (
            ws["rare_f"],
            ws["rare_i"],
            ws["cand"],
            ws["psum"],
            ws["pmin"],
            ws["pcnt"],
        )
        step = dict(NC=_RARE_NC, K=_RARE_K, **common)
        _tpf_rare_step_kernel[(batch,)](
            p,
            ws["rowstat"],
            ws["tstat"],
            ws["state_f"],
            ws["state_i"],
            *rare,
            FIRST=True,
            **step,
        )
        for _ in range(_RARE_ROUNDS):
            _tpf_rare_tiles_kernel[(batch, num_tiles)](
                logits,
                stride0,
                ws["rowstat"],
                ws["state_i"],
                ws["rare_f"],
                ws["cand"],
                ws["psum"],
                ws["pmin"],
                ws["pcnt"],
                NC=_RARE_NC,
                **common,
            )
            _tpf_rare_step_kernel[(batch,)](
                p,
                ws["rowstat"],
                ws["tstat"],
                ws["state_f"],
                ws["state_i"],
                *rare,
                FIRST=False,
                **step,
            )
    else:
        _tpf_rare_kernel[(batch,)](
            logits,
            stride0,
            p,
            ws["rowstat"],
            ws["tstat"],
            ws["staging"],
            ws["state_f"],
            ws["state_i"],
            **common,
        )
    if debug is not None:
        debug["mode_final"] = ws["state_i"][:batch, 0].clone()
    _record(events)
    if stop_before_mask:
        return ws
    _tpf_mask_kernel[(batch, num_tiles)](
        logits,
        stride0,
        ws["state_f"],
        ws["state_i"],
        ws["dcnt"],
        out,
        out.stride(0),
        MASK_VALUE=mask_value,
        **common,
    )
    _record(events)
    _tpf_dup_mask_kernel[(batch, num_tiles)](
        logits,
        stride0,
        ws["state_f"],
        ws["state_i"],
        ws["dcnt"],
        out,
        out.stride(0),
        MASK_VALUE=mask_value,
        CHUNK=min(chunk, block_size),
        **common,
    )
    _record(events)
    return None


def _monolithic_block_config(device_type: str) -> tuple[int, int, int]:
    """(BLOCK_SIZE, BLOCK_SIZE_TRUNC, num_warps) that
    `topk_topp_triton._topk_topp` uses. Must match its selection: the tile
    shapes fix the reduction order reproduced bitwise here."""
    if device_type == "cpu":
        return 256, 128, 4
    if device_type == "xpu":
        return 4096, 2048, 4
    return 8192, 4096, 8


def _sigma_table(like: torch.Tensor) -> torch.Tensor:
    """topk_topp_triton's cached device copy of _NORMAL_CDF_TO_SIGMA_TABLE
    (created with `like`'s dtype if the cache is empty)."""
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.v1.sample.ops import topk_topp_triton as tt

    tables = tt._TRITON_TABLE_CACHE.get(like.device)
    if tables is None:
        with gpu_sync_allowed():
            tables = (
                like.new_tensor(tt._NORMAL_CDF_TO_SIGMA_TABLE),
                like.new_tensor(tt._PERCENTILE_TO_STD_TABLE),
            )
            tt._TRITON_TABLE_CACHE[like.device] = tables
    return tables[0]


def apply_top_p_monolithic(
    logits: torch.Tensor,
    p: torch.Tensor,
    mask_value: float,
    out: torch.Tensor | None = None,
    stop_before_mask: bool = False,
) -> dict[str, torch.Tensor] | None:
    """`apply_top_p_fast` with the monolithic kernel's tile configuration.
    With `out`, the sigma table is taken in `out`'s dtype."""
    block_size, block_size_trunc, num_warps = _monolithic_block_config(
        logits.device.type
    )
    return apply_top_p_fast(
        logits,
        p,
        mask_value,
        _sigma_table(logits if out is None else out),
        block_size,
        block_size_trunc,
        num_warps,
        out=out,
        stop_before_mask=stop_before_mask,
    )
