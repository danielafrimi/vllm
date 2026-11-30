# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-p folded into the rejection sampler's loads (VLLM_NM4_TOPP_FOLD=1, exact).

When top-p is the only sampling-parameter step (temperature 0 or 1, nothing
else), the served verify path runs the tile-parallel top-p on the BF16 logits,
writes the masked FP32 logits into a new buffer (a mask pass over every row,
plus a second pass for rows with ties at the boundary) and the rejection
kernels then read that buffer. Here the top-p stages run unchanged up to each
row's pivot (their FP32 working copy included); the two masking passes are
skipped. The rejection kernels load the BF16 logits instead and apply the same
per-element rule on load:

  * plain rows: keep x iff x > pivot;
  * rows with boundary ties: also drop the tied values (|x - tie| < 1e-9) past
    the first num_keep of them in index order. A small per-row pass finds the
    index of the num_keep-th tie, so the rule stays elementwise.

BF16 -> FP32 is exact and the rule is the masking pass's own expression, so the
consumers see the same FP32 values. Their loads keep the FP32 load's per-thread
vector width (4 elements), so every reduction sums the same values in the same
order. The sampled tokens are bitwise those of the unfolded path.

Rows outside that case (other sampling parameters, processed logprobs, sampling
masks, draft-logit, block or FLy verification, watermarking, trace replay,
<= 64 rows, unaligned logits) take the unfolded path.

VLLM_NM4_TOPP_DUMP=<dir> (debug only, never for timing): DP rank 0 saves the
verify inputs (BF16 logits and the per-row sampling state) of a few large
eager calls, so the fold can be checked and timed on served logits.
"""

import os

import numpy as np
import torch

from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.sample.ops import topk_topp_triton as tt
from vllm.models.nemotron_shortcut.nvidia.sample import topp_fast_triton as tf
from vllm.models.nemotron_shortcut.nvidia.sample import top_p_bf16
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu

logger = init_logger(__name__)

ENABLED = os.environ.get("VLLM_NM4_TOPP_FOLD", "0") == "1"
DUMP_DIR = os.environ.get("VLLM_NM4_TOPP_DUMP") or None
# One line when the fold is on (the module is imported on the rejection
# sampler's first call) and one more the first time a verify batch takes the
# fold, so a served run's log shows whether its requests reached this path.
if ENABLED:
    logger.info(
        "Top-p fold on (VLLM_NM4_TOPP_FOLD=1): the rejection kernels apply "
        "top-p on their loads"
    )
_FOLD_SEEN = False
_INT_MAX = 2147483647
# Per-thread vector width of the FP32 loads the consumers replace (16 bytes).
_VEC = 4


@triton.jit
def _fold_apply(x, idx, mode, pivot, tie, cut):
    """The masking pass's rule on FP32 values x at token ids idx."""
    keep = (x > pivot) & ~((tl.abs(x - tie) < 1e-9) & (idx > cut))
    masked = (mode == 1) | (mode == 3)
    return tl.where(masked & ~keep, float("-inf"), x)


@triton.jit
def _fold_cut_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    STATE_F,
    STATE_I,
    VOCAB_SIZE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Rows with boundary ties: the index of the num_keep-th tie (-1 if none is
    kept; INT_MAX if all are). Other rows: INT_MAX (the tie term is off)."""
    row = tl.program_id(0)
    mode = tl.load(STATE_I + row * 4 + 0)
    cut = tl.full((), 2147483647, tl.int32)
    if mode == 3:
        # num_keep < the row's tie count <= its vocab size here: fits in int32
        num_keep = tl.load(STATE_I + row * 4 + 1)
        tie = tl.load(STATE_F + row * 2 + 1)
        ROW = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0
        cut = tl.full((), -1, tl.int32)
        seen = tl.zeros((), dtype=tl.int32)
        start = 0
        while (seen < num_keep) & (start < VOCAB_SIZE):
            offs = start + tl.arange(0, CHUNK)
            m = offs < VOCAB_SIZE
            x = tl.load(ROW + offs, mask=m, other=float("-inf")).to(tl.float32)
            dup = (tl.abs(x - tie) < 1e-9) & m
            rank = tl.cumsum(dup.to(tl.int32), axis=0) + seen
            hit = dup & (rank == num_keep)
            cut = tl.maximum(cut, tl.max(tl.where(hit, offs, -1), axis=0))
            seen += tl.sum(dup.to(tl.int32), axis=0)
            start += CHUNK
        if seen < num_keep:
            cut = tl.full((), 2147483647, tl.int32)
    tl.store(STATE_I + row * 4 + 3, cut)


@triton.jit
def _fold_row_state(STATE_F, STATE_I, row):
    mode = tl.load(STATE_I + row * 4 + 0)
    pivot = tl.load(STATE_F + row * 2 + 0)
    tie = tl.load(STATE_F + row * 2 + 1)
    cut = tl.load(STATE_I + row * 4 + 3)
    return mode, pivot, tie, cut


# The unfolded _compute_local_logits_stats_kernel without draft logits; the
# target load reads BF16 at the FP32 load's vector width and applies the rule.
@triton.jit(do_not_specialize=["num_logits"])
def _fold_stats_kernel(
    target_local_argmax_ptr,
    target_local_argmax_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    target_logits_ptr,
    target_logits_stride,
    state_f_ptr,
    state_i_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    vocab_size,
    num_logits,
    BLOCK_SIZE: tl.constexpr,
    VEC: tl.constexpr,
):
    logit_idx = tl.program_id(0).to(tl.int64)

    if rsu._is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits):
        return

    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)

    block_idx = tl.program_id(1)
    block_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < vocab_size
    mode, pivot, tie, cut = _fold_row_state(state_f_ptr, state_i_ptr, logit_idx)

    if temp == 0.0:
        ptrs = tl.max_contiguous(
            target_logits_ptr + logit_idx * target_logits_stride + block_offsets, [VEC]
        )
        target_logits = tl.load(ptrs, mask=mask, other=float("-inf")).to(tl.float32)
        target_logits = _fold_apply(target_logits, block_offsets, mode, pivot, tie, cut)
        value, idx = tl.max(target_logits, axis=0, return_indices=True)
        token_id = block_idx * BLOCK_SIZE + idx
        tl.store(
            target_local_argmax_ptr
            + logit_idx * target_local_argmax_stride
            + block_idx,
            token_id,
        )
        tl.store(
            target_local_max_ptr + logit_idx * target_local_max_stride + block_idx,
            value,
        )
    else:
        ptrs = tl.max_contiguous(
            target_logits_ptr + logit_idx * target_logits_stride + block_offsets, [VEC]
        )
        target_logits = tl.load(ptrs, mask=mask, other=float("-inf")).to(tl.float32)
        target_logits = _fold_apply(target_logits, block_offsets, mode, pivot, tie, cut)
        target_max, target_sumexp = rsu._compute_max_and_sumexp(target_logits)
        tl.store(
            target_local_max_ptr + logit_idx * target_local_max_stride + block_idx,
            target_max,
        )
        tl.store(
            target_local_sumexp_ptr
            + logit_idx * target_local_sumexp_stride
            + block_idx,
            target_sumexp,
        )


# The unfolded _rejection_kernel for one-hot drafts without block or FLy
# verification (the only cases the fold takes); the draft-token load applies
# the rule.
@triton.jit
def _fold_rejection_kernel(
    sampled_ptr,
    sampled_stride,
    rejected_steps_ptr,
    target_rejected_logsumexp_ptr,
    draft_rejected_logsumexp_ptr,
    target_logits_ptr,
    target_logits_stride,
    state_f_ptr,
    state_i_ptr,
    target_local_argmax_ptr,
    target_local_argmax_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_sampled_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    synthetic_conditional_rates_ptr,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    SYNTHETIC_MODE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_draft_tokens = end_idx - start_idx - 1
    seed = tl.load(seed_ptr + req_state_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_greedy = temp == 0.0

    accepted_length = tl.zeros((), tl.int64)
    target_lse = 0.0
    draft_lse = 0.0
    verifying = True
    for i in range(num_draft_tokens):
        logit_idx = start_idx + i
        draft_sampled = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        is_valid_draft = draft_sampled >= 0
        draft_sampled = tl.maximum(0, draft_sampled)
        if not is_greedy:
            verifying &= is_valid_draft
        if verifying:
            target_argmax = tl.full((), 0, tl.int64)
            accepted = False
            pos = tl.load(pos_ptr + logit_idx)
            u = rsu.tl_rand32(seed, pos, includes_zero=False)
            if is_greedy:
                target_argmax = rsu._compute_global_target_argmax(
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_argmax_ptr,
                    target_local_argmax_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                else:
                    accepted = target_argmax == draft_sampled
                accepted &= is_valid_draft
            else:
                mode, pivot, tie, cut = _fold_row_state(
                    state_f_ptr, state_i_ptr, logit_idx
                )
                target_logit = tl.load(
                    target_logits_ptr + logit_idx * target_logits_stride + draft_sampled,
                    mask=is_valid_draft,
                    other=float("-inf"),
                ).to(tl.float32)
                target_logit = _fold_apply(
                    target_logit, draft_sampled, mode, pivot, tie, cut
                )
                step_target_lse = rsu._compute_global_logsumexp(
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_sumexp_ptr,
                    target_local_sumexp_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                target_logprob = target_logit - step_target_lse
                draft_logprob = 0.0
                target_lse = step_target_lse
                draft_lse = 0.0
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                else:
                    accepted = target_logprob > tl.log(u) + draft_logprob

            verifying = accepted
            accepted_length += accepted
            tl.store(
                sampled_ptr + req_idx * sampled_stride + i,
                target_argmax if is_greedy and not accepted else draft_sampled,
            )

    tl.store(rejected_steps_ptr + req_idx, accepted_length)
    tl.store(target_rejected_logsumexp_ptr + req_idx, target_lse)
    tl.store(draft_rejected_logsumexp_ptr + req_idx, draft_lse)


# The unfolded _resample_kernel for one-hot drafts without watermarking or
# block verification; the row load reads BF16 at the FP32 load's vector width
# and applies the rule.
@triton.jit
def _fold_resample_kernel(
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    resampled_local_max_ptr,
    resampled_local_max_stride,
    target_logits_ptr,
    target_logits_stride,
    state_f_ptr,
    state_i_ptr,
    rejected_step_ptr,
    cu_num_logits_ptr,
    expanded_idx_mapping_ptr,
    draft_sampled_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    USE_FP64: tl.constexpr,
    SKIP_MASKED_BLOCKS: tl.constexpr,
    VEC: tl.constexpr,
):
    req_idx = tl.program_id(0)
    resample_idx = tl.load(rejected_step_ptr + req_idx)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    resample_token_idx = start_idx + resample_idx
    req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(tl.int64)

    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_bonus = resample_token_idx == end_idx - 1
    if temp == 0.0 and not is_bonus:
        return

    rejected_draft_token = tl.load(
        draft_sampled_ptr + resample_token_idx + 1,
        mask=not is_bonus,
        other=0,
    )
    is_valid_rejected_draft = rejected_draft_token >= 0

    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    ptrs = tl.max_contiguous(
        target_logits_ptr + resample_token_idx * target_logits_stride + block, [VEC]
    )
    target_logits = tl.load(ptrs, mask=mask, other=float("-inf")).to(tl.float32)
    mode, pivot, tie, cut = _fold_row_state(state_f_ptr, state_i_ptr, resample_token_idx)
    target_logits = _fold_apply(target_logits, block, mode, pivot, tie, cut)

    if SKIP_MASKED_BLOCKS and tl.max(target_logits, axis=0) == float("-inf"):
        tl.store(
            resampled_local_argmax_ptr
            + req_idx * resampled_local_argmax_stride
            + block_idx,
            block_idx * BLOCK_SIZE,
        )
        tl.store(
            resampled_local_max_ptr + req_idx * resampled_local_max_stride + block_idx,
            float("-inf"),
        )
        return

    if is_bonus or not is_valid_rejected_draft:
        residual_logits = target_logits
    else:
        residual_logits = tl.where(
            block != rejected_draft_token,
            target_logits,
            float("-inf"),
        ).to(tl.float32)

    value, idx = rsu._seeded_resample_argmax(
        residual_logits,
        block,
        mask,
        resample_token_idx,
        expanded_idx_mapping_ptr,
        temp_ptr,
        seed_ptr,
        pos_ptr,
        vocab_size,
        USE_FP64=USE_FP64,
    )
    token_id = block_idx * BLOCK_SIZE + idx
    tl.store(
        resampled_local_argmax_ptr
        + req_idx * resampled_local_argmax_stride
        + block_idx,
        token_id,
    )
    tl.store(
        resampled_local_max_ptr + req_idx * resampled_local_max_stride + block_idx,
        value,
    )


def topp_state(
    logits: torch.Tensor, top_p: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The unfolded top-p up to each row's pivot, then the tie cut.

    Returns the top-p workspace's per-row float state (pivot, tie value) and
    int state (mode, num_keep, tie count, cut)."""
    out = torch.empty_like(logits, dtype=torch.float32)
    ws = tf.apply_top_p_monolithic(
        logits, top_p.to(torch.float32), float("-inf"), out=out, stop_before_mask=True
    )
    assert ws is not None
    _fold_cut_kernel[(logits.shape[0],)](
        logits,
        logits.stride(0),
        ws["state_f"],
        ws["state_i"],
        VOCAB_SIZE=logits.shape[1],
        CHUNK=1024,
        num_warps=4,
    )
    return ws["state_f"], ws["state_i"]


def rejection_sample_fold(
    target_logits: torch.Tensor,
    state_f: torch.Tensor,
    state_i: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    num_speculative_steps: int,
    synthetic_conditional_rates: torch.Tensor | None = None,
    use_fp64: bool = False,
    skip_masked_vocab_blocks: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """rejection_sample for one-hot drafts on the BF16 logits, with the top-p
    rule applied on load (same launches, grids and block sizes)."""
    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1
    num_reqs = cu_num_logits.shape[0] - 1
    num_logits, vocab_size = target_logits.shape

    VOCAB_BLOCK_SIZE = 8192
    vocab_num_blocks = triton.cdiv(vocab_size, VOCAB_BLOCK_SIZE)
    padded_vocab_num_blocks = triton.next_power_of_2(vocab_num_blocks)
    f32 = dict(dtype=torch.float32, device=target_logits.device)
    target_local_argmax = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.int64
    )
    target_local_max = torch.empty(num_logits, vocab_num_blocks, **f32)
    target_local_sumexp = torch.empty(num_logits, vocab_num_blocks, **f32)
    _fold_stats_kernel[(num_logits, vocab_num_blocks)](
        target_local_argmax,
        target_local_argmax.stride(0),
        target_local_max,
        target_local_max.stride(0),
        target_local_sumexp,
        target_local_sumexp.stride(0),
        target_logits,
        target_logits.stride(0),
        state_f,
        state_i,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        vocab_size,
        num_logits,
        BLOCK_SIZE=VOCAB_BLOCK_SIZE,
        VEC=_VEC,
    )

    sampled = draft_sampled.new_empty(
        num_reqs, num_speculative_steps + 1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    target_rejected_logsumexp = torch.empty(num_reqs, **f32)
    draft_rejected_logsumexp = torch.empty(num_reqs, **f32)
    _fold_rejection_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        target_rejected_logsumexp,
        draft_rejected_logsumexp,
        target_logits,
        target_logits.stride(0),
        state_f,
        state_i,
        target_local_argmax,
        target_local_argmax.stride(0),
        target_local_max,
        target_local_max.stride(0),
        target_local_sumexp,
        target_local_sumexp.stride(0),
        draft_sampled,
        cu_num_logits,
        idx_mapping,
        temperature,
        seed,
        pos,
        synthetic_conditional_rates,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
        SYNTHETIC_MODE=synthetic_conditional_rates is not None,
        num_warps=1,
    )

    RESAMPLE_BLOCK_SIZE = 1024
    resample_num_blocks = triton.cdiv(vocab_size, RESAMPLE_BLOCK_SIZE)
    padded_resample_num_blocks = triton.next_power_of_2(resample_num_blocks)
    resampled_local_argmax = target_logits.new_empty(
        num_reqs, resample_num_blocks, dtype=torch.int64
    )
    resampled_local_max = target_logits.new_empty(
        num_reqs,
        resample_num_blocks,
        dtype=torch.float64 if use_fp64 else torch.float32,
    )
    _fold_resample_kernel[(num_reqs, resample_num_blocks)](
        resampled_local_argmax,
        resampled_local_argmax.stride(0),
        resampled_local_max,
        resampled_local_max.stride(0),
        target_logits,
        target_logits.stride(0),
        state_f,
        state_i,
        num_sampled,
        cu_num_logits,
        expanded_idx_mapping,
        draft_sampled,
        temperature,
        seed,
        pos,
        vocab_size,
        BLOCK_SIZE=RESAMPLE_BLOCK_SIZE,
        USE_FP64=use_fp64,
        SKIP_MASKED_BLOCKS=skip_masked_vocab_blocks,
        VEC=_VEC,
    )

    rsu._insert_resampled_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        resampled_local_argmax,
        resampled_local_argmax.stride(0),
        resampled_local_max,
        resampled_local_max.stride(0),
        resample_num_blocks,
        cu_num_logits,
        expanded_idx_mapping,
        temperature,
        PADDED_RESAMPLE_NUM_BLOCKS=padded_resample_num_blocks,
        num_warps=1,
    )
    return sampled, num_sampled


def fold_top_p(sampler, logits: torch.Tensor, expanded_idx_mapping, idx_mapping_np):
    """Each row's top_p if the unfolded path would take top_p_bf16.apply's
    BF16 top-p (same checks) and the BF16 rows keep the FP32 load's vector
    width; else None."""
    if not top_p_bf16.ENABLED or not np.any(sampler.needs_logits_processing[idx_mapping_np]):
        return None
    if (
        logits.dtype != torch.bfloat16
        or logits.device.type != "cuda"
        or logits.ndim != 2
        or logits.stride(1) != 1
        or logits.stride(0) % 16 != 0
        or logits.data_ptr() % 16 != 0
        or logits.shape[0] <= tt._SPLIT_MAX_BATCH
        or not tf.supported(logits)
    ):
        return None
    for processor in sampler.logits_processors:
        if isinstance(processor, LogitBiasState):
            if np.any(processor.use_logit_bias[idx_mapping_np]):
                return None
        elif isinstance(processor, PenaltiesState):
            if np.any(processor.use_penalty[idx_mapping_np]):
                return None
        elif isinstance(processor, BadWordsState):
            if int(processor.num_bad_words.np[idx_mapping_np].max()) != 0:
                return None
        else:
            return None
    tb = sampler.thinking_budget_state
    if tb.enabled and np.any(tb.use_thinking_budget[idx_mapping_np]):
        return None
    states = sampler.sampling_states
    temp_np = states.temperature.np[idx_mapping_np]
    if not np.all((temp_np == 0.0) | (temp_np == 1.0)):
        return None
    if not np.all(states.min_p.np[idx_mapping_np] == 0.0):
        return None
    top_k, top_p, _ = states.get_top_k_top_p(
        expanded_idx_mapping, idx_mapping_np, logits.shape[-1]
    )
    if top_k is not None or top_p is None:
        return None
    return top_p


def try_verify(
    rs,
    logits: torch.Tensor,
    draft_logits,
    draft_sampled: torch.Tensor,
    pos: torch.Tensor,
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    idx_mapping_np: np.ndarray,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
):
    """RejectionSampler._verify with the fold, or None for the unfolded path.
    The returned logits stand in for the processed logits, which the fold's
    callers never read (no processed logprobs, no sampling masks)."""
    sampler = rs.sampler
    if (
        draft_logits is not None
        or rs.use_block_verification
        or rs.fly_window_size
        or rs.watermark_key is not None
        or sampler.trace_replay_state is not None
        or sampler.return_sampling_mask
        or sampler.logprobs_mode in PROCESSED_LOGPROBS_MODES
    ):
        return None
    top_p = fold_top_p(sampler, logits, expanded_idx_mapping, idx_mapping_np)
    if top_p is None:
        return None
    global _FOLD_SEEN
    if not _FOLD_SEEN:
        _FOLD_SEEN = True
        logger.info(
            "Top-p fold engaged: a verify batch of %d rows took the folded "
            "rejection kernels",
            logits.shape[0],
        )
    state_f, state_i = topp_state(logits, top_p)
    sampled, num_sampled = rejection_sample_fold(
        logits,
        state_f,
        state_i,
        draft_sampled,
        cu_num_logits,
        pos,
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        rs.num_speculative_steps,
        rs.synthetic_conditional_rates,
        use_fp64=sampler.use_fp64_gumbel,
        skip_masked_vocab_blocks=bool(np.any(sampler.may_mask_logits[idx_mapping_np])),
    )
    return logits, sampled, num_sampled


_DUMP = {"seen": 0, "saved": 0}


def maybe_dump(
    rs,
    logits,
    draft_sampled,
    pos,
    cu_num_logits,
    idx_mapping,
    idx_mapping_np,
    expanded_idx_mapping,
    expanded_local_pos,
) -> None:
    """Debug only: save the verify inputs of a few large eager calls (DP rank 0,
    it synchronizes). Knobs: VLLM_NM4_TOPP_DUMP_MIN_ROWS (default 512),
    _SKIP (calls skipped first, default 8), _MAX (default 40)."""
    if DUMP_DIR is None or torch.cuda.is_current_stream_capturing():
        return
    try:
        from vllm.distributed.parallel_state import get_dp_group

        if get_dp_group().rank_in_group != 0:
            return
    except Exception:  # noqa: BLE001 - no DP group: single engine
        pass
    min_rows = int(os.environ.get("VLLM_NM4_TOPP_DUMP_MIN_ROWS", "512"))
    skip = int(os.environ.get("VLLM_NM4_TOPP_DUMP_SKIP", "8"))
    most = int(os.environ.get("VLLM_NM4_TOPP_DUMP_MAX", "40"))
    if logits.ndim != 2 or logits.shape[0] < min_rows or _DUMP["saved"] >= most:
        return
    _DUMP["seen"] += 1
    if _DUMP["seen"] <= skip:
        return
    sampler = rs.sampler
    states = sampler.sampling_states
    _, top_p, _ = states.get_top_k_top_p(
        expanded_idx_mapping, idx_mapping_np, logits.shape[-1]
    )
    rec = {
        "logits": logits.detach().cpu(),
        "top_p": None if top_p is None else top_p.float().cpu(),
        "draft_sampled": draft_sampled.cpu(),
        "pos": pos.cpu(),
        "cu_num_logits": cu_num_logits.cpu(),
        "idx_mapping": idx_mapping.cpu(),
        "expanded_idx_mapping": expanded_idx_mapping.cpu(),
        "expanded_local_pos": expanded_local_pos.cpu(),
        "temperature": states.temperature.gpu.cpu(),
        "seeds": states.seeds.gpu.cpu(),
        "may_mask": bool(np.any(sampler.may_mask_logits[idx_mapping_np])),
        "num_speculative_steps": rs.num_speculative_steps,
        "synthetic_rates": None
        if rs.synthetic_conditional_rates is None
        else rs.synthetic_conditional_rates.cpu(),
        "fold_eligible": fold_top_p(sampler, logits, expanded_idx_mapping, idx_mapping_np)
        is not None,
    }
    os.makedirs(DUMP_DIR, exist_ok=True)
    n = _DUMP["saved"]
    # written under a temporary name and renamed: a reader never sees a partial step
    tmp = os.path.join(DUMP_DIR, f".step.{n:03d}.pt.tmp")
    try:
        torch.save(rec, tmp)
        os.replace(tmp, os.path.join(DUMP_DIR, f"step.{n:03d}.pt"))
    except OSError:
        # a debug dump must never take the server down (e.g. a full disk): stop dumping
        _DUMP["saved"] = most
        return
    _DUMP["saved"] = n + 1
