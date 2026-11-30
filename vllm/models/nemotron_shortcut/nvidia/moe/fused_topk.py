# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-k routing of a row of float32 scores in one kernel (VLLM_NM4_FUSED_TOPK).

Nemotron Shortcut's logit-space router (`NemotronShortcutMoE.route_logit_space`)
runs as a chain of torch ops: `topk(logits + bias, sorted=False)` (radix-select
gatherTopK), `gather`, `sigmoid`, `sum`, `+ 1e-20`, `/`, `* routed_scaling_factor`
and the router's int32 cast, nine kernels per MoE layer. The uniform routing
simulation (`VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random`) runs
`rand`, `topk(sorted=True)` (gatherTopK + a bitonic sort) and `ones`. This
kernel replaces everything after the scores in both: one launch, one warp per
row. The simulation keeps its `torch.rand` call, so its draws are unchanged.

Equal to the torch chains on the same inputs:
- Selection: torch.topk's order on float32 (its radix keys: NaN above
  everything, +0.0 above -0.0); among equal keys the lower index wins, as in
  gatherTopK's prefix-scan fill.
- Order of the ids: `sorted_ids=False` is torch.topk(sorted=False)'s order: the
  ids whose key is strictly above the k-th key in ascending id order, then the
  ids equal to the k-th key in ascending id order. `sorted_ids=True` gives
  descending keys with equal keys in ascending id order; torch's bitonic sort
  is unstable, so on exactly equal scores its slot order may differ (same set).
- Weights (`sigmoid_weights=True`): torch's float32 sigmoid `1 / (1 + expf(-x))`
  (libdevice expf, IEEE division) of the unbiased score; the renormalizing sum
  in the order of torch's reduction of a contiguous row of k <= 32 floats
  (block_width = last_pow2(k) lanes, lane x adds slots x and x + block_width,
  then halving: lane x adds lane x + block_width / 2, ..., then lane x + 1;
  for k = 10: ((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7)), a_x = s_x + s_x+8), `+ eps`,
  an IEEE division and the scaling factor. With FTZ libdevice math the results differ from torch's only where a
  sigmoid or a weight is a float32 denormal (scores below about -87).
"""

import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, tldevice, triton

logger = init_logger(__name__)

# VLLM_NM4_MOE_MASK_PAD (default off): the NM4 routing gives the batch's padding
# rows (DP padding to the busiest engine's token count, CUDA-graph padding)
# expert id -1 and weight 0, so no EP rank's experts compute them (FlashInfer's
# routing skips ids outside every rank's local range). Real rows are unchanged.
NM4_MOE_MASK_PAD = os.environ.get("VLLM_NM4_MOE_MASK_PAD", "0") == "1"
_NM4_PAD_OFF = [False]  # check mode: route once more without the mask


def nm4_moe_pad_rows(num_rows: int) -> torch.Tensor | None:
    """VLLM_NM4_MOE_MASK_PAD: the padding mask (bool `[num_rows]`, device) of
    the rows a MoE layer routes, or None: flag off, no DP, no mask in the
    forward context (the drafter's), VLLM_MOE_SKIP_PADDING off (the runner then
    does not refresh the mask), or a row count other than the mask's."""
    if not NM4_MOE_MASK_PAD or _NM4_PAD_OFF[0]:
        return None
    from vllm import envs
    from vllm.distributed import get_dp_group
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not envs.VLLM_MOE_SKIP_PADDING or not is_forward_context_available():
        return None
    if get_dp_group().world_size == 1:
        return None
    pad = get_forward_context().is_padding
    if (
        pad is None
        or pad.dtype != torch.bool
        or pad.dim() != 1
        or pad.shape[0] != num_rows
        or not pad.is_contiguous()
    ):
        return None
    return pad

# Reduction order of the renormalizing sum. 3 is torch's (see above; the only
# bitwise one in an internal probe on 32,768 rows); 0-2 are alternatives kept for
# that probe.
SUM_ORDER = 3
# Selection loop: False = per pick an int32 max of the keys, then an int32 min
# of the ids holding it; True = one int64 max of (key << 32 | BLOCK_E - 1 - id)
# (fewer dependent shuffles, more instructions). Same result.
PACKED = False
# Signed int32 radix keys: INT32_MIN is no float's key (it marks padding and
# taken lanes), INT32_MAX is NaN's.
_KEY_MIN = tl.constexpr(-2147483648)
_KEY_MAX = tl.constexpr(2147483647)
_KEY64_MIN = tl.constexpr(-9223372036854775808)


@triton.jit
def _torch_sigmoid(x, FAST_MATH: tl.constexpr):
    if FAST_MATH:
        return 1.0 / (1.0 + tl.exp(-x))
    den = 1.0 + tldevice.exp(-x)
    return tldevice.div_rn(tl.full(den.shape, 1.0, tl.float32), den)


@triton.jit
def _pair_sum(a, N: tl.constexpr):
    # [N] -> [N // 2]: element i is a[2 i] + a[2 i + 1]
    return tl.sum(tl.reshape(a, (N // 2, 2)), axis=1)


@triton.jit
def _adjacent_tree_sum(a, N: tl.constexpr):
    # shfl_down with offsets 1, 2, 4, ...: adjacent pairs first (N a power of 2 <= 32)
    if N == 32:
        b = _pair_sum(_pair_sum(_pair_sum(_pair_sum(a, 32), 16), 8), 4)
    elif N == 16:
        b = _pair_sum(_pair_sum(_pair_sum(a, 16), 8), 4)
    elif N == 8:
        b = _pair_sum(_pair_sum(a, 8), 4)
    elif N == 4:
        b = _pair_sum(a, 4)
    else:
        b = a
    return tl.sum(b, axis=0)


@triton.jit
def _halving_tree_sum(a, N: tl.constexpr):
    # shfl_down with offsets N / 2, ..., 2, 1: element i + N / 2 onto element i
    if N == 32:
        a = tl.sum(tl.reshape(a, (2, 16)), axis=0)
        a = tl.sum(tl.reshape(a, (2, 8)), axis=0)
        a = tl.sum(tl.reshape(a, (2, 4)), axis=0)
        a = tl.sum(tl.reshape(a, (2, 2)), axis=0)
    elif N == 16:
        a = tl.sum(tl.reshape(a, (2, 8)), axis=0)
        a = tl.sum(tl.reshape(a, (2, 4)), axis=0)
        a = tl.sum(tl.reshape(a, (2, 2)), axis=0)
    elif N == 8:
        a = tl.sum(tl.reshape(a, (2, 4)), axis=0)
        a = tl.sum(tl.reshape(a, (2, 2)), axis=0)
    elif N == 4:
        a = tl.sum(tl.reshape(a, (2, 2)), axis=0)
    return tl.sum(a, axis=0)


@triton.jit
def _row_sum(s, K: tl.constexpr, BLOCK_K: tl.constexpr, SUM_ORDER: tl.constexpr):
    """Sum of the K valid slots of s ([BLOCK_K], zeros past K; BLOCK_K = 2 x
    last_pow2(K)) in a fixed order. Adding a zero slot is exact."""
    BW: tl.constexpr = BLOCK_K // 2
    if SUM_ORDER == 0:
        # lane x (of BW = last_pow2(K)) holds slot x + slot x + BW, then
        # shfl_down 1, 2, 4, ...
        a = tl.sum(tl.reshape(s, (2, BW)), axis=0)
        total = _adjacent_tree_sum(a, BW)
    elif SUM_ORDER == 1:
        # left to right
        kslot = tl.arange(0, BLOCK_K)
        total = tl.sum(tl.where(kslot == 0, s, 0.0), axis=0)
        for j in tl.static_range(1, K):
            total += tl.sum(tl.where(kslot == j, s, 0.0), axis=0)
    elif SUM_ORDER == 2:
        # one lane per slot (BLOCK_K lanes), shfl_down 1, 2, 4, ...
        total = _adjacent_tree_sum(s, BLOCK_K)
    else:
        # torch: lane x holds slot x + slot x + BW, then shfl_down BW / 2, ..., 1
        a = tl.sum(tl.reshape(s, (2, BW)), axis=0)
        total = _halving_tree_sum(a, BW)
    return total


@triton.jit
def _fused_logit_bias_topk_kernel(
    scores_ptr,
    bias_ptr,
    weights_ptr,
    ids_ptr,
    pad_ptr,
    stride_row,
    routed_scaling_factor,
    eps,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SIGMOID_WEIGHTS: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    SORTED: tl.constexpr,
    SUM_ORDER: tl.constexpr,
    FAST_MATH: tl.constexpr,
    PACKED: tl.constexpr,
    HAS_PAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = scores_ptr + row * stride_row
    offs = tl.arange(0, BLOCK_E)
    emask = offs < E
    x = tl.load(row_ptr + offs, mask=emask, other=0.0)
    if HAS_BIAS:
        x = x + tl.load(bias_ptr + offs, mask=emask, other=0.0)

    # torch.topk's radix key (TopKTypeConfig<float>), as a signed int32 with
    # the same order: NaN largest, then +inf, ..., +0.0, -0.0, ..., -inf.
    bits = x.to(tl.int32, bitcast=True)
    key = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    key = tl.where(x != x, _KEY_MAX, key)
    key = tl.where(emask, key, _KEY_MIN)

    kslot = tl.arange(0, BLOCK_K)
    valid = kslot < K
    sel_id = tl.zeros([BLOCK_K], dtype=tl.int32)
    sel_key = tl.full([BLOCK_K], _KEY_MAX, dtype=tl.int32)
    if PACKED:
        k64 = (key.to(tl.int64) << 32) + (BLOCK_E - 1 - offs).to(tl.int64)
        for j in tl.static_range(K):
            m64 = tl.max(k64, axis=0)
            m = (m64 >> 32).to(tl.int32)
            idx = (BLOCK_E - 1 - (m64 - (m64 >> 32 << 32))).to(tl.int32)
            sel_id = tl.where(kslot == j, idx, sel_id)
            sel_key = tl.where(kslot == j, m, sel_key)
            k64 = tl.where(offs == idx, _KEY64_MIN, k64)
    else:
        for j in tl.static_range(K):
            m = tl.max(key, axis=0)
            idx = tl.min(tl.where(key == m, offs, BLOCK_E), axis=0)
            sel_id = tl.where(kslot == j, idx, sel_id)
            sel_key = tl.where(kslot == j, m, sel_key)
            key = tl.where(offs == idx, _KEY_MIN, key)

    if SORTED:
        out_id = sel_id
    else:
        # torch.topk(sorted=False): keys above the k-th first, then keys equal
        # to it, each group in ascending id order.
        kth = tl.min(sel_key, axis=0)
        grp = (sel_key == kth).to(tl.int32)
        c = tl.where(valid, grp * BLOCK_E + sel_id, 2 * BLOCK_E + kslot)
        pos = tl.sum((c[None, :] < c[:, None]).to(tl.int32), axis=1)
        out_id = tl.sum(
            tl.where(pos[None, :] == kslot[:, None], sel_id[None, :], 0), axis=1
        )

    if SIGMOID_WEIGHTS:
        # the unbiased score of each selected id (the row is in L1)
        sx = tl.load(row_ptr + out_id, mask=valid, other=0.0)
        s = tl.where(valid, _torch_sigmoid(sx, FAST_MATH), 0.0)
        if RENORMALIZE:
            total = _row_sum(s, K, BLOCK_K, SUM_ORDER) + eps
            den = tl.full([BLOCK_K], 0.0, tl.float32) + total
            if FAST_MATH:
                w = s / den
            else:
                w = tldevice.div_rn(s, den)
        else:
            w = s
        w = w * routed_scaling_factor
    else:
        w = tl.where(valid, 1.0, 0.0)

    if HAS_PAD:
        # a padding row: id -1 (no rank's expert), weight 0
        pad = tl.load(pad_ptr + row) != 0
        out_id = tl.where(pad, -1, out_id)
        w = tl.where(pad, 0.0, w)

    out = row * K + kslot
    tl.store(weights_ptr + out, w, mask=valid)
    tl.store(ids_ptr + out, out_id.to(ids_ptr.dtype.element_ty), mask=valid)


def fused_logit_bias_topk(
    scores: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    *,
    sigmoid_weights: bool,
    renormalize: bool,
    sorted_ids: bool,
    routed_scaling_factor: float = 1.0,
    indices_dtype: torch.dtype = torch.int32,
    eps: float = 1e-20,
    sum_order: int | None = None,
    fast_math: bool = False,
    packed: bool | None = None,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-`top_k` of `scores + bias` per row.

    Returns (weights float32 [T, top_k], ids `indices_dtype` [T, top_k]):
    - `sigmoid_weights=True`: sigmoid of the unbiased score, divided by the sum
      over the row's k plus `eps` if `renormalize`, times
      `routed_scaling_factor` (NemotronShortcutMoE.route_logit_space);
    - `sigmoid_weights=False`: all ones (the uniform routing simulation).
    `sorted_ids`: descending scores; else torch.topk(sorted=False)'s order.
    `sum_order` / `fast_math` / `packed` are for the [internal] probe and microbench.
    `is_padding` (bool `[T]`, VLLM_NM4_MOE_MASK_PAD): its rows get id -1 and
    weight 0; every other row is unchanged.
    """
    assert scores.dim() == 2 and scores.dtype == torch.float32, scores.dtype
    if scores.stride(-1) != 1:
        scores = scores.contiguous()
    num_tokens, num_experts = scores.shape
    assert 0 < top_k <= min(num_experts, 31), (top_k, num_experts)
    if bias is not None:
        assert bias.dtype == torch.float32 and bias.shape == (num_experts,)
        bias = bias.contiguous()
    weights = torch.empty(
        (num_tokens, top_k), dtype=torch.float32, device=scores.device
    )
    ids = torch.empty((num_tokens, top_k), dtype=indices_dtype, device=scores.device)
    if num_tokens == 0:
        return weights, ids
    if is_padding is not None:
        assert is_padding.dtype == torch.bool and is_padding.shape == (num_tokens,)
        assert is_padding.is_contiguous() and is_padding.device == scores.device
        assert indices_dtype in (torch.int32, torch.int64), indices_dtype
    # 2 x last_pow2(top_k): the renormalizing sum pairs slot x with x + BLOCK_K / 2
    block_k = 2 * (1 << (top_k.bit_length() - 1))
    _fused_logit_bias_topk_kernel[(num_tokens,)](
        scores,
        bias if bias is not None else scores,
        weights,
        ids,
        is_padding if is_padding is not None else scores,
        scores.stride(0),
        float(routed_scaling_factor),
        float(eps),
        E=num_experts,
        BLOCK_E=triton.next_power_of_2(num_experts),
        K=top_k,
        BLOCK_K=block_k,
        HAS_BIAS=bias is not None,
        SIGMOID_WEIGHTS=sigmoid_weights,
        RENORMALIZE=renormalize,
        SORTED=sorted_ids,
        SUM_ORDER=SUM_ORDER if sum_order is None else sum_order,
        FAST_MATH=fast_math,
        PACKED=PACKED if packed is None else packed,
        HAS_PAD=is_padding is not None,
        num_warps=1,
    )
    return weights, ids


def _route_uniform_fused(
    self,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    device: torch.device,
    indices_type: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """VLLM_NM4_FUSED_TOPK: the uniform strategy's routing with the fused
    top-k kernel the real logit-space router uses. Same draws (the same
    torch.rand call), same id sets, ids in descending score order (equal
    scores: ascending id; torch's bitonic sort may order those slots
    differently), all-one weights, `indices_type` ids. VLLM_NM4_MOE_MASK_PAD:
    padding rows get id -1 and weight 0 (the draws are unchanged)."""
    from vllm.models.nemotron_shortcut.nvidia.moe.fused_topk import (  # noqa: E501
        fused_logit_bias_topk,
        nm4_moe_pad_rows,
    )

    logger.info_once(
        "Routing simulation: uniform top-k with the fused kernel "
        "(VLLM_NM4_FUSED_TOPK)"
    )
    scores = torch.rand(num_tokens, num_experts, device=device)
    return fused_logit_bias_topk(
        scores,
        None,
        top_k,
        sigmoid_weights=False,
        renormalize=False,
        sorted_ids=True,
        indices_dtype=indices_type,
        is_padding=nm4_moe_pad_rows(num_tokens),
    )
