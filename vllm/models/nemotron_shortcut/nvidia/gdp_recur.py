# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""NM4 GDP decode / MTP-verify recurrence (``VLLM_NM4_GDP_RECUR``).

Ported unchanged from Daniel Afrimi's GB300 disaggregated-serving work (FlashInfer
#9721 is its FlashInfer form) to the upstream package layout.

Drop-in for ``flashinfer.cake_gdp.cake_gated_delta_product_mtp`` with the
arguments NM4 passes (q/k L2 norm in the kernel, FP32 state pool
``[P, HV, 64, 128]``, per-token scatter of the state or one write slot).
Per batch row ``n`` and head ``h``::

    alpha_t = exp(-exp(A_log) * softplus(a_t + dt_bias))   # softplus threshold 20
    S = alpha_t * S
    for j < num_householder:
        kq = k_tj * rsqrt(|k_tj|^2 + 1e-6);  u = S kq;  S += sigmoid(b_tj) (v_tj - u) (x) kq
    out_t = S (q_t * rsqrt(|q_t|^2 + 1e-6) * scale)
    state[ssm_state_indices[n, t]] = S        (a negative slot skips the write)

``cuda`` (default of the switch): one NVRTC-compiled kernel per (T, tile).
State rows are independent, so a head's 64 rows are split over
``64 / rows`` CTAs (more CTAs for the small TP batches, where CAKE runs one
CTA per head); every global load of the prologue (state rows, all k/q/v/a/b
of the window) is issued before the first use; the snapshots are written with
coalesced 16-byte stores; any T compiles to a static program (CAKE has static
programs for T = 1, 4, 8 only, so MTP K5's T = 6 runs its generic runtime-T
program at ~2.3 TB/s). Per row the arithmetic is CAKE's lane-owns-rows body,
op for op (same lane width as the CAKE program the call would select, same
FP32 FMA chains and shuffle order).

Gates: ``cuda`` computes them with IEEE-accurate libdevice math, no fast-math
build: beta = 1 / (1 + expf(-b)) (IEEE division), softplus = log1pf(expf(x)),
alpha = expf(-expf(A_log) * softplus), and its state chain's f32x2 FMA /
multiply keep denormals (``fma.rn.f32x2``; kernel ``nm4_gdp_recur_exact``).
``cudafast`` is the disagg port as it was (CAKE's approximate intrinsics:
rcp.approx sigmoid, lg2.approx softplus, __expf, NVRTC --use_fast_math, and
``fma.rn.ftz.f32x2``; kernel ``nm4_gdp_recur``; bitwise equal to CAKE), kept
as the numerics reference; ``cudaftz`` = exact gates with the FTZ chain
(``nm4_gdp_recur_exact_ftz``, to measure what FTZ does). Everything else (FP32
state, FP32 FMA accumulation order, BF16 output rounding) is the same in all.
``triton`` is a plain Triton version (slower; kept for reference).
"""

import torch

from vllm.triton_utils import tl, triton

HEAD_K = 128
HEAD_V = 64


@triton.jit
def _gdp_recur_kernel(
    q_ptr, k_ptr, v_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr,
    state_ptr, read_ptr, write_ptr, scatter_ptr, out_ptr,
    num_heads, pool_size, scale,
    sq_n, sq_t, sq_h,
    sk_n, sk_t, sk_j, sk_h,
    sv_n, sv_t, sv_j, sv_h,
    sa_n, sa_t, sa_h,
    sb_n, sb_t, sb_j, sb_h,
    ss_p, ss_h, ss_v,
    sc_n, sc_t,
    so_n, so_t, so_h,
    T: tl.constexpr, NH: tl.constexpr, BV: tl.constexpr, DK: tl.constexpr,
    SCATTER: tl.constexpr, WRITE_FINAL: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // num_heads
    h = pid - n * num_heads
    rows = tl.program_id(1) * BV + tl.arange(0, BV)
    cols = tl.arange(0, DK)
    r = tl.load(read_ptr + n).to(tl.int64)
    if (r >= 0) & (r < pool_size):
        n64 = n.to(tl.int64)
        h64 = h.to(tl.int64)
        tile = h64 * ss_h + rows[:, None].to(tl.int64) * ss_v + cols[None, :]
        S = tl.load(state_ptr + r * ss_p + tile)
        neg_a = -tl.exp(tl.load(A_log_ptr + h))
        dtb = tl.load(dt_bias_ptr + h)
        for t in tl.static_range(T):
            x = tl.load(a_ptr + n64 * sa_n + t * sa_t + h64 * sa_h).to(tl.float32) + dtb
            sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
            S = S * tl.exp(neg_a * sp)
            for j in tl.static_range(NH):
                kj = tl.load(k_ptr + n64 * sk_n + t * sk_t + j * sk_j + h64 * sk_h + cols).to(tl.float32)
                kj = kj * tl.math.rsqrt(tl.sum(kj * kj, axis=0) + 1e-6)
                vj = tl.load(v_ptr + n64 * sv_n + t * sv_t + j * sv_j + h64 * sv_h + rows).to(tl.float32)
                bj = tl.load(b_ptr + n64 * sb_n + t * sb_t + j * sb_j + h64 * sb_h).to(tl.float32)
                bj = 1.0 / (1.0 + tl.exp(-bj))
                u = tl.sum(S * kj[None, :], axis=1)
                S = S + (bj * (vj - u))[:, None] * kj[None, :]
            if SCATTER:
                slot = tl.load(scatter_ptr + n64 * sc_n + t * sc_t).to(tl.int64)
                if (slot >= 0) & (slot < pool_size):
                    tl.store(state_ptr + slot * ss_p + tile, S)
            qv = tl.load(q_ptr + n64 * sq_n + t * sq_t + h64 * sq_h + cols).to(tl.float32)
            qv = qv * (tl.math.rsqrt(tl.sum(qv * qv, axis=0) + 1e-6) * scale)
            o = tl.sum(S * qv[None, :], axis=1)
            tl.store(out_ptr + n64 * so_n + t * so_t + h64 * so_h + rows, o.to(out_ptr.dtype.element_ty))
        if WRITE_FINAL:
            w = tl.load(write_ptr + n).to(tl.int64)
            if (w >= 0) & (w < pool_size):
                tl.store(state_ptr + w * ss_p + tile, S)


def default_config(batch: int, heads: int, num_tokens: int) -> tuple[int, int]:
    """(BV, num_warps) per problem size: state heads ``batch * heads``."""
    state_heads = batch * heads
    if state_heads <= 64:
        return 8, 2
    if state_heads <= 320:
        return 16, 4
    return 32, 4


def gdp_recur_mtp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    scale: float | None = None,
    output: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    output_state_indices: torch.Tensor | None = None,
    config: tuple[int, int] | None = None,
    disable_state_update: bool | None = False,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``cake_gated_delta_product_mtp(..., use_qk_l2norm=True,
    disable_state_update=False)`` semantics: q ``[B, T, H, 128]``, k
    ``[B, T, n, H, 128]``, v ``[B, T, n, H, 64]``, a ``[B, T, H]``, b
    ``[B, T, n, H]`` (bf16 views, last dim dense), FP32 A_log / dt_bias ``[H]``.
    Rows with a negative read slot are skipped (their output keeps its value).
    """
    assert use_qk_l2norm and not disable_state_update, "NM4 calls only"
    B, T, H, DK = q.shape
    NH = k.shape[2]
    assert DK == HEAD_K and v.shape[-1] == HEAD_V and k.shape[-1] == HEAD_K
    assert initial_state.dtype == torch.float32 and initial_state.stride(-1) == 1
    for name, t in (("q", q), ("k", k), ("v", v)):
        assert t.stride(-1) == 1, f"{name} needs a dense last dim"
    if output is None:
        output = torch.zeros((B, T, H, HEAD_V), dtype=q.dtype, device=q.device)
    assert output.stride(-1) == 1
    if B == 0 or T == 0:
        return output, initial_state
    scale = HEAD_K**-0.5 if scale is None else float(scale)
    scatter = ssm_state_indices is not None
    write_slots = initial_state_indices if output_state_indices is None else output_state_indices
    sc = ssm_state_indices if scatter else initial_state_indices.view(B, 1)
    BV, num_warps = config if config is not None else default_config(B, H, T)
    grid = (B * H, HEAD_V // BV)
    _gdp_recur_kernel[grid](
        q, k, v, a, b, A_log, dt_bias,
        initial_state, initial_state_indices, write_slots, sc, output,
        H, initial_state.size(0), scale,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        a.stride(0), a.stride(1), a.stride(2),
        b.stride(0), b.stride(1), b.stride(2), b.stride(3),
        initial_state.stride(0), initial_state.stride(1), initial_state.stride(2),
        sc.stride(0), sc.stride(1),
        output.stride(0), output.stride(1), output.stride(2),
        T=T, NH=NH, BV=BV, DK=HEAD_K,
        SCATTER=scatter, WRITE_FINAL=not scatter,
        num_warps=num_warps,
    )
    return output, initial_state


_CUDA_SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define NHH 3
#define DK 128
#define NVEC (T_STEPS * NHH)
#define THREADS (ROWS_PER_CTA / RPL * LANES)
#define NCH (DK / (4 * LANES))
#define NPR (2 * NCH)

__device__ __forceinline__ float bf_lo(u32 x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf_hi(u32 x) { return __uint_as_float(x & 0xffff0000u); }
__device__ __forceinline__ u16 f2bf(float f) {
  u32 u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (u16)(u >> 16);
}
__device__ __forceinline__ float rcp_approx(float x) {
  float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ float lg2_approx(float x) {
  float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
// CHAIN_FTZ 1: the state chain's f32x2 FMA / multiply flush denormals (.ftz,
// CAKE's); 0: IEEE FP32 (denormals kept).
#if CHAIN_FTZ
#define F32X2_FMA "fma.rn.ftz.f32x2"
#define F32X2_MUL "mul.rn.ftz.f32x2"
#else
#define F32X2_FMA "fma.rn.f32x2"
#define F32X2_MUL "mul.rn.f32x2"
#endif
__device__ __forceinline__ float2 ffma2(float2 a, float2 b, float2 c) {
#if __CUDA_ARCH__ >= 1000
  float2 r;
  asm(F32X2_FMA " %0, %1, %2, %3;" : "=l"(*(u64*)&r)
      : "l"(*(const u64*)&a), "l"(*(const u64*)&b), "l"(*(const u64*)&c));
  return r;
#else
  return make_float2(__fmaf_rn(a.x, b.x, c.x), __fmaf_rn(a.y, b.y, c.y));
#endif
}
__device__ __forceinline__ float2 fmul2(float2 a, float2 b) {
#if __CUDA_ARCH__ >= 1000
  float2 r;
  asm(F32X2_MUL " %0, %1, %2;" : "=l"(*(u64*)&r)
      : "l"(*(const u64*)&a), "l"(*(const u64*)&b));
  return r;
#else
  return make_float2(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y));
#endif
}

// One CTA = ROWS_PER_CTA state rows of one (batch row, head); LANES lanes per
// row, lane u owns columns u*4 + 4*LANES*c + {0..3} (c < NCH) of RPL rows. Per
// row the op sequence is CAKE's lane-owns-rows body with the same lane width:
// one f32x2 FMA chain over the lane's columns, then xor-shuffle sums 1, 2(, 4).
// KNAME: nm4_gdp_recur (EXACT_GATES 0, CHAIN_FTZ 1), nm4_gdp_recur_exact
// (EXACT_GATES 1, CHAIN_FTZ 0) or nm4_gdp_recur_exact_ftz (EXACT_GATES 1, CHAIN_FTZ 1).
extern "C" __global__ void __launch_bounds__(THREADS) KNAME(
    const u16* __restrict__ q, const u16* __restrict__ k, const u16* __restrict__ v,
    const u16* __restrict__ a, const u16* __restrict__ b,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ state, const int* __restrict__ read_idx,
    const int* __restrict__ write_idx, const int* __restrict__ scatter,
    u16* __restrict__ out, int heads, long long pool_size, float scale, int use_scatter,
    long long sq_n, long long sq_t, long long sq_h,
    long long sk_n, long long sk_t, long long sk_j, long long sk_h,
    long long sv_n, long long sv_t, long long sv_j, long long sv_h,
    long long sa_n, long long sa_t, long long sa_h,
    long long sb_n, long long sb_t, long long sb_j, long long sb_h,
    long long ss_p, long long ss_h, long long ss_v,
    long long sc_n, long long sc_t,
    long long so_n, long long so_t, long long so_h) {
  __shared__ __align__(16) float sK[NVEC][DK];
  __shared__ __align__(16) float sQ[T_STEPS][DK];
  __shared__ float sV[NVEC][ROWS_PER_CTA];
  __shared__ float sBeta[NVEC];
  __shared__ float sAlpha[T_STEPS];
  __shared__ long long sSlot[T_STEPS];

  const int tid = threadIdx.x;
  const int n = blockIdx.x / heads;
  const int h = blockIdx.x - n * heads;
  const int row_base = blockIdx.y * ROWS_PER_CTA;
  const long long r = read_idx[n];
  if (r < 0 || r >= pool_size) return;
  const int g = tid / LANES, u = tid % LANES;
  const long long head_off = (long long)h * ss_h + (long long)(row_base + g * RPL) * ss_v + u * 4;

  float2 S[RPL][NPR];
  {
    const float* sp = state + r * ss_p + head_off;
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const float4 x = *reinterpret_cast<const float4*>(sp + i * ss_v + c * 4 * LANES);
        S[i][2 * c] = make_float2(x.x, x.y);
        S[i][2 * c + 1] = make_float2(x.z, x.w);
      }
  }

  // Every global load of the prologue is issued before any of them is used.
  const int warp = tid >> 5, lane = tid & 31;
  constexpr int NWARPS = THREADS / 32;
  constexpr int NV_ALL = NVEC + T_STEPS;
  constexpr int PER_WARP = (NV_ALL + NWARPS - 1) / NWARPS;
  constexpr int VPER = (NVEC * ROWS_PER_CTA + THREADS - 1) / THREADS;
  uint2 raw[PER_WARP];
#pragma unroll
  for (int p = 0; p < PER_WARP; ++p) {
    const int vec = warp + p * NWARPS;
    if (vec < NVEC) {
      const int t = vec / NHH, j = vec - t * NHH;
      raw[p] = *reinterpret_cast<const uint2*>(k + n * sk_n + t * sk_t + j * sk_j + h * sk_h + lane * 4);
    } else if (vec < NV_ALL) {
      raw[p] = *reinterpret_cast<const uint2*>(q + n * sq_n + (vec - NVEC) * sq_t + h * sq_h + lane * 4);
    }
  }
  u16 vraw[VPER];
#pragma unroll
  for (int p = 0; p < VPER; ++p) {
    const int idx = tid + p * THREADS;
    if (idx < NVEC * ROWS_PER_CTA) {
      const int vec = idx / ROWS_PER_CTA, rr = idx - vec * ROWS_PER_CTA;
      const int t = vec / NHH, j = vec - t * NHH;
      vraw[p] = v[n * sv_n + t * sv_t + j * sv_j + h * sv_h + row_base + rr];
    }
  }
  u16 braw = 0, araw = 0;
  int sraw = -1;
  float dtb = 0.0f, alog = 0.0f;
  if (tid < NVEC) {
    const int t = tid / NHH, j = tid - t * NHH;
    braw = b[n * sb_n + t * sb_t + j * sb_j + h * sb_h];
  }
  if (tid < T_STEPS) {
    araw = a[n * sa_n + tid * sa_t + h * sa_h];
    dtb = dt_bias[h];
    alog = A_log[h];
    if (use_scatter) sraw = scatter[n * sc_n + tid * sc_t];
  }
#pragma unroll
  for (int p = 0; p < PER_WARP; ++p) {
    const int vec = warp + p * NWARPS;
    if (vec < NV_ALL) {
      const float x0 = bf_lo(raw[p].x), x1 = bf_hi(raw[p].x), x2 = bf_lo(raw[p].y), x3 = bf_hi(raw[p].y);
      const float2 sq = ffma2(make_float2(x2, x3), make_float2(x2, x3),
                              ffma2(make_float2(x0, x1), make_float2(x0, x1), make_float2(0.0f, 0.0f)));
      float ss = sq.x + sq.y;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      float nrm = rsqrtf(ss + 1e-6f);
      float* dst;
      if (vec < NVEC) {
        dst = &sK[vec][lane * 4];
      } else {
        nrm = nrm * scale;
        dst = &sQ[vec - NVEC][lane * 4];
      }
      *reinterpret_cast<float4*>(dst) = make_float4(x0 * nrm, x1 * nrm, x2 * nrm, x3 * nrm);
    }
  }
#pragma unroll
  for (int p = 0; p < VPER; ++p) {
    const int idx = tid + p * THREADS;
    if (idx < NVEC * ROWS_PER_CTA) {
      const int vec = idx / ROWS_PER_CTA, rr = idx - vec * ROWS_PER_CTA;
      sV[vec][rr] = __uint_as_float((u32)vraw[p] << 16);
    }
  }
#if EXACT_GATES
  // IEEE-accurate gates (libdevice expf / log1pf, IEEE division; built
  // without --use_fast_math).
  if (tid < NVEC) sBeta[tid] = 1.0f / (1.0f + expf(-__uint_as_float((u32)braw << 16)));
  if (tid < T_STEPS) {
    const float x = __uint_as_float((u32)araw << 16) + dtb;
    float sp = x;
    if (x <= 20.0f) sp = log1pf(expf(x));
    sAlpha[tid] = expf((-expf(alog)) * sp);
    sSlot[tid] = (long long)sraw;
  }
#else
  if (tid < NVEC) sBeta[tid] = rcp_approx(1.0f + __expf(-__uint_as_float((u32)braw << 16)));
  if (tid < T_STEPS) {
    const float x = __uint_as_float((u32)araw << 16) + dtb;
    float sp = x;
    if (x <= 20.0f) sp = lg2_approx(1.0f + __expf(x)) * 0.6931472f;
    sAlpha[tid] = __expf((-__expf(alog)) * sp);
    sSlot[tid] = (long long)sraw;
  }
#endif
  __syncthreads();

#pragma unroll
  for (int t = 0; t < T_STEPS; ++t) {
    const float2 al = make_float2(sAlpha[t], sAlpha[t]);
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int c = 0; c < NPR; ++c) S[i][c] = fmul2(S[i][c], al);
#pragma unroll
    for (int j = 0; j < NHH; ++j) {
      const int vec = t * NHH + j;
      float2 kk[NPR];
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const float4 x = *reinterpret_cast<const float4*>(&sK[vec][u * 4 + 4 * LANES * c]);
        kk[2 * c] = make_float2(x.x, x.y);
        kk[2 * c + 1] = make_float2(x.z, x.w);
      }
      const float beta = sBeta[vec];
      float dot[RPL];
#pragma unroll
      for (int i = 0; i < RPL; ++i) {
        float2 a0 = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int c = 0; c < NPR; ++c) a0 = ffma2(S[i][c], kk[c], a0);
        dot[i] = a0.x + a0.y;
      }
#pragma unroll
      for (int off = 1; off < LANES; off <<= 1)
#pragma unroll
        for (int i = 0; i < RPL; ++i) dot[i] += __shfl_xor_sync(0xffffffffu, dot[i], off);
#pragma unroll
      for (int i = 0; i < RPL; ++i) {
        const float cf = (sV[vec][g * RPL + i] - dot[i]) * beta;
        const float2 cf2 = make_float2(cf, cf);
#pragma unroll
        for (int c = 0; c < NPR; ++c) S[i][c] = ffma2(kk[c], cf2, S[i][c]);
      }
    }
    const long long slot = sSlot[t];
    if (slot >= 0 && slot < pool_size) {
      float* dp = state + slot * ss_p + head_off;
#pragma unroll
      for (int i = 0; i < RPL; ++i)
#pragma unroll
        for (int c = 0; c < NCH; ++c)
          *reinterpret_cast<float4*>(dp + i * ss_v + c * 4 * LANES) =
              make_float4(S[i][2 * c].x, S[i][2 * c].y, S[i][2 * c + 1].x, S[i][2 * c + 1].y);
    }
    float2 qq[NPR];
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const float4 x = *reinterpret_cast<const float4*>(&sQ[t][u * 4 + 4 * LANES * c]);
      qq[2 * c] = make_float2(x.x, x.y);
      qq[2 * c + 1] = make_float2(x.z, x.w);
    }
    float o[RPL];
#pragma unroll
    for (int i = 0; i < RPL; ++i) {
      float2 a0 = make_float2(0.0f, 0.0f);
#pragma unroll
      for (int c = 0; c < NPR; ++c) a0 = ffma2(S[i][c], qq[c], a0);
      o[i] = a0.x + a0.y;
    }
#pragma unroll
    for (int off = 1; off < LANES; off <<= 1)
#pragma unroll
      for (int i = 0; i < RPL; ++i) o[i] += __shfl_xor_sync(0xffffffffu, o[i], off);
    if (u < RPL) {
      float ov = o[0];
#pragma unroll
      for (int i = 1; i < RPL; ++i) ov = (u == i) ? o[i] : ov;
      out[n * so_n + t * so_t + h * so_h + row_base + g * RPL + u] = f2bf(ov);
    }
  }
  if (!use_scatter) {
    const long long w = write_idx[n];
    if (w >= 0 && w < pool_size) {
      float* dp = state + w * ss_p + head_off;
#pragma unroll
      for (int i = 0; i < RPL; ++i)
#pragma unroll
        for (int c = 0; c < NCH; ++c)
          *reinterpret_cast<float4*>(dp + i * ss_v + c * 4 * LANES) =
              make_float4(S[i][2 * c].x, S[i][2 * c].y, S[i][2 * c + 1].x, S[i][2 * c + 1].y);
    }
  }
}
"""

def _h16_source(src: str) -> str:
    """The FP16-state build of ``src`` (``_CUDA_SRC`` itself is untouched, so
    the FP32 kernels compile from the same bytes as before).

    The FP32 chain, gates and output are the same code. The state loads widen
    FP16 -> FP32 (exact); every store rounds FP32 -> FP16: nearest even
    (``PHILOX_ROUNDS`` 0) or stochastically with ``cvt.rs.f16x2.f32`` and
    FlashInfer CAKE's FP16-pool random bits (gdp_state16.py): per state row
    and key column ``kc = u * 4 + 4 * LANES * d`` (``d < NCH / 2``) one
    Philox-4x32-R draw keyed by the layer's step seed, counter = the read
    slot's element offset of ``(row, kc)``; words 0 / 1 round columns
    ``kc .. kc + 3``, words 2 / 3 columns ``kc + 64 .. kc + 67``. The draws are
    made once per call, after the prologue's loads are issued, and kept in
    shared memory: the T snapshot stores of a call share them.
    """
    prelude = r"""
#define NDRAW (NCH / 2)
#define NNOISE (RPL * NDRAW * 4)
__device__ __forceinline__ float2 h2_to_f2(u32 x) {
  float lo, hi;
  asm("{\n\t.reg .b16 h_lo, h_hi;\n\tmov.b32 {h_lo, h_hi}, %2;\n\t"
      "cvt.f32.f16 %0, h_lo;\n\tcvt.f32.f16 %1, h_hi;\n\t}"
      : "=f"(lo), "=f"(hi) : "r"(x));
  return make_float2(lo, hi);
}
#if PHILOX_ROUNDS > 0
__device__ __forceinline__ u32 f2_to_h2(float2 x, u32 rbits) {
  u32 d;
  asm("cvt.rs.f16x2.f32 %0, %1, %2, %3;" : "=r"(d) : "f"(x.y), "f"(x.x), "r"(rbits));
  return d;
}
// Philox-4x32-R, counter (c0, c1, 0, 0), key (k0, k1); the words are masked
// to the bits cvt.rs.f16x2 reads (CAKE's 0x1FFF1FFF).
__device__ __forceinline__ void philox4(u32 c0, u32 c1, u32 k0, u32 k1, u32* w) {
  u32 x0 = c0, x1 = c1, x2 = 0u, x3 = 0u;
#pragma unroll
  for (int rr = 0; rr < PHILOX_ROUNDS; ++rr) {
    const u64 p0 = (u64)x0 * 3528531795ull;
    const u64 p1 = (u64)x2 * 3449720151ull;
    const u32 n0 = (u32)(p1 >> 32) ^ x1 ^ k0;
    const u32 n2 = (u32)(p0 >> 32) ^ x3 ^ k1;
    x1 = (u32)p1;
    x3 = (u32)p0;
    x0 = n0;
    x2 = n2;
    k0 += 2654435769u;
    k1 += 3144134277u;
  }
  w[0] = x0 & 0x1FFF1FFFu;
  w[1] = x1 & 0x1FFF1FFFu;
  w[2] = x2 & 0x1FFF1FFFu;
  w[3] = x3 & 0x1FFF1FFFu;
}
#define NOISE_AT(i, c, e) sNoise[((i) * NDRAW + ((c) % NDRAW)) * 4 + ((c) < NDRAW ? 0 : 2) + (e)][tid]
#else
__device__ __forceinline__ u32 f2_to_h2(float2 x, u32) {
  u32 d;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(x.y), "f"(x.x));
  return d;
}
#define NOISE_AT(i, c, e) 0u
#endif
#define STORE_STATE(DP)                                                       \
  _Pragma("unroll") for (int i = 0; i < RPL; ++i)                             \
    _Pragma("unroll") for (int c = 0; c < NCH; ++c) {                         \
      uint2 hv;                                                               \
      hv.x = f2_to_h2(S[i][2 * c], NOISE_AT(i, c, 0));                        \
      hv.y = f2_to_h2(S[i][2 * c + 1], NOISE_AT(i, c, 1));                    \
      *reinterpret_cast<uint2*>((DP) + i * ss_v + c * 4 * LANES) = hv;        \
    }

"""
    load_old = """    const float* sp = state + r * ss_p + head_off;
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const float4 x = *reinterpret_cast<const float4*>(sp + i * ss_v + c * 4 * LANES);
        S[i][2 * c] = make_float2(x.x, x.y);
        S[i][2 * c + 1] = make_float2(x.z, x.w);
      }
"""
    load_new = """    const u16* sp = state + r * ss_p + head_off;
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const uint2 x = *reinterpret_cast<const uint2*>(sp + i * ss_v + c * 4 * LANES);
        S[i][2 * c] = h2_to_f2(x.x);
        S[i][2 * c + 1] = h2_to_f2(x.y);
      }
"""
    noise_anchor = """    if (use_scatter) sraw = scatter[n * sc_n + tid * sc_t];
  }
"""
    noise_new = noise_anchor + """#if PHILOX_ROUNDS > 0
  {
    const unsigned long long sv = (unsigned long long)rand_seed[0];
    const u32 k0 = (u32)sv, k1 = (u32)(sv >> 32);
    const long long nbase = r * ss_p + head_off;
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int d = 0; d < NDRAW; ++d) {
        const unsigned long long o = (unsigned long long)(nbase + i * ss_v + d * 4 * LANES);
        u32 w[4];
        philox4((u32)o, (u32)(o >> 32), k0, k1, w);
#pragma unroll
        for (int e = 0; e < 4; ++e) sNoise[(i * NDRAW + d) * 4 + e][tid] = w[e];
      }
  }
#endif
"""
    store_old = """#pragma unroll
      for (int i = 0; i < RPL; ++i)
#pragma unroll
        for (int c = 0; c < NCH; ++c)
          *reinterpret_cast<float4*>(dp + i * ss_v + c * 4 * LANES) =
              make_float4(S[i][2 * c].x, S[i][2 * c].y, S[i][2 * c + 1].x, S[i][2 * c + 1].y);
"""
    edits = (
        ("// One CTA = ROWS_PER_CTA state rows", prelude + "// One CTA = ROWS_PER_CTA state rows", 1),
        ("    float* __restrict__ state, const int* __restrict__ read_idx,",
         "    u16* __restrict__ state, const int* __restrict__ read_idx,", 1),
        ("    long long so_n, long long so_t, long long so_h) {",
         "    long long so_n, long long so_t, long long so_h,\n"
         "    const long long* __restrict__ rand_seed) {", 1),
        ("  __shared__ long long sSlot[T_STEPS];",
         "  __shared__ long long sSlot[T_STEPS];\n#if PHILOX_ROUNDS > 0\n"
         "  __shared__ u32 sNoise[NNOISE][THREADS];\n#endif", 1),
        (load_old, load_new, 1),
        (noise_anchor, noise_new, 1),
        (store_old, "      STORE_STATE(dp);\n", 2),
        ("      float* dp = state + slot * ss_p + head_off;",
         "      u16* dp = state + slot * ss_p + head_off;", 1),
        ("      float* dp = state + w * ss_p + head_off;",
         "      u16* dp = state + w * ss_p + head_off;", 1),
    )
    for old, new, count in edits:
        assert src.count(old) == count, (old[:60], src.count(old))
        src = src.replace(old, new)
    return src


_CUDA_SRC_H16 = _h16_source(_CUDA_SRC)

_CUDA_FUNCS: dict[tuple, object] = {}


def kernel_name(exact: bool, ftz: bool | None = None, state16: bool = False) -> str:
    ftz = (not exact) if ftz is None else ftz
    suffix = "_h16" if state16 else ""
    if not exact:
        assert ftz, "the fast-math port keeps its FTZ chain"
        return "nm4_gdp_recur" + suffix
    return ("nm4_gdp_recur_exact_ftz" if ftz else "nm4_gdp_recur_exact") + suffix


def _cuda_func(device: torch.device, T: int, rows: int, rpl: int, lanes: int,
               exact: bool = True, ftz: bool | None = None,
               state16: bool = False, rounds: int = 0):
    ftz = (not exact) if ftz is None else ftz
    assert state16 or rounds == 0
    key = (device.index, T, rows, rpl, lanes, exact, ftz)
    if state16:
        key += (state16, rounds)
    fn = _CUDA_FUNCS.get(key)
    if fn is not None:
        return fn
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    major, minor = torch.cuda.get_device_capability(device)
    arch = f"sm_{major}{minor}" + ("a" if major >= 9 else "")
    name = kernel_name(exact, ftz, state16)
    # exact: NVRTC defaults (no fast math: --ftz=false --prec-div=true
    # --prec-sqrt=true; --fmad=true as with fast math).
    opts = [f"--gpu-architecture={arch}", "-std=c++17",
            f"-DT_STEPS={T}", f"-DROWS_PER_CTA={rows}", f"-DRPL={rpl}", f"-DLANES={lanes}",
            f"-DEXACT_GATES={int(exact)}", f"-DCHAIN_FTZ={int(ftz)}", f"-DKNAME={name}"]
    if state16:
        opts.append(f"-DPHILOX_ROUNDS={rounds}")
    if not exact:
        opts.insert(1, "--use_fast_math")
    src = _CUDA_SRC_H16 if state16 else _CUDA_SRC
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"nm4_gdp_recur.cu", 0, [], [])
    assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
    (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), [o.encode() for o in opts])
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        _, size = nvrtc.nvrtcGetProgramLogSize(prog)
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(f"nm4_gdp_recur NVRTC compile failed ({opts}):\n{log.decode()}")
    _, size = nvrtc.nvrtcGetCUBINSize(prog)
    cubin = b" " * size
    (err,) = nvrtc.nvrtcGetCUBIN(prog, cubin)
    assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
    nvrtc.nvrtcDestroyProgram(prog)
    with torch.cuda.device(device):
        torch.cuda.init()
        err, module = cu.cuModuleLoadData(cubin)
        assert err == cu.CUresult.CUDA_SUCCESS, err
        err, fn = cu.cuModuleGetFunction(module, name.encode())
        assert err == cu.CUresult.CUDA_SUCCESS, err
    _CUDA_FUNCS[key] = (fn, module)
    return _CUDA_FUNCS[key]


# VLLM_NM4_GDP_RECUR base mode -> (exact gates, FTZ state chain): cuda = exact
# gates + IEEE FP32 chain; cudaftz = exact gates + CAKE's FTZ chain and
# cudafast = the fast-math port (both references only).
_CUDA_MODES = {
    "cuda": (True, False),
    "check": (True, False),
    "cudaftz": (True, True),
    "cudafast": (False, True),
}


def cake_lanes(num_tokens: int) -> int:
    """Lanes per state row of the CAKE program the shipped call runs (static
    T = 1 / 4 / 8 programs: 8; the runtime-T program: 4), so that the CUDA
    kernel sums every dot product in CAKE's order (bitwise equal results)."""
    return 8 if num_tokens in (1, 4, 8) else 4


def precompile(mode: str, num_tokens: int, device: torch.device,
               state16: bool = False, rounds: int = 0) -> None:
    """Build the CUDA programs ``mode`` can launch for ``num_tokens`` ahead of
    use (module loading is not allowed while a CUDA graph is captured).
    ``state16``: the FP16-state programs (``rounds`` Philox rounds of the
    stochastic rounding, 0 = nearest even)."""
    base, _, cfg = mode.partition(":")
    if base not in _CUDA_MODES or num_tokens < 1:
        return
    if cfg:
        config = tuple(int(x) for x in cfg.split(":"))
        configs = {config if len(config) == 3 else (*config, cake_lanes(num_tokens))}
    else:
        configs = {default_cuda_config(b, 1, num_tokens) for b in (1, 32, 320, 4096)}
    for rows, rpl, lanes in configs:
        _cuda_func(device, num_tokens, rows, rpl, lanes, *_CUDA_MODES[base],
                   state16=state16, rounds=rounds)


def default_cuda_config(batch: int, heads: int, num_tokens: int) -> tuple[int, int, int]:
    """(state rows per CTA, rows per lane, lanes per row) per problem size
    (GB300 sweep, internal notes)."""
    state_heads = batch * heads
    lanes = cake_lanes(num_tokens)
    if lanes == 4:
        if state_heads <= 64:
            return 16, 1, 4
        if state_heads <= 640:
            return 32, 2, 4
        return 64, 2, 4
    if state_heads <= 16:
        return 16, 1, 8
    if state_heads <= 64:
        return 32, 1, 8
    if state_heads <= 640:
        return 16, 2, 8
    return 64, 4, 8


def gdp_recur_mtp_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    scale: float | None = None,
    output: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    output_state_indices: torch.Tensor | None = None,
    config: tuple[int, ...] | None = None,
    disable_state_update: bool | None = False,
    use_qk_l2norm: bool = True,
    exact_gates: bool = True,
    chain_ftz: bool | None = None,
    rand_seed: torch.Tensor | None = None,
    philox_rounds: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The CUDA (NVRTC) build of :func:`gdp_recur_mtp`, same semantics.
    ``exact_gates=False``: the fast-math port (``cudafast``); ``chain_ftz``
    (default: not ``exact_gates``): the state chain's f32x2 FMAs flush
    denormals (``cudaftz`` with exact gates). An FP16 state pool (FP16 GDP
    state) is widened on load and rounded at every store: to nearest even, or
    with ``rand_seed`` (a one-element int64 tensor) and ``philox_rounds``
    stochastically, on FlashInfer CAKE's FP16-pool contract
    (``cake_gated_delta_product_mtp(..., rand_seed=, philox_rounds=)``)."""
    import ctypes

    from cuda.bindings import driver as cu

    assert use_qk_l2norm and not disable_state_update, "NM4 calls only"
    B, T, H, DK = q.shape
    NH = k.shape[2]
    assert NH == 3 and DK == HEAD_K and v.shape[-1] == HEAD_V and k.shape[-1] == HEAD_K
    assert q.dtype == torch.bfloat16 and k.dtype == v.dtype == a.dtype == b.dtype == q.dtype
    state16 = initial_state.dtype == torch.float16
    assert state16 or initial_state.dtype == torch.float32
    assert initial_state.stride(-1) == 1
    rounds = 0
    if rand_seed is not None:
        assert state16, "rand_seed selects the stochastic rounding of an FP16 state"
        assert rand_seed.dtype == torch.int64 and rand_seed.numel() == 1
        assert rand_seed.device == initial_state.device
        rounds = int(philox_rounds) or 10
        assert 5 <= rounds <= 16, rounds
    assert A_log.dtype == dt_bias.dtype == torch.float32
    assert all(x % 4 == 0 for x in initial_state.stride()[:3])
    assert initial_state.data_ptr() % 16 == 0
    for t in (q, k):
        assert t.stride(-1) == 1 and t.data_ptr() % 8 == 0
        assert all(x % 4 == 0 for x in t.stride()[:-1])
    assert v.stride(-1) == 1
    if output is None:
        output = torch.zeros((B, T, H, HEAD_V), dtype=q.dtype, device=q.device)
    assert output.dtype == torch.bfloat16 and output.stride(-1) == 1
    if B == 0 or T == 0:
        return output, initial_state
    scale = HEAD_K**-0.5 if scale is None else float(scale)
    scatter = ssm_state_indices is not None
    read = initial_state_indices
    assert read.dtype == torch.int32
    write = read if output_state_indices is None else output_state_indices
    sc = ssm_state_indices if scatter else read.view(B, 1)
    assert write.dtype == torch.int32 and sc.dtype == torch.int32
    if config is None:
        config = default_cuda_config(B, H, T)
    elif len(config) == 2:
        config = (*config, cake_lanes(T))
    rows, rpl, lanes = config
    threads = rows // rpl * lanes
    assert lanes in (4, 8) and HEAD_V % rows == 0 and rows % rpl == 0 and rpl <= lanes
    assert threads % 32 == 0 and 3 * T <= threads <= 1024, (config, T)
    fn, _ = _cuda_func(q.device, T, rows, rpl, lanes, exact_gates, chain_ftz,
                       state16=state16, rounds=rounds)
    P = ctypes.c_void_p
    L = ctypes.c_longlong
    vals = (
        q.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(), b.data_ptr(),
        A_log.data_ptr(), dt_bias.data_ptr(), initial_state.data_ptr(), read.data_ptr(),
        write.data_ptr(), sc.data_ptr(), output.data_ptr(),
        H, initial_state.size(0), scale, int(scatter),
        *q.stride()[:3], *k.stride()[:4], *v.stride()[:4], *a.stride()[:3], *b.stride()[:4],
        *initial_state.stride()[:3], *sc.stride()[:2], *output.stride()[:3],
    )
    types = (P,) * 12 + (ctypes.c_int, L, ctypes.c_float, ctypes.c_int) + (L,) * 26
    if state16:
        vals += (0 if rand_seed is None else rand_seed.data_ptr(),)
        types += (P,)
    stream = cu.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    (err,) = cu.cuLaunchKernel(
        fn, B * H, HEAD_V // rows, 1, threads, 1, 1, 0, stream, (vals, types), 0
    )
    assert err == cu.CUresult.CUDA_SUCCESS, err
    return output, initial_state


def spec_kernel(mode: str, check_out: str = ""):
    """The MTP-verify kernel for ``VLLM_NM4_GDP_RECUR=mode``: ``cuda`` (or
    ``cuda:<rows per CTA>:<rows per lane>``; exact gates, IEEE FP32 chain),
    ``cudaftz`` (exact gates, FTZ chain) and ``cudafast`` (the fast-math port;
    references only), ``triton`` (or ``triton:<BV>:<warps>``),
    ``check`` (``cuda`` plus the CAKE comparison); called with the CAKE call's
    keywords."""
    import functools

    base, _, cfg = mode.partition(":")
    config = tuple(int(x) for x in cfg.split(":")) if cfg else None
    if base in _CUDA_MODES:
        exact, ftz = _CUDA_MODES[base]
        fn = functools.partial(
            gdp_recur_mtp_cuda, config=config, exact_gates=exact, chain_ftz=ftz
        )
    elif base == "triton":
        fn = functools.partial(gdp_recur_mtp, config=config)
    else:
        raise ValueError(f"VLLM_NM4_GDP_RECUR: unknown mode {mode!r}")
    if base != "check":
        return fn
    return functools.partial(_checked, fn, check_out)


_check_calls = [0]


def _checked(fn, check_out, **kw):
    """Triton kernel, then (eager steps only) the CAKE kernel on a private pool
    of the read states; appends the output / snapshot differences as JSON."""
    import json
    import os

    if torch.cuda.is_current_stream_capturing() or not check_out:
        return fn(**kw)
    from flashinfer.cake_gdp import cake_gated_delta_product_mtp

    pool = kw["initial_state"]
    read = kw["initial_state_indices"].long()
    slots = kw.get("ssm_state_indices")
    B, T = kw["q"].shape[:2]
    valid = read >= 0
    priv = torch.zeros((B + B * T, *pool.shape[1:]), dtype=pool.dtype, device=pool.device)
    priv[:B][valid] = pool[read[valid]]
    p_read = torch.arange(B, device=pool.device, dtype=torch.int32).masked_fill(~valid, -1)
    p_slots = (B + torch.arange(B * T, device=pool.device, dtype=torch.int32)).view(B, T)
    if slots is not None:
        p_slots = p_slots.masked_fill(slots < 0, -1)
    ref_out = torch.zeros((B, T, *kw["v"].shape[3:]), dtype=torch.bfloat16, device=pool.device)
    ckw = dict(kw)
    ckw.update(initial_state=priv, initial_state_indices=p_read, output=ref_out,
               ssm_state_indices=p_slots if slots is not None else None)
    cake_gated_delta_product_mtp(**ckw)
    out, _ = fn(**kw)
    o = out.view(B, T, -1).float()[valid]
    r = ref_out.view(B, T, -1).float()[valid]
    rec = dict(call=_check_calls[0], B=B, T=T, rows=int(valid.sum()),
               out_bitwise=bool(torch.equal(o, r)),
               out_max=float((o - r).abs().max()) if o.numel() else 0.0,
               out_mean=float((o - r).abs().mean()) if o.numel() else 0.0,
               out_ref_max=float(r.abs().max()) if r.numel() else 0.0,
               out_ref_mean=float(r.abs().mean()) if r.numel() else 0.0)
    if slots is not None:
        m = slots >= 0
        s_new = pool[slots[m].long()]
        s_ref = priv[p_slots[m].long()]
        d = (s_new - s_ref).abs()
        rec.update(state_bitwise=bool(torch.equal(s_new, s_ref)),
                   state_max=float(d.max()) if d.numel() else 0.0,
                   state_mean=float(d.mean()) if d.numel() else 0.0,
                   state_ref_max=float(s_ref.abs().max()) if d.numel() else 0.0,
                   state_ref_mean=float(s_ref.abs().mean()) if d.numel() else 0.0)
    _check_calls[0] += 1
    with open(f"{check_out}.{os.getpid()}.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return out, pool
