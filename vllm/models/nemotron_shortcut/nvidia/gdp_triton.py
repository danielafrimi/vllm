# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gluon GDP MTP: a Triton kernel for the Gated
DeltaProduct decode / MTP-verify step, a drop-in for
``flashinfer.cake_gdp.cake_gated_delta_product_mtp`` as the Nemotron4 GDP spec
branch calls it (per-token scatter slots, state updates on, L2-normalised q/k).

Same math as CAKE's documented semantics, per batch row b and head h:

    S = pool[read[b], h]                                  # [V=64, K=128] fp32
    for t in range(T):
        S *= exp(-exp(A_log[h]) * softplus(a[b,t,h] + dt_bias[h]))   # threshold 20
        for j in range(3):                                # Householder sub-steps
            kq = l2norm(k[b,t,j,h]);  beta = sigmoid(b[b,t,j,h])
            S += (beta * (v[b,t,j,h] - S @ kq)) outer kq
        out[b,t,h] = scale * S @ l2norm(q[b,t,h])
        if scat[b,t] >= 0: pool[scat[b,t], h] = S
    l2norm(x) = x * rsqrt(sum(x^2) + 1e-6);  a negative read slot skips the row
    (no output store, no state write).

The rows of S (the V axis) never interact, so the grid is (B, HV, V / VB): each
program keeps VB rows of the state in registers. That gives a C=1 step
(B=1, HV=5) 64 / VB times more programs than one per (b, h), and any T runs
without padding. Inputs are read through their strides (q / k / v straight
from the conv output). Token t+1's inputs are loaded and normalised before
token t's state store, so the loads are not ordered behind the store.

NOT bit-identical to CAKE (different reduction order, BF16 output rounding of a
different FP32 value): disclosed, GSM8K-gated.
"""

import functools

import torch

from vllm.triton_utils import tl, triton

LAST_COMPILED = None  # the last launch's compiled kernel (tests read n_regs / n_spills)
_FAST_LAUNCH: dict = {}  # call signature -> (kernel, grid, stride / scale args, kwargs)


@triton.jit
def _softplus(x):
    return tl.where(x <= 20.0, tl.log(tl.exp(x) + 1.0), x)


@triton.jit
def _l2n(x, mult):
    return x * (tl.rsqrt(tl.sum(x * x, axis=1, keep_dims=True) + 1e-6) * mult)


@triton.jit
def _tok(
    k_base,
    v_base,
    a_base,
    b_base,
    q_base,
    t,
    s_kt,
    s_kj,
    s_vt,
    s_vj,
    s_at,
    s_bt,
    s_bj,
    s_qt,
    offs_k2,
    offs_v,
    neg_A,
    dtb,
    scale,
):
    """Token t's inputs: decay, three (kq [1,K], v [VB], beta), qn [1,K]."""
    kp = k_base + t * s_kt + offs_k2
    k0 = _l2n(tl.load(kp).to(tl.float32), 1.0)
    k1 = _l2n(tl.load(kp + s_kj).to(tl.float32), 1.0)
    k2 = _l2n(tl.load(kp + 2 * s_kj).to(tl.float32), 1.0)
    vp = v_base + t * s_vt + offs_v
    v0 = tl.load(vp).to(tl.float32)
    v1 = tl.load(vp + s_vj).to(tl.float32)
    v2 = tl.load(vp + 2 * s_vj).to(tl.float32)
    bp = b_base + t * s_bt
    be0 = tl.sigmoid(tl.load(bp).to(tl.float32))
    be1 = tl.sigmoid(tl.load(bp + s_bj).to(tl.float32))
    be2 = tl.sigmoid(tl.load(bp + 2 * s_bj).to(tl.float32))
    a_t = tl.load(a_base + t * s_at).to(tl.float32)
    alpha = tl.exp(neg_A * _softplus(a_t + dtb))
    qn = _l2n(tl.load(q_base + t * s_qt + offs_k2).to(tl.float32), scale)
    return alpha, k0, k1, k2, v0, v1, v2, be0, be1, be2, qn


@triton.jit
def _gdp_mtp_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_ptr,
    read_ptr,
    scat_ptr,
    out_ptr,
    s_qb,
    s_qt,
    s_qh,
    s_kb,
    s_kt,
    s_kj,
    s_kh,
    s_vb,
    s_vt,
    s_vj,
    s_vh,
    s_ab,
    s_at,
    s_ah,
    s_bb,
    s_bt,
    s_bj,
    s_bh,
    s_sp,
    s_sh,
    s_sv,
    s_ib,
    s_it,
    s_ob,
    s_otok,
    s_oh,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    VB: tl.constexpr,
):
    ib = tl.program_id(0)
    ih = tl.program_id(1)
    iv = tl.program_id(2)
    slot = tl.load(read_ptr + ib)
    if slot >= 0:
        ib64 = ib.to(tl.int64)
        offs_k2 = tl.arange(0, K)[None, :]
        offs_v = iv * VB + tl.arange(0, VB)
        st_off = ih * s_sh + offs_v[:, None] * s_sv + offs_k2
        S = tl.load(state_ptr + slot.to(tl.int64) * s_sp + st_off)
        neg_A = -tl.exp(tl.load(A_log_ptr + ih))
        dtb = tl.load(dt_bias_ptr + ih)
        q_base = q_ptr + ib64 * s_qb + ih * s_qh
        k_base = k_ptr + ib64 * s_kb + ih * s_kh
        v_base = v_ptr + ib64 * s_vb + ih * s_vh
        a_base = a_ptr + ib64 * s_ab + ih * s_ah
        b_base = b_ptr + ib64 * s_bb + ih * s_bh
        o_base = out_ptr + ib64 * s_ob + ih * s_oh + offs_v
        alpha, k0, k1, k2, v0, v1, v2, be0, be1, be2, qn = _tok(
            k_base,
            v_base,
            a_base,
            b_base,
            q_base,
            0,
            s_kt,
            s_kj,
            s_vt,
            s_vj,
            s_at,
            s_bt,
            s_bj,
            s_qt,
            offs_k2,
            offs_v,
            neg_A,
            dtb,
            scale,
        )
        for t in tl.static_range(T):
            # Token t+1's inputs (token T-1's again on the last step): issued
            # ahead of this token's chain and state store.
            n_alpha, n_k0, n_k1, n_k2, n_v0, n_v1, n_v2, n_be0, n_be1, n_be2, n_qn = (
                _tok(
                    k_base,
                    v_base,
                    a_base,
                    b_base,
                    q_base,
                    t + 1 - (t + 1) // T,
                    s_kt,
                    s_kj,
                    s_vt,
                    s_vj,
                    s_at,
                    s_bt,
                    s_bj,
                    s_qt,
                    offs_k2,
                    offs_v,
                    neg_A,
                    dtb,
                    scale,
                )
            )
            S = S * alpha
            S += (be0 * (v0 - tl.sum(S * k0, axis=1)))[:, None] * k0
            S += (be1 * (v1 - tl.sum(S * k1, axis=1)))[:, None] * k1
            S += (be2 * (v2 - tl.sum(S * k2, axis=1)))[:, None] * k2
            o = tl.sum(S * qn, axis=1)
            tl.store(o_base + t * s_otok, o.to(out_ptr.dtype.element_ty))
            dst = tl.load(scat_ptr + ib64 * s_ib + t * s_it)
            tl.store(
                state_ptr + tl.maximum(dst, 0).to(tl.int64) * s_sp + st_off,
                S,
                mask=(offs_v[:, None] >= 0) & (dst >= 0),
            )
            alpha, k0, k1, k2, v0, v1, v2, be0, be1, be2, qn = (
                n_alpha,
                n_k0,
                n_k1,
                n_k2,
                n_v0,
                n_v1,
                n_v2,
                n_be0,
                n_be1,
                n_be2,
                n_qn,
            )


glbw = None  # Blackwell packed-FP32 ops (gluon4p), when this Triton has them

# Gluon variant: the same algorithm with an explicit register layout. Plain Triton
# puts the 32 lanes of a warp along K, so every row's dot product needs five
# shuffle levels of its own (shuffle-bound at point A). Here TR rows sit on the
# lanes of a warp and 32 / TR lanes along K, each lane holding K * TR / 32
# elements of its row in chunks of 4: a dot product is in-thread FMAs plus
# log2(32 / TR) shuffle levels that serve the warp's TR rows at once.
try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl

    try:
        from triton.experimental.gluon.language.nvidia import (  # type: ignore[no-redef]
            blackwell as glbw,
        )
    except Exception:  # noqa: BLE001
        glbw = None

    @gluon.jit
    def _gl_l2n(x, mult):
        n = gl.sum(x * x, axis=1)
        return x * gl.expand_dims(gl.rsqrt(n + 1e-6) * mult, 1)

    @gluon.jit
    def _gl_sigmoid(x):
        return 1.0 / (1.0 + gl.exp(-x))

    @gluon.jit
    def _gl_prep1(
        rk0, rk1, rk2, rqq, rv0, rv1, rv2, rb0, rb1, rb2, ra, neg_A, dtb, scale
    ):
        x = ra.to(gl.float32) + dtb
        sp = gl.where(x <= 20.0, gl.log(gl.exp(x) + 1.0), x)
        return (
            gl.exp(neg_A * sp),
            _gl_l2n(rk0.to(gl.float32), 1.0),
            _gl_l2n(rk1.to(gl.float32), 1.0),
            _gl_l2n(rk2.to(gl.float32), 1.0),
            rv0.to(gl.float32),
            rv1.to(gl.float32),
            rv2.to(gl.float32),
            _gl_sigmoid(rb0.to(gl.float32)),
            _gl_sigmoid(rb1.to(gl.float32)),
            _gl_sigmoid(rb2.to(gl.float32)),
            _gl_l2n(rqq.to(gl.float32), scale),
        )

    @gluon.jit
    def _gdp_mtp_gluon_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        a_ptr,
        b_ptr,
        A_log_ptr,
        dt_bias_ptr,
        state_ptr,
        read_ptr,
        scat_ptr,
        out_ptr,
        s_qb,
        s_qt,
        s_qh,
        s_kb,
        s_kt,
        s_kj,
        s_kh,
        s_vb,
        s_vt,
        s_vj,
        s_vh,
        s_ab,
        s_at,
        s_ah,
        s_bb,
        s_bt,
        s_bj,
        s_bh,
        s_sp,
        s_sh,
        s_sv,
        s_ib,
        s_it,
        s_ob,
        s_otok,
        s_oh,
        scale,
        T: gl.constexpr,
        K: gl.constexpr,
        VB: gl.constexpr,
        TR: gl.constexpr,
        W: gl.constexpr,
    ):
        L: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 4],
            threads_per_warp=[TR, 32 // TR],
            warps_per_cta=[W, 1],
            order=[1, 0],
        )
        LV: gl.constexpr = gl.SliceLayout(1, L)
        LK: gl.constexpr = gl.SliceLayout(0, L)
        ib = gl.program_id(0)
        ih = gl.program_id(1)
        iv = gl.program_id(2)
        slot = gl.load(read_ptr + ib)
        if slot >= 0:
            ib64 = ib.to(gl.int64)
            offs_k2 = gl.expand_dims(gl.arange(0, K, layout=LK), 0)
            offs_v = iv * VB + gl.arange(0, VB, layout=LV)
            st_off = ih * s_sh + gl.expand_dims(offs_v, 1) * s_sv + offs_k2
            S = gl.load(state_ptr + slot.to(gl.int64) * s_sp + st_off)
            neg_A = -gl.exp(gl.load(A_log_ptr + ih))
            dtb = gl.load(dt_bias_ptr + ih)
            q_base = q_ptr + ib64 * s_qb + ih * s_qh
            k_base = k_ptr + ib64 * s_kb + ih * s_kh
            v_base = v_ptr + ib64 * s_vb + ih * s_vh
            a_base = a_ptr + ib64 * s_ab + ih * s_ah
            b_base = b_ptr + ib64 * s_bb + ih * s_bh
            o_base = out_ptr + ib64 * s_ob + ih * s_oh + offs_v
            rk0, rk1, rk2, rqq, rv0, rv1, rv2, rb0, rb1, rb2, ra = _gl2_ld(
                k_base,
                v_base,
                a_base,
                b_base,
                q_base,
                0,
                s_kt,
                s_kj,
                s_vt,
                s_vj,
                s_at,
                s_bt,
                s_bj,
                s_qt,
                offs_k2,
                offs_v,
            )
            alpha, k0, k1, k2, v0, v1, v2, be0, be1, be2, qn = _gl_prep1(
                rk0, rk1, rk2, rqq, rv0, rv1, rv2, rb0, rb1, rb2, ra, neg_A, dtb, scale
            )
            for t in gl.static_range(T):
                # token t+1's loads go out first; their first use is after token t
                rk0, rk1, rk2, rqq, rv0, rv1, rv2, rb0, rb1, rb2, ra = _gl2_ld(
                    k_base,
                    v_base,
                    a_base,
                    b_base,
                    q_base,
                    t + 1 - (t + 1) // T,
                    s_kt,
                    s_kj,
                    s_vt,
                    s_vj,
                    s_at,
                    s_bt,
                    s_bj,
                    s_qt,
                    offs_k2,
                    offs_v,
                )
                dst = gl.load(scat_ptr + ib64 * s_ib + t * s_it)
                S = S * alpha
                S += gl.expand_dims(be0 * (v0 - gl.sum(S * k0, axis=1)), 1) * k0
                S += gl.expand_dims(be1 * (v1 - gl.sum(S * k1, axis=1)), 1) * k1
                S += gl.expand_dims(be2 * (v2 - gl.sum(S * k2, axis=1)), 1) * k2
                o = gl.sum(S * qn, axis=1)
                gl.store(o_base + t * s_otok, o.to(out_ptr.dtype.element_ty))
                keep = (gl.expand_dims(offs_v, 1) >= 0) & (offs_k2 >= 0) & (dst >= 0)
                gl.store(
                    state_ptr + gl.maximum(dst, 0).to(gl.int64) * s_sp + st_off,
                    S,
                    mask=keep,
                )
                alpha, k0, k1, k2, v0, v1, v2, be0, be1, be2, qn = _gl_prep1(
                    rk0,
                    rk1,
                    rk2,
                    rqq,
                    rv0,
                    rv1,
                    rv2,
                    rb0,
                    rb1,
                    rb2,
                    ra,
                    neg_A,
                    dtb,
                    scale,
                )

    # gluon2: the same recurrence regrouped per token so its dot products are
    # independent. With raw k_j, q, r_x = rsqrt(|x|^2 + 1e-6) and S the state
    # before the token's decay a:
    #   d_j = S k_j, d_q = S q                         (one pass, 4 dots)
    #   u_1 = a r_1 d_1                      c_j = beta_j (v_j - u_j)
    #   u_2 = a r_2 d_2 + c_1 G_12           G_ij = r_i r_j (k_i . k_j)
    #   u_3 = a r_3 d_3 + c_1 G_13 + c_2 G_23
    #   out = scale r_q (a d_q + sum_j c_j r_j (k_j . q))
    #   S  <- a S + sum_j (c_j r_j) k_j^T                (one pass)
    # which is the sequential Householder form expanded exactly (different
    # rounding). No branch: a negative read slot masks the state load and every
    # store. The T scatter slots are loaded up front.
    @gluon.jit
    def _gl2_dot(x, y):
        return gl.sum(x * y, axis=1)

    @gluon.jit
    def _gl2_ld(
        k_base,
        v_base,
        a_base,
        b_base,
        q_base,
        t,
        s_kt,
        s_kj,
        s_vt,
        s_vj,
        s_at,
        s_bt,
        s_bj,
        s_qt,
        offs_k2,
        offs_v,
    ):
        """Token t's raw inputs: loads only (their first use comes later)."""
        kp = k_base + t * s_kt + offs_k2
        vp = v_base + t * s_vt + offs_v
        bp = b_base + t * s_bt
        return (
            gl.load(kp),
            gl.load(kp + s_kj),
            gl.load(kp + 2 * s_kj),
            gl.load(q_base + t * s_qt + offs_k2),
            gl.load(vp),
            gl.load(vp + s_vj),
            gl.load(vp + 2 * s_vj),
            gl.load(bp),
            gl.load(bp + s_bj),
            gl.load(bp + 2 * s_bj),
            gl.load(a_base + t * s_at),
        )

    @gluon.jit
    def _gl2_prep(rk0, rk1, rk2, rqq, rv0, rv1, rv2, rb0, rb1, rb2, ra, neg_A, dtb):
        k0 = rk0.to(gl.float32)
        k1 = rk1.to(gl.float32)
        k2 = rk2.to(gl.float32)
        qq = rqq.to(gl.float32)
        x = ra.to(gl.float32) + dtb
        sp = gl.where(x <= 20.0, gl.log(gl.exp(x) + 1.0), x)
        alpha = gl.exp(neg_A * sp)
        r0 = gl.rsqrt(_gl2_dot(k0, k0) + 1e-6)
        r1 = gl.rsqrt(_gl2_dot(k1, k1) + 1e-6)
        r2 = gl.rsqrt(_gl2_dot(k2, k2) + 1e-6)
        rq = gl.rsqrt(_gl2_dot(qq, qq) + 1e-6)
        g01 = _gl2_dot(k0, k1) * (r0 * r1)
        g02 = _gl2_dot(k0, k2) * (r0 * r2)
        g12 = _gl2_dot(k1, k2) * (r1 * r2)
        h0 = _gl2_dot(k0, qq) * r0
        h1 = _gl2_dot(k1, qq) * r1
        h2 = _gl2_dot(k2, qq) * r2
        return (
            alpha,
            k0,
            k1,
            k2,
            qq,
            rv0.to(gl.float32),
            rv1.to(gl.float32),
            rv2.to(gl.float32),
            _gl_sigmoid(rb0.to(gl.float32)),
            _gl_sigmoid(rb1.to(gl.float32)),
            _gl_sigmoid(rb2.to(gl.float32)),
            r0,
            r1,
            r2,
            rq,
            g01,
            g02,
            g12,
            h0,
            h1,
            h2,
        )

    @gluon.jit
    def _gl2_pick(t: gl.constexpr, x0, x1, x2, x3, x4, x5, x6, x7):
        if t == 0:
            r = x0
        elif t == 1:
            r = x1
        elif t == 2:
            r = x2
        elif t == 3:
            r = x3
        elif t == 4:
            r = x4
        elif t == 5:
            r = x5
        elif t == 6:
            r = x6
        else:
            r = x7
        return r

    @gluon.jit
    def _gdp_mtp_gluon2_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        a_ptr,
        b_ptr,
        A_log_ptr,
        dt_bias_ptr,
        state_ptr,
        read_ptr,
        scat_ptr,
        out_ptr,
        s_qb,
        s_qt,
        s_qh,
        s_kb,
        s_kt,
        s_kj,
        s_kh,
        s_vb,
        s_vt,
        s_vj,
        s_vh,
        s_ab,
        s_at,
        s_ah,
        s_bb,
        s_bt,
        s_bj,
        s_bh,
        s_sp,
        s_sh,
        s_sv,
        s_ib,
        s_it,
        s_ob,
        s_otok,
        s_oh,
        scale,
        T: gl.constexpr,
        K: gl.constexpr,
        VB: gl.constexpr,
        TR: gl.constexpr,
        W: gl.constexpr,
    ):
        L: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 4],
            threads_per_warp=[TR, 32 // TR],
            warps_per_cta=[W, 1],
            order=[1, 0],
        )
        LV: gl.constexpr = gl.SliceLayout(1, L)
        LK: gl.constexpr = gl.SliceLayout(0, L)
        ib = gl.program_id(0)
        ih = gl.program_id(1)
        iv = gl.program_id(2)
        ib64 = ib.to(gl.int64)
        offs_k2 = gl.expand_dims(gl.arange(0, K, layout=LK), 0)
        offs_v = iv * VB + gl.arange(0, VB, layout=LV)
        st_off = ih * s_sh + gl.expand_dims(offs_v, 1) * s_sv + offs_k2
        q_base = q_ptr + ib64 * s_qb + ih * s_qh
        k_base = k_ptr + ib64 * s_kb + ih * s_kh
        v_base = v_ptr + ib64 * s_vb + ih * s_vh
        a_base = a_ptr + ib64 * s_ab + ih * s_ah
        b_base = b_ptr + ib64 * s_bb + ih * s_bh
        o_base = out_ptr + ib64 * s_ob + ih * s_oh + offs_v
        sc_base = scat_ptr + ib64 * s_ib
        slot = gl.load(read_ptr + ib)
        live = slot >= 0
        row_ok = (gl.expand_dims(offs_v, 1) >= 0) & (offs_k2 >= 0)
        # scatter slots of all T tokens (indices >= T re-read a valid one)
        d0 = gl.load(sc_base + (0 % T) * s_it)
        d1 = gl.load(sc_base + (1 % T) * s_it)
        d2 = gl.load(sc_base + (2 % T) * s_it)
        d3 = gl.load(sc_base + (3 % T) * s_it)
        d4 = gl.load(sc_base + (4 % T) * s_it)
        d5 = gl.load(sc_base + (5 % T) * s_it)
        d6 = gl.load(sc_base + (6 % T) * s_it)
        d7 = gl.load(sc_base + (7 % T) * s_it)
        neg_A = -gl.exp(gl.load(A_log_ptr + ih))
        dtb = gl.load(dt_bias_ptr + ih)
        rk0, rk1, rk2, rqq, rv0, rv1, rv2, rb0, rb1, rb2, ra = _gl2_ld(
            k_base,
            v_base,
            a_base,
            b_base,
            q_base,
            0,
            s_kt,
            s_kj,
            s_vt,
            s_vj,
            s_at,
            s_bt,
            s_bj,
            s_qt,
            offs_k2,
            offs_v,
        )
        S = gl.load(
            state_ptr + gl.maximum(slot, 0).to(gl.int64) * s_sp + st_off,
            mask=row_ok & live,
            other=0.0,
        )
        (
            alpha,
            k0,
            k1,
            k2,
            qq,
            v0,
            v1,
            v2,
            be0,
            be1,
            be2,
            r0,
            r1,
            r2,
            rq,
            g01,
            g02,
            g12,
            h0,
            h1,
            h2,
        ) = _gl2_prep(rk0, rk1, rk2, rqq, rv0, rv1, rv2, rb0, rb1, rb2, ra, neg_A, dtb)
        for t in gl.static_range(T):
            # token t+1's loads go out first; their first use is after token t
            rk0, rk1, rk2, rqq, rv0, rv1, rv2, rb0, rb1, rb2, ra = _gl2_ld(
                k_base,
                v_base,
                a_base,
                b_base,
                q_base,
                t + 1 - (t + 1) // T,
                s_kt,
                s_kj,
                s_vt,
                s_vj,
                s_at,
                s_bt,
                s_bj,
                s_qt,
                offs_k2,
                offs_v,
            )
            e0 = _gl2_dot(S, k0)
            e1 = _gl2_dot(S, k1)
            e2 = _gl2_dot(S, k2)
            eq = _gl2_dot(S, qq)
            c0 = be0 * (v0 - (alpha * r0) * e0)
            c1 = be1 * (v1 - ((alpha * r1) * e1 + c0 * g01))
            c2 = be2 * (v2 - ((alpha * r2) * e2 + c0 * g02 + c1 * g12))
            o = (scale * rq) * (alpha * eq + c0 * h0 + c1 * h1 + c2 * h2)
            gl.store(
                o_base + t * s_otok,
                o.to(out_ptr.dtype.element_ty),
                mask=(offs_v >= 0) & live,
            )
            S = (
                S * alpha
                + gl.expand_dims(c0 * r0, 1) * k0
                + gl.expand_dims(c1 * r1, 1) * k1
                + gl.expand_dims(c2 * r2, 1) * k2
            )
            dst = _gl2_pick(t, d0, d1, d2, d3, d4, d5, d6, d7)
            gl.store(
                state_ptr + gl.maximum(dst, 0).to(gl.int64) * s_sp + st_off,
                S,
                mask=row_ok & live & (dst >= 0),
            )
            (
                alpha,
                k0,
                k1,
                k2,
                qq,
                v0,
                v1,
                v2,
                be0,
                be1,
                be2,
                r0,
                r1,
                r2,
                rq,
                g01,
                g02,
                g12,
                h0,
                h1,
                h2,
            ) = _gl2_prep(
                rk0, rk1, rk2, rqq, rv0, rv1, rv2, rb0, rb1, rb2, ra, neg_A, dtb
            )

    # gluon3: the sequential form of gluon with raw (un-normalised) k / q and
    # their norms as scalars (u_j = r_j S.k_j, S += (c_j r_j) k_j^T,
    # out = scale r_q S.q): no per-element normalisation. PF=1 prefetches token
    # t+1's inputs into registers (latency, small grids); PF=0 loads each token's
    # inputs at its start and leaves the registers to occupancy (large grids).
    @gluon.jit
    def _gl3_prep(rk0, rk1, rk2, rqq, rv0, rv1, rv2, rb0, rb1, rb2, ra, neg_A, dtb):
        k0 = rk0.to(gl.float32)
        k1 = rk1.to(gl.float32)
        k2 = rk2.to(gl.float32)
        qq = rqq.to(gl.float32)
        x = ra.to(gl.float32) + dtb
        sp = gl.where(x <= 20.0, gl.log(gl.exp(x) + 1.0), x)
        return (
            gl.exp(neg_A * sp),
            k0,
            k1,
            k2,
            qq,
            rv0.to(gl.float32),
            rv1.to(gl.float32),
            rv2.to(gl.float32),
            _gl_sigmoid(rb0.to(gl.float32)),
            _gl_sigmoid(rb1.to(gl.float32)),
            _gl_sigmoid(rb2.to(gl.float32)),
            gl.rsqrt(_gl2_dot(k0, k0) + 1e-6),
            gl.rsqrt(_gl2_dot(k1, k1) + 1e-6),
            gl.rsqrt(_gl2_dot(k2, k2) + 1e-6),
            gl.rsqrt(_gl2_dot(qq, qq) + 1e-6),
        )

    @gluon.jit
    def _gdp_mtp_gluon3_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        a_ptr,
        b_ptr,
        A_log_ptr,
        dt_bias_ptr,
        state_ptr,
        read_ptr,
        scat_ptr,
        out_ptr,
        s_qb,
        s_qt,
        s_qh,
        s_kb,
        s_kt,
        s_kj,
        s_kh,
        s_vb,
        s_vt,
        s_vj,
        s_vh,
        s_ab,
        s_at,
        s_ah,
        s_bb,
        s_bt,
        s_bj,
        s_bh,
        s_sp,
        s_sh,
        s_sv,
        s_ib,
        s_it,
        s_ob,
        s_otok,
        s_oh,
        scale,
        T: gl.constexpr,
        K: gl.constexpr,
        VB: gl.constexpr,
        TR: gl.constexpr,
        W: gl.constexpr,
        PF: gl.constexpr,
    ):
        L: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 4],
            threads_per_warp=[TR, 32 // TR],
            warps_per_cta=[W, 1],
            order=[1, 0],
        )
        LV: gl.constexpr = gl.SliceLayout(1, L)
        LK: gl.constexpr = gl.SliceLayout(0, L)
        ib = gl.program_id(0)
        ih = gl.program_id(1)
        iv = gl.program_id(2)
        ib64 = ib.to(gl.int64)
        offs_k2 = gl.expand_dims(gl.arange(0, K, layout=LK), 0)
        offs_v = iv * VB + gl.arange(0, VB, layout=LV)
        st_off = ih * s_sh + gl.expand_dims(offs_v, 1) * s_sv + offs_k2
        q_base = q_ptr + ib64 * s_qb + ih * s_qh
        k_base = k_ptr + ib64 * s_kb + ih * s_kh
        v_base = v_ptr + ib64 * s_vb + ih * s_vh
        a_base = a_ptr + ib64 * s_ab + ih * s_ah
        b_base = b_ptr + ib64 * s_bb + ih * s_bh
        o_base = out_ptr + ib64 * s_ob + ih * s_oh + offs_v
        sc_base = scat_ptr + ib64 * s_ib
        slot = gl.load(read_ptr + ib)
        live = slot >= 0
        row_ok = (gl.expand_dims(offs_v, 1) >= 0) & (offs_k2 >= 0)
        d0 = gl.load(sc_base + (0 % T) * s_it)
        d1 = gl.load(sc_base + (1 % T) * s_it)
        d2 = gl.load(sc_base + (2 % T) * s_it)
        d3 = gl.load(sc_base + (3 % T) * s_it)
        d4 = gl.load(sc_base + (4 % T) * s_it)
        d5 = gl.load(sc_base + (5 % T) * s_it)
        d6 = gl.load(sc_base + (6 % T) * s_it)
        d7 = gl.load(sc_base + (7 % T) * s_it)
        neg_A = -gl.exp(gl.load(A_log_ptr + ih))
        dtb = gl.load(dt_bias_ptr + ih)
        rk0, rk1, rk2, rqq, rv0, rv1, rv2, rb0, rb1, rb2, ra = _gl2_ld(
            k_base,
            v_base,
            a_base,
            b_base,
            q_base,
            0,
            s_kt,
            s_kj,
            s_vt,
            s_vj,
            s_at,
            s_bt,
            s_bj,
            s_qt,
            offs_k2,
            offs_v,
        )
        S = gl.load(
            state_ptr + gl.maximum(slot, 0).to(gl.int64) * s_sp + st_off,
            mask=row_ok & live,
            other=0.0,
        )
        for t in gl.static_range(T):
            if t > 0 and PF == 0:
                rk0, rk1, rk2, rqq, rv0, rv1, rv2, rb0, rb1, rb2, ra = _gl2_ld(
                    k_base,
                    v_base,
                    a_base,
                    b_base,
                    q_base,
                    t,
                    s_kt,
                    s_kj,
                    s_vt,
                    s_vj,
                    s_at,
                    s_bt,
                    s_bj,
                    s_qt,
                    offs_k2,
                    offs_v,
                )
            alpha, k0, k1, k2, qq, v0, v1, v2, be0, be1, be2, r0, r1, r2, rq = (
                _gl3_prep(
                    rk0, rk1, rk2, rqq, rv0, rv1, rv2, rb0, rb1, rb2, ra, neg_A, dtb
                )
            )
            if PF == 1:
                rk0, rk1, rk2, rqq, rv0, rv1, rv2, rb0, rb1, rb2, ra = _gl2_ld(
                    k_base,
                    v_base,
                    a_base,
                    b_base,
                    q_base,
                    t + 1 - (t + 1) // T,
                    s_kt,
                    s_kj,
                    s_vt,
                    s_vj,
                    s_at,
                    s_bt,
                    s_bj,
                    s_qt,
                    offs_k2,
                    offs_v,
                )
            S = S * alpha
            c0 = be0 * (v0 - r0 * _gl2_dot(S, k0))
            S += gl.expand_dims(c0 * r0, 1) * k0
            c1 = be1 * (v1 - r1 * _gl2_dot(S, k1))
            S += gl.expand_dims(c1 * r1, 1) * k1
            c2 = be2 * (v2 - r2 * _gl2_dot(S, k2))
            S += gl.expand_dims(c2 * r2, 1) * k2
            o = (scale * rq) * _gl2_dot(S, qq)
            gl.store(
                o_base + t * s_otok,
                o.to(out_ptr.dtype.element_ty),
                mask=(offs_v >= 0) & live,
            )
            dst = _gl2_pick(t, d0, d1, d2, d3, d4, d5, d6, d7)
            gl.store(
                state_ptr + gl.maximum(dst, 0).to(gl.int64) * s_sp + st_off,
                S,
                mask=row_ok & live & (dst >= 0),
            )

    # gluon4: as gluon, but each program first L2-normalises the T tokens' k
    # (x3) and q (x scale) once, as FP32 rows in shared memory; the recurrence
    # then reads its lanes' K-slices of them from shared memory instead of every
    # lane converting and normalising its slice of every vector (ncu: that
    # replicated vector work was about half of gluon's instructions).
    @gluon.jit
    def _gl4_dot(S, k, P2: gl.constexpr):
        if P2:
            kb, _ = gl.broadcast(k, S)
            r = gl.sum(glbw.mul2(S, kb), axis=1)  # type: ignore[attr-defined]
        else:
            r = gl.sum(S * k, axis=1)
        return r

    @gluon.jit
    def _gl4_upd(S, c, k, P2: gl.constexpr):
        if P2:
            cb, kb = gl.broadcast(gl.expand_dims(c, 1), k)
            r = glbw.fma2(cb, kb, S)  # type: ignore[attr-defined]
        else:
            r = S + gl.expand_dims(c, 1) * k
        return r

    @gluon.jit
    def _gdp_mtp_gluon4_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        a_ptr,
        b_ptr,
        A_log_ptr,
        dt_bias_ptr,
        state_ptr,
        read_ptr,
        scat_ptr,
        out_ptr,
        s_qb,
        s_qt,
        s_qh,
        s_kb,
        s_kt,
        s_kj,
        s_kh,
        s_vb,
        s_vt,
        s_vj,
        s_vh,
        s_ab,
        s_at,
        s_ah,
        s_bb,
        s_bt,
        s_bj,
        s_bh,
        s_sp,
        s_sh,
        s_sv,
        s_ib,
        s_it,
        s_ob,
        s_otok,
        s_oh,
        scale,
        T: gl.constexpr,
        K: gl.constexpr,
        VB: gl.constexpr,
        TR: gl.constexpr,
        W: gl.constexpr,
        TP: gl.constexpr,
        P2: gl.constexpr,
    ):
        L: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 4],
            threads_per_warp=[TR, 32 // TR],
            warps_per_cta=[W, 1],
            order=[1, 0],
        )
        LV: gl.constexpr = gl.SliceLayout(1, L)
        LK: gl.constexpr = gl.SliceLayout(0, L)
        LP: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 4],
            threads_per_warp=[1, 32],
            warps_per_cta=[W, 1],
            order=[1, 0],
        )
        SH: gl.constexpr = gl.SwizzledSharedLayout(
            vec=1, per_phase=1, max_phase=1, order=[1, 0]
        )
        ib = gl.program_id(0)
        ih = gl.program_id(1)
        iv = gl.program_id(2)
        ib64 = ib.to(gl.int64)
        slot = gl.load(read_ptr + ib)
        if slot >= 0:
            q_base = q_ptr + ib64 * s_qb + ih * s_qh
            k_base = k_ptr + ib64 * s_kb + ih * s_kh
            v_base = v_ptr + ib64 * s_vb + ih * s_vh
            a_base = a_ptr + ib64 * s_ab + ih * s_ah
            b_base = b_ptr + ib64 * s_bb + ih * s_bh
            offs_k2 = gl.expand_dims(gl.arange(0, K, layout=LK), 0)
            offs_v = iv * VB + gl.arange(0, VB, layout=LV)
            st_off = ih * s_sh + gl.expand_dims(offs_v, 1) * s_sv + offs_k2
            S = gl.load(state_ptr + slot.to(gl.int64) * s_sp + st_off)
            # normalised k_0..k_2, scale * q of every token -> shared memory
            vec = gl.allocate_shared_memory(gl.float32, [TP * 4, K], SH)
            rr = gl.arange(0, 4, layout=gl.SliceLayout(1, LP))
            pk = gl.expand_dims(gl.arange(0, K, layout=gl.SliceLayout(0, LP)), 0)
            is_q = gl.expand_dims(rr == 3, 1)
            mult = gl.where(rr == 3, scale, 1.0)
            for t in gl.static_range(T):
                kq_off = gl.expand_dims(t * s_kt + rr * s_kj, 1) + pk
                q_off = gl.expand_dims(rr * 0 + t * s_qt, 1) + pk
                x = gl.where(
                    is_q,
                    gl.load(q_base + q_off).to(gl.float32),
                    gl.load(k_base + gl.where(is_q, 0, kq_off)).to(gl.float32),
                )
                inv = gl.rsqrt(gl.sum(x * x, axis=1) + 1e-6) * mult
                vec.slice(4 * t, 4, dim=0).store(x * gl.expand_dims(inv, 1))
            gl.barrier()
            neg_A = -gl.exp(gl.load(A_log_ptr + ih))
            dtb = gl.load(dt_bias_ptr + ih)
            o_base = out_ptr + ib64 * s_ob + ih * s_oh + offs_v
            for t in gl.static_range(T):
                dst = gl.load(scat_ptr + ib64 * s_ib + t * s_it)
                vp = v_base + t * s_vt + offs_v
                v0 = gl.load(vp).to(gl.float32)
                v1 = gl.load(vp + s_vj).to(gl.float32)
                v2 = gl.load(vp + 2 * s_vj).to(gl.float32)
                bp = b_base + t * s_bt
                be0 = _gl_sigmoid(gl.load(bp).to(gl.float32))
                be1 = _gl_sigmoid(gl.load(bp + s_bj).to(gl.float32))
                be2 = _gl_sigmoid(gl.load(bp + 2 * s_bj).to(gl.float32))
                xa = gl.load(a_base + t * s_at).to(gl.float32) + dtb
                sp = gl.where(xa <= 20.0, gl.log(gl.exp(xa) + 1.0), xa)
                alpha = gl.exp(neg_A * sp)
                S = S * alpha
                k0 = vec.slice(4 * t, 1, dim=0).load(L)
                S = _gl4_upd(S, be0 * (v0 - _gl4_dot(S, k0, P2)), k0, P2)
                k1 = vec.slice(4 * t + 1, 1, dim=0).load(L)
                S = _gl4_upd(S, be1 * (v1 - _gl4_dot(S, k1, P2)), k1, P2)
                k2 = vec.slice(4 * t + 2, 1, dim=0).load(L)
                S = _gl4_upd(S, be2 * (v2 - _gl4_dot(S, k2, P2)), k2, P2)
                qn = vec.slice(4 * t + 3, 1, dim=0).load(L)
                o = _gl4_dot(S, qn, P2)
                gl.store(o_base + t * s_otok, o.to(out_ptr.dtype.element_ty))
                keep = (gl.expand_dims(offs_v, 1) >= 0) & (offs_k2 >= 0) & (dst >= 0)
                gl.store(
                    state_ptr + gl.maximum(dst, 0).to(gl.int64) * s_sp + st_off,
                    S,
                    mask=keep,
                )

    # gluon4c (fused conv update): gluon4 with the spec branch's causal conv
    # update fused in. The program reads the raw in_proj rows of its q / k / v
    # channels, convolves them with the conv state's history (window 4, SiLU)
    # exactly as _causal_conv1d_update_kernel does (bf16 tap products summed in
    # FP32 from zero in tap order, SiLU in FP32, rounded to bf16), and writes the
    # rolled conv state: [old[o + 1], old[o + 2], x_0 .. x_{T-1}] with o =
    # num_accepted - 1. v channels belong to one program (its V block); the q / k
    # channels are shared by the GRP programs of a (b, h), so the last of them
    # to finish (an atomic count, reset by that program) writes their state.
    @gluon.jit
    def _gl4c_conv(c0, c1, c2, xt, w0, w1, w2, w3):
        acc = gl.zeros_like(c0.to(gl.float32)) + (c0 * w0).to(gl.float32)
        acc = acc + (c1 * w1).to(gl.float32)
        acc = acc + (c2 * w2).to(gl.float32)
        acc = acc + (xt * w3).to(gl.float32)
        acc = acc / (1 + gl.exp(-acc))
        return acc.to(gl.bfloat16)

    @gluon.jit
    def _gdp_mtp_gluon4c_kernel(
        x_ptr,
        a_ptr,
        b_ptr,
        A_log_ptr,
        dt_bias_ptr,
        state_ptr,
        read_ptr,
        scat_ptr,
        out_ptr,
        cst_ptr,
        cw_ptr,
        cslot_ptr,
        nacc_ptr,
        cnt_ptr,
        s_xt,
        s_ab,
        s_at,
        s_ah,
        s_bb,
        s_bt,
        s_bj,
        s_bh,
        s_sp,
        s_sh,
        s_sv,
        s_ib,
        s_it,
        s_ob,
        s_otok,
        s_oh,
        s_cs,
        s_cd,
        s_cp,
        s_wd,
        s_ww,
        s_ci,
        s_na,
        null_slot,
        scale,
        T: gl.constexpr,
        K: gl.constexpr,
        V: gl.constexpr,
        HV: gl.constexpr,
        VB: gl.constexpr,
        TR: gl.constexpr,
        W: gl.constexpr,
        TP: gl.constexpr,
        P2: gl.constexpr,
    ):
        GRP: gl.constexpr = V // VB
        KOFF: gl.constexpr = 3 * HV * V
        QOFF: gl.constexpr = KOFF + 3 * HV * K
        L: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 4],
            threads_per_warp=[TR, 32 // TR],
            warps_per_cta=[W, 1],
            order=[1, 0],
        )
        LV: gl.constexpr = gl.SliceLayout(1, L)
        LK: gl.constexpr = gl.SliceLayout(0, L)
        # q / k prep tile [4, K] (rows k_0, k_1, k_2, q): gluon4's layout, so
        # the L2 norms reduce in the same order (rows within one warp)
        LQ: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 4],
            threads_per_warp=[1, 32],
            warps_per_cta=[W, 1],
            order=[1, 0],
        )
        # v prep tile [4, VB] (rows v_0, v_1, v_2, unused), one element per thread
        LW: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 1],
            threads_per_warp=[4, 8],
            warps_per_cta=[1, W],
            order=[1, 0],
        )
        SH: gl.constexpr = gl.SwizzledSharedLayout(
            vec=1, per_phase=1, max_phase=1, order=[1, 0]
        )
        ib = gl.program_id(0)
        ih = gl.program_id(1)
        iv = gl.program_id(2)
        ib64 = ib.to(gl.int64)
        slot = gl.load(read_ptr + ib)
        if slot >= 0:
            cslot = gl.load(cslot_ptr + ib64 * s_ci).to(gl.int64)
            con = cslot != null_slot
            c_base = cst_ptr + gl.maximum(cslot, 0) * s_cs
            o = gl.load(nacc_ptr + ib64 * s_na).to(gl.int64) - 1
            x_row = x_ptr + ib64 * T * s_xt
            offs_k2 = gl.expand_dims(gl.arange(0, K, layout=LK), 0)
            offs_v = iv * VB + gl.arange(0, VB, layout=LV)
            st_off = ih * s_sh + gl.expand_dims(offs_v, 1) * s_sv + offs_k2
            S = gl.load(state_ptr + slot.to(gl.int64) * s_sp + st_off)
            # --- q / k: conv, L2 norm (q x scale) -> shared memory -----------
            rr = gl.arange(0, 4, layout=gl.SliceLayout(1, LQ))
            pk = gl.expand_dims(gl.arange(0, K, layout=gl.SliceLayout(0, LQ)), 0)
            ch = (
                gl.expand_dims(
                    gl.where(rr == 3, QOFF + ih * K, KOFF + (rr * HV + ih) * K), 1
                )
                + pk
            )
            ck = (ch >= 0) & con
            h0 = gl.load(c_base + o * s_cp + ch * s_cd, mask=ck, other=0.0)
            h1 = gl.load(c_base + (o + 1) * s_cp + ch * s_cd, mask=ck, other=0.0)
            h2 = gl.load(c_base + (o + 2) * s_cp + ch * s_cd, mask=ck, other=0.0)
            w0 = gl.load(cw_ptr + ch * s_wd)
            w1 = gl.load(cw_ptr + ch * s_wd + s_ww)
            w2 = gl.load(cw_ptr + ch * s_wd + 2 * s_ww)
            w3 = gl.load(cw_ptr + ch * s_wd + 3 * s_ww)
            vec = gl.allocate_shared_memory(gl.float32, [TP * 4, K], SH)
            mult = gl.where(rr == 3, scale, 1.0)
            c0 = h0
            c1 = h1
            c2 = h2
            for t in gl.static_range(T):
                xt = gl.load(x_row + t * s_xt + ch)
                y = gl.where(ck, _gl4c_conv(c0, c1, c2, xt, w0, w1, w2, w3), xt)
                c0 = c1
                c1 = c2
                c2 = xt
                xf = y.to(gl.float32)
                inv = gl.rsqrt(gl.sum(xf * xf, axis=1) + 1e-6) * mult
                vec.slice(4 * t, 4, dim=0).store(xf * gl.expand_dims(inv, 1))
            # --- v block: conv -> shared memory; its rolled conv state -------
            jj = gl.arange(0, 4, layout=gl.SliceLayout(1, LW))
            vv = iv * VB + gl.arange(0, VB, layout=gl.SliceLayout(0, LW))
            chv = gl.expand_dims(jj * (HV * V) + ih * V, 1) + gl.expand_dims(vv, 0)
            cv = gl.expand_dims(jj < 3, 1) & (gl.expand_dims(vv, 0) >= 0) & con
            mv = gl.expand_dims(jj < 3, 1) & (gl.expand_dims(vv, 0) >= 0)
            g0 = gl.load(c_base + o * s_cp + chv * s_cd, mask=cv, other=0.0)
            g1 = gl.load(c_base + (o + 1) * s_cp + chv * s_cd, mask=cv, other=0.0)
            g2 = gl.load(c_base + (o + 2) * s_cp + chv * s_cd, mask=cv, other=0.0)
            u0 = gl.load(cw_ptr + chv * s_wd, mask=mv, other=0.0)
            u1 = gl.load(cw_ptr + chv * s_wd + s_ww, mask=mv, other=0.0)
            u2 = gl.load(cw_ptr + chv * s_wd + 2 * s_ww, mask=mv, other=0.0)
            u3 = gl.load(cw_ptr + chv * s_wd + 3 * s_ww, mask=mv, other=0.0)
            # each element's history is read and rewritten by its own thread,
            # and no other program reads these channels
            gl.store(c_base + chv * s_cd, g1, mask=cv)
            gl.store(c_base + s_cp + chv * s_cd, g2, mask=cv)
            # stored transposed ([VB, 4 T]) so the recurrence reads a column
            # in its own layout
            vsm = gl.allocate_shared_memory(gl.float32, [VB, TP * 4], SH)
            e0 = g0
            e1 = g1
            e2 = g2
            for t in gl.static_range(T):
                xv = gl.load(x_row + t * s_xt + chv, mask=mv, other=0.0)
                gl.store(c_base + (2 + t) * s_cp + chv * s_cd, xv, mask=cv)
                yv = gl.where(cv, _gl4c_conv(e0, e1, e2, xv, u0, u1, u2, u3), xv)
                e0 = e1
                e1 = e2
                e2 = xv
                vsm.slice(4 * t, 4, dim=1).store(gl.permute(yv.to(gl.float32), [1, 0]))
            gl.barrier()
            # --- rolled conv state of the q / k channels: by the last program
            # of the (b, h) to have read their history (this program's reads
            # are behind the barrier) -----------------------------------------
            last = True
            if GRP > 1:
                cnt = cnt_ptr + ib64 * HV + ih
                prev = gl.atomic_add(cnt, 1, sem="acq_rel", scope="gpu")
                last = prev == GRP - 1
            if last:
                gl.store(c_base + ch * s_cd, h1, mask=ck)
                gl.store(c_base + s_cp + ch * s_cd, h2, mask=ck)
                for t in gl.static_range(T):
                    gl.store(
                        c_base + (2 + t) * s_cp + ch * s_cd,
                        gl.load(x_row + t * s_xt + ch),
                        mask=ck,
                    )
                if GRP > 1:
                    gl.store(cnt_ptr + ib64 * HV + ih, 0)
            # --- recurrence (gluon4) -------------------------------------------
            a_base = a_ptr + ib64 * s_ab + ih * s_ah
            b_base = b_ptr + ib64 * s_bb + ih * s_bh
            neg_A = -gl.exp(gl.load(A_log_ptr + ih))
            dtb = gl.load(dt_bias_ptr + ih)
            o_base = out_ptr + ib64 * s_ob + ih * s_oh + offs_v
            for t in gl.static_range(T):
                dst = gl.load(scat_ptr + ib64 * s_ib + t * s_it)
                # [VB, 1] columns in L; the sum over the unit axis is the value
                v0 = gl.sum(vsm.slice(4 * t, 1, dim=1).load(L), axis=1)
                v1 = gl.sum(vsm.slice(4 * t + 1, 1, dim=1).load(L), axis=1)
                v2 = gl.sum(vsm.slice(4 * t + 2, 1, dim=1).load(L), axis=1)
                bp = b_base + t * s_bt
                be0 = _gl_sigmoid(gl.load(bp).to(gl.float32))
                be1 = _gl_sigmoid(gl.load(bp + s_bj).to(gl.float32))
                be2 = _gl_sigmoid(gl.load(bp + 2 * s_bj).to(gl.float32))
                xa = gl.load(a_base + t * s_at).to(gl.float32) + dtb
                sp = gl.where(xa <= 20.0, gl.log(gl.exp(xa) + 1.0), xa)
                alpha = gl.exp(neg_A * sp)
                S = S * alpha
                k0 = vec.slice(4 * t, 1, dim=0).load(L)
                S = _gl4_upd(S, be0 * (v0 - _gl4_dot(S, k0, P2)), k0, P2)
                k1 = vec.slice(4 * t + 1, 1, dim=0).load(L)
                S = _gl4_upd(S, be1 * (v1 - _gl4_dot(S, k1, P2)), k1, P2)
                k2 = vec.slice(4 * t + 2, 1, dim=0).load(L)
                S = _gl4_upd(S, be2 * (v2 - _gl4_dot(S, k2, P2)), k2, P2)
                qn = vec.slice(4 * t + 3, 1, dim=0).load(L)
                o_t = _gl4_dot(S, qn, P2)
                gl.store(o_base + t * s_otok, o_t.to(out_ptr.dtype.element_ty))
                keep = (gl.expand_dims(offs_v, 1) >= 0) & (offs_k2 >= 0) & (dst >= 0)
                gl.store(
                    state_ptr + gl.maximum(dst, 0).to(gl.int64) * s_sp + st_off,
                    S,
                    mask=keep,
                )

    HAVE_GLUON = True
except Exception:  # noqa: BLE001
    HAVE_GLUON = False


@functools.cache
def _packed_fma_ok() -> bool:
    """Packed FP32 FMA (gluon4p's mul2 / fma2) needs Blackwell (sm_100+)."""
    return torch.cuda.get_device_capability()[0] >= 10


def gdp_mtp_supported(
    width: int,
    batch: int,
    num_householder: int,
    num_groups: int,
    num_heads: int,
    key_dim: int,
    value_dim: int,
) -> bool:
    """Whether gdp_mtp handles this spec window (otherwise keep CAKE)."""
    return (
        num_householder == 3
        and num_groups == num_heads
        and key_dim == 128
        and value_dim == 64
        and (width <= 8 or batch * num_heads <= 64)
    )


def default_config(
    batch: int, heads: int, impl: str | None = None
) -> tuple[str, int, int, int]:
    """(impl, VB, num_warps, TR) from the unit-test sweeps (tests/gdp_triton,
    sm_103, [internal]): few (b, h) pairs (C=1) -> "gluon", one row per warp with the
    lanes along K (latency); otherwise "gluon4p" (normalised k / q in shared
    memory, packed FMA), 8 rows x 4 K-lanes per warp."""
    pairs = batch * heads
    impl = impl or (
        "triton" if not HAVE_GLUON else ("gluon" if pairs <= 64 else "gluon4p")
    )
    if impl == "triton":
        return impl, 8, (8 if pairs <= 64 else 1), 0
    if impl in ("gluon", "gluon3", "gluon3pf") and pairs <= 64:
        cfg = (4, 4, 1)
    elif impl in ("gluon", "gluon2", "gluon3", "gluon3pf"):
        cfg = (8, 1, 4)
    elif impl in ("gluon4", "gluon4p") and (glbw is None or not _packed_fma_ok()):
        impl, cfg = "gluon4", (16, 4, 4)
    else:
        cfg = (16, 2, 8) if pairs <= 512 else (64, 8, 8)
    return impl, cfg[0], cfg[1], cfg[2]


def gdp_mtp(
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
    disable_state_update: bool | None = None,
    use_qk_l2norm: bool = True,
    vb: int | None = None,
    num_warps: int | None = None,
    tr: int | None = None,
    impl: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``cake_gated_delta_product_mtp`` for the calls the GDP spec branch makes
    (keyword arguments as there); see the module docstring.

    Calls with a signature seen before (shapes, strides, dtypes; default config,
    given output) skip the checks and reuse the launch arguments: the same
    kernel with the same arguments (mixed steps are host-bound)."""
    fast_key = None
    if (
        output is not None
        and ssm_state_indices is not None
        and scale is None
        and vb is None
        and num_warps is None
        and tr is None
        and impl is None
        and use_qk_l2norm
        and not disable_state_update
    ):
        fast_key = (
            q.shape,
            q.stride(),
            k.shape,
            k.stride(),
            v.stride(),
            a.stride(),
            b.stride(),
            initial_state.shape,
            initial_state.stride(),
            ssm_state_indices.shape,
            ssm_state_indices.stride(),
            output.shape,
            output.stride(),
            q.dtype,
            output.dtype,
            A_log.dtype,
            dt_bias.dtype,
        )
        ent = _FAST_LAUNCH.get(fast_key)
        if ent is not None:
            kernel, grid, sargs, kw = ent
            kernel[grid](
                q,
                k,
                v,
                a,
                b,
                A_log,
                dt_bias,
                initial_state,
                initial_state_indices,
                ssm_state_indices,
                output,
                *sargs,
                **kw,
            )
            return output, initial_state
    B, T, H, K = q.shape
    NH, HV, V = k.shape[2], v.shape[3], v.shape[4]
    assert use_qk_l2norm and not disable_state_update and ssm_state_indices is not None
    assert NH == 3 and H == HV and K == 128 and V == 64
    assert k.shape == (B, T, NH, H, K) and v.shape == (B, T, NH, HV, V)
    assert a.shape == (B, T, HV) and b.shape == (B, T, NH, HV)
    assert ssm_state_indices.shape == (B, T)
    assert initial_state.dtype == torch.float32 and initial_state.stride(-1) == 1
    assert initial_state.shape[1:] == (HV, V, K)
    assert A_log.dtype == torch.float32 and dt_bias.dtype == torch.float32
    assert A_log.is_contiguous() and dt_bias.is_contiguous()
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    if output is None:
        output = q.new_zeros((B, T, HV, V))
    assert output.shape == (B, T, HV, V) and output.stride(-1) == 1
    if scale is None:
        scale = K**-0.5
    impl, cfg_vb, cfg_warps, cfg_tr = default_config(B, HV, impl)
    vb = vb or cfg_vb
    num_warps = num_warps or cfg_warps
    tr = tr or cfg_tr
    if B == 0 or T == 0:
        return output, initial_state
    if impl in ("gluon4", "gluon4p"):
        assert T <= 8
        kernel = _gdp_mtp_gluon4_kernel
        extra = dict(
            TR=tr, W=num_warps, TP=triton.next_power_of_2(T), P2=int(impl == "gluon4p")
        )
    elif impl in ("gluon3", "gluon3pf"):
        assert T <= 8
        kernel = _gdp_mtp_gluon3_kernel
        extra = dict(TR=tr, W=num_warps, PF=int(impl == "gluon3pf"))
    elif impl == "gluon2":
        assert T <= 8
        kernel, extra = _gdp_mtp_gluon2_kernel, dict(TR=tr, W=num_warps)
    elif impl == "gluon":
        kernel, extra = _gdp_mtp_gluon_kernel, dict(TR=tr, W=num_warps)
    else:
        kernel, extra = _gdp_mtp_kernel, {}
    sargs = (
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        a.stride(0),
        a.stride(1),
        a.stride(2),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b.stride(3),
        initial_state.stride(0),
        initial_state.stride(1),
        initial_state.stride(2),
        ssm_state_indices.stride(0),
        ssm_state_indices.stride(1),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        float(scale),
    )
    kw = dict(T=T, K=K, VB=vb, **extra, num_warps=num_warps)
    grid = (B, HV, V // vb)
    global LAST_COMPILED
    LAST_COMPILED = kernel[grid](
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        initial_state,
        initial_state_indices,
        ssm_state_indices,
        output,
        *sargs,
        **kw,
    )
    if fast_key is not None:
        _FAST_LAUNCH[fast_key] = (kernel, grid, sargs, kw)
    return output, initial_state


# fused conv update: per-device zeroed counters of the gluon4c kernel (one per
# (b, h); the last program of a (b, h) resets its counter).
_CONV_COUNTERS: dict = {}
_CONV_COUNTERS_N = 1 << 16
_FAST_CONV: dict = {}


def gdp_mtp_conv(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_slots: torch.Tensor,
    num_accepted: torch.Tensor,
    null_slot: int,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    output: torch.Tensor,
    num_heads: int,
) -> torch.Tensor | None:
    """The spec branch's ``causal_conv1d_update`` (SiLU, no bias, width 4,
    conv_state_indices=conv_slots, num_accepted_tokens=num_accepted, every row
    a full window of T tokens) followed by ``gdp_mtp`` on the q / k / v split of
    its output, in one gluon4c launch with the same arithmetic as the two
    (conv output rounded to bf16 before use). ``x`` [B*T, C] holds the raw
    in_proj rows (value | key | query channels); its conv output is not
    written back (only the GDP kernel reads it). Returns ``output``, or None
    when the call is outside what the kernel covers (the caller then runs the
    two kernels)."""
    B, T = ssm_state_indices.shape
    HV = num_heads
    K, V = 128, 64
    key = (
        x.shape,
        x.stride(),
        conv_state.shape,
        conv_state.stride(),
        conv_weight.shape,
        conv_weight.stride(),
        a.stride(),
        b.stride(),
        conv_slots.stride(),
        num_accepted.stride(),
        conv_slots.dtype,
        num_accepted.dtype,
        initial_state.shape,
        initial_state.stride(),
        ssm_state_indices.shape,
        ssm_state_indices.stride(),
        output.shape,
        output.stride(),
        x.dtype,
        conv_state.dtype,
        conv_weight.dtype,
        output.dtype,
        null_slot,
        HV,
        x.device,
    )
    ent = _FAST_CONV.get(key)
    if ent is None:
        ent = _FAST_CONV[key] = _conv_plan(
            x,
            conv_state,
            conv_weight,
            conv_slots,
            num_accepted,
            A_log,
            dt_bias,
            a,
            b,
            initial_state,
            ssm_state_indices,
            output,
            B,
            T,
            HV,
            K,
            V,
            null_slot,
        )
    if ent is False:
        return None
    kernel, grid, sargs, kw = ent
    global LAST_COMPILED
    LAST_COMPILED = kernel[grid](
        x,
        a,
        b,
        A_log,
        dt_bias,
        initial_state,
        initial_state_indices,
        ssm_state_indices,
        output,
        conv_state,
        conv_weight,
        conv_slots,
        num_accepted,
        _CONV_COUNTERS[x.device],
        *sargs,
        **kw,
    )
    return output


def _conv_plan(
    x,
    conv_state,
    conv_weight,
    conv_slots,
    num_accepted,
    A_log,
    dt_bias,
    a,
    b,
    initial_state,
    ssm_state_indices,
    output,
    B,
    T,
    HV,
    K,
    V,
    null_slot,
):
    C = 3 * HV * V + 3 * HV * K + HV * K
    impl, vb, warps, tr = default_config(B, HV)
    if (
        impl not in ("gluon4", "gluon4p")
        or vb != 8 * warps
        or B == 0
        or not 1 <= T <= 8
        or B * HV > _CONV_COUNTERS_N
        or x.dim() != 2
        or x.shape != (B * T, C)
        or x.stride(1) != 1
        or x.dtype != torch.bfloat16
        or conv_state.dtype != torch.bfloat16
        or conv_weight.dtype != torch.bfloat16
        or conv_state.dim() != 3
        or conv_state.shape[1] != C
        or conv_state.shape[2] != T + 2
        or conv_weight.shape != (C, 4)
        or a.shape != (B, T, HV)
        or b.shape != (B, T, 3, HV)
        or initial_state.dtype != torch.float32
        or initial_state.stride(-1) != 1
        or initial_state.shape[1:] != (HV, V, K)
        or A_log.dtype != torch.float32
        or dt_bias.dtype != torch.float32
        or not (A_log.is_contiguous() and dt_bias.is_contiguous())
        or output.shape != (B, T, HV, V)
        or output.stride(-1) != 1
        or conv_slots.dim() != 1
        or conv_slots.shape[0] != B
        or num_accepted.dim() != 1
        or num_accepted.shape[0] < B
    ):
        return False
    if x.device not in _CONV_COUNTERS:
        _CONV_COUNTERS[x.device] = torch.zeros(
            _CONV_COUNTERS_N, dtype=torch.int32, device=x.device
        )
    sargs = (
        x.stride(0),
        a.stride(0),
        a.stride(1),
        a.stride(2),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b.stride(3),
        initial_state.stride(0),
        initial_state.stride(1),
        initial_state.stride(2),
        ssm_state_indices.stride(0),
        ssm_state_indices.stride(1),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        conv_weight.stride(0),
        conv_weight.stride(1),
        conv_slots.stride(0),
        num_accepted.stride(0),
        int(null_slot),
        float(K**-0.5),
    )
    kw = dict(
        T=T,
        K=K,
        V=V,
        HV=HV,
        VB=vb,
        TR=tr,
        W=warps,
        TP=triton.next_power_of_2(T),
        P2=int(impl == "gluon4p"),
        num_warps=warps,
    )
    if warps == 8:
        # 2 CTAs of 256 threads per SM (gluon4p's occupancy at this config)
        kw["maxnreg"] = 128
    return (_gdp_mtp_gluon4c_kernel, (B, HV, V // vb), sargs, kw)
