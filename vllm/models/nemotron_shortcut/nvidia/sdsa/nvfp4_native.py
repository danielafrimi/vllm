# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA decode attention straight from the NVFP4 KV cache (VLLM_SDSA_NVFP4_NATIVE).

Each decode query row attends to its own Top-K key positions (the indexer's row), reading the selected tokens' NVFP4
K/V from the paged cache through the block table: no compaction, no FP8 workspace, no per-row gather. Each token is
decoded to exactly the FP8 E4M3 bytes FlashInfer's conversion writes (E2M1 value x E4M3 block scale / 6,
RN-satfinite; the x6 stays in the BMM scales): per 16-value block the bytes of the 8 E2M1 magnitudes are computed once
with production's arithmetic, each packed byte pair selects its two bytes with prmt and the sign is XORed in (deq 1;
deq 0 = FlashInfer's per-value `_e2m1x2_to_fp8`, the same bytes). Q.K and P.V are E4M3 x E4M3 dots with FP32
accumulation, laid out SwapAB (keys / head dims on the MMA's M side, the row's query heads on N); the online softmax
is FP32 over the row's keys in list order (eager rescale per tile); P is RN_E4M3(448 p) with an FP32 row sum, as
trtllm-gen's token-sparse FMHA (probed bit for bit, [internal]); BF16 output; optional base-2 LSE (DCP). Small
row counts split each row's keys over programs and merge the partial outputs by their LSEs (as trtllm-gen's
multi-CTA mode does). Kernels: slots_kernel6 (positions -> cache slots), nvfp4_sparse_attn_kernel6 (attention: one
program per row, head block and split), combine_kernel6 (splits > 1).

FMHA-nv phases 1-2. VLLM_SDSA_NVFP4_NATIVE_CFG (tuning, read once):
comma list of key=value overriding CFG below: deq (0 / 1), lacc (1 = per-key-slot FP32 row sums reduced once at the
end), mr (maxnreg, 0 = compiler's choice), sel / tab / ovl / ws (in-order select, post-broadcast table, decode / MMA
overlap, automatic warp specialization: nvfp4_sparse_attn_kernel6's SEL / TAB / OVL / WS), vpf (V scales of the
next tile prefetched, with tab 1), even (KV splits by each row's own key count), tail / occ (the rows of the last
partial wave of a one-program-per-row run split `tail` ways when they then fit in one wave of occ x SMs programs), ubn / unw / uns (block_n / warps / stages, one program per row), tbn (block_n
of <= 16-head rows), sbn / snw / sns (with KV splits), minsp (programs per SM before splitting).
"""
import os

import torch
import triton
import triton.language as tl

from flashinfer.sdsa._token_sparse_nvfp4 import FP8_NORMALIZATION_FACTOR, _e2m1x2_to_fp8

LOG2E = 1.4426950408889634
SIGN = tl.constexpr(-2139062144)  # 0x80808080
CFG = {"deq": 1, "lacc": 0, "mr": 0, "sel": 0, "tab": 0, "ovl": 0, "ws": 0, "vpf": 0, "even": 0, "tail": 0, "occ": 2,
       "ubn": 64, "unw": 8, "uns": 2, "tbn": 128, "sbn": 64, "snw": 8, "sns": 2, "minsp": 2}
for _kv in os.environ.get("VLLM_SDSA_NVFP4_NATIVE_CFG", "").split(","):
    if "=" in _kv:
        _k, _v = _kv.split("=", 1)
        if _k.strip() in CFG:
            CFG[_k.strip()] = int(_v)


@triton.jit
def _tab_words(sf):
    """FP32 block scales -> (lo, hi) int32: the FP8 E4M3 bytes production's conversion gives E2M1 magnitudes
    0, 0.5, 1, 1.5 (lo, byte c = code c) and 2, 3, 4, 6 (hi) under that scale. y1 = (1 x sf) / 6 and y3 = (3 x sf) / 6
    are production's own expression; 0.5 / 2 / 4 x y1 and 0.5 / 2 x y3 equal production's (mag x sf) / 6 exactly
    (mag x sf is exact and power-of-two scaling commutes with the rounding at these magnitudes); code 0 = 0 x y1
    keeps production's sign of zero and NaN."""
    y1 = sf / FP8_NORMALIZATION_FACTOR
    y3 = (sf * 3.0) / FP8_NORMALIZATION_FACTOR
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b16 a, b, c, d;
        .reg .f32 z, h1, h3, t2, t4, t6;
        mul.rn.f32 z, $2, 0f00000000;
        mul.rn.f32 h1, $2, 0f3F000000;
        mul.rn.f32 h3, $3, 0f3F000000;
        mul.rn.f32 t2, $2, 0f40000000;
        mul.rn.f32 t4, $2, 0f40800000;
        mul.rn.f32 t6, $3, 0f40000000;
        cvt.rn.satfinite.e4m3x2.f32 a, h1, z;
        cvt.rn.satfinite.e4m3x2.f32 b, h3, $2;
        cvt.rn.satfinite.e4m3x2.f32 c, $3, t2;
        cvt.rn.satfinite.e4m3x2.f32 d, t6, t4;
        mov.b32 $0, {a, b};
        mov.b32 $1, {c, d};
        }""",
        constraints="=r,=r,f,f",
        args=[y1, y3],
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _tab_words3(sf):
    """As _tab_words, plus the sign mask (0x80808080; 0 for NaN scales), with fewer multiplies: production's
    (mag x sf) / 6 compiles to x c, c = fl(1/6) = (1 + 2^-25) / 6, so for mag = 1.5, 3, 6 it is sf / 4, sf / 2, sf
    exactly (sf has 4 significant bits, the 2^-25 relative excess is below half an FP32 ulp); for mag = 0, 0.5, 2, 4
    it is 0 / 0.5 / 2 / 4 x y1 (exact scalings of production's y1 = sf / 6). The byte test covers the whole domain."""
    y1 = sf / FP8_NORMALIZATION_FACTOR
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b16 a, b, c, d;
        .reg .f32 z, h1, h3, t2, t4, y3;
        .reg .pred isn;
        mul.rn.f32 z, $3, 0f00000000;
        mul.rn.f32 h1, $3, 0f3F000000;
        mul.rn.f32 t2, $3, 0f40000000;
        mul.rn.f32 t4, $3, 0f40800000;
        mul.rn.f32 h3, $4, 0f3E800000;
        mul.rn.f32 y3, $4, 0f3F000000;
        cvt.rn.satfinite.e4m3x2.f32 a, h1, z;
        cvt.rn.satfinite.e4m3x2.f32 b, h3, $3;
        cvt.rn.satfinite.e4m3x2.f32 c, y3, t2;
        cvt.rn.satfinite.e4m3x2.f32 d, $4, t4;
        mov.b32 $0, {a, b};
        mov.b32 $1, {c, d};
        testp.notanumber.f32 isn, $4;
        selp.b32 $2, 0, 0x80808080, isn;
        }""",
        constraints="=r,=r,=r,f,f",
        args=[y1, sf],
        dtype=(tl.int32, tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _select4(packed, tlo, thi, smask):
    """packed uint8 (4 consecutive packed bytes = E2M1 codes of 8 consecutive dims, low nibble first) -> (even, odd)
    uint8: the FP8 bytes of each byte's low-nibble (even) and high-nibble (odd) dim. tlo / thi: the block's magnitude
    bytes (codes 0-3 / 4-7), smask: 0x80808080 (0 for NaN scales). prmt selects the magnitudes (nibble & 7), XOR
    applies the sign (nibble bit 3)."""
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b32 m, h, p0, p1, sg;
        and.b32 m, $2, 0x77777777;
        prmt.b32 p0, $3, $7, m;
        shr.u32 h, m, 16;
        prmt.b32 p1, $3, $7, h;
        prmt.b32 $0, p0, p1, 0x6420;
        prmt.b32 $1, p0, p1, 0x7531;
        shl.b32 sg, $2, 4;
        and.b32 sg, sg, $11;
        xor.b32 $0, $0, sg;
        and.b32 sg, $2, $11;
        xor.b32 $1, $1, sg;
        }""",
        constraints="=r,=r,r,r,r,r,r,r,r,r,r,r,r,r,r",
        args=[packed, tlo, thi, smask],
        dtype=(tl.uint8, tl.uint8),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _select4n(packed, tlo, thi, smask):
    """As _select4 but in dim order: (lo, hi) uint8 = the FP8 bytes of dims 0-3 / 4-7 of each group of 4 packed bytes
    (8 dims). Sign: an internal prmt sign-replicate of each nibble's bit 3, ANDed with the sign mask."""
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b32 m, h, a, g;
        and.b32 m, $2, 0x77777777;
        prmt.b32 $0, $3, $7, m;
        shr.u32 h, m, 16;
        prmt.b32 $1, $3, $7, h;
        shl.b32 a, $2, 4;
        prmt.b32 g, a, $2, 0xD9C8;
        and.b32 g, g, $11;
        xor.b32 $0, $0, g;
        prmt.b32 g, a, $2, 0xFBEA;
        and.b32 g, g, $11;
        xor.b32 $1, $1, g;
        }""",
        constraints="=r,=r,r,r,r,r,r,r,r,r,r,r,r,r,r",
        args=[packed, tlo, thi, smask],
        dtype=(tl.uint8, tl.uint8),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _scale_offsets(tok, blk, SWZ: tl.constexpr):
    if SWZ:
        return (tok[:, None] // 4 * 4 + blk[None, :] // 4) * 16 + blk[None, :] % 4 * 4 + tok[:, None] % 4
    else:
        return tok[:, None] * 16 + blk[None, :]


@triton.jit
def _side6(DATA, SF, Lut, PAGE_STRIDE, SF_PAGE_STRIDE, page, tok, live, BLOCK_N: tl.constexpr, SWZ: tl.constexpr,
           DEQ: tl.constexpr, SEL: tl.constexpr = 0, TAB: tl.constexpr = 0, sf_pre=None,
           HAS_PRE: tl.constexpr = False):
    """FP8 E4M3 [BLOCK_N, 256] of the selected tokens (production's bytes), zero where not live."""
    byte = tl.arange(0, 128)
    blk = tl.arange(0, 16)
    sf_ptr = SF + page[:, None] * SF_PAGE_STRIDE + _scale_offsets(tok, blk, SWZ)
    packed = tl.load(DATA + page[:, None] * PAGE_STRIDE + tok[:, None] * 128 + byte[None, :],
                     mask=live[:, None], other=0)
    if DEQ == 0:
        sf = tl.load(sf_ptr, mask=live[:, None], other=0.0).to(tl.float32)
        sf = tl.reshape(tl.broadcast_to(sf[:, :, None], (BLOCK_N, 16, 16)), (BLOCK_N, 256))
        return _e2m1x2_to_fp8(packed.to(tl.int32), sf, BLOCK_N, 256, tl.float8e4nv)
    if DEQ == 1 and TAB == 0:
        sf = tl.load(sf_ptr, mask=live[:, None], other=0.0).to(tl.float32)
        tlo, thi = _tab_words(sf)
        smask = tl.where(sf != sf, 0, SIGN)
    elif DEQ == 1:
        if TAB == 1:  # scales broadcast to the packed bytes' shape first: one layout conversion, table CSE'd
            if HAS_PRE:
                sf = sf_pre
            else:
                sf = tl.load(sf_ptr, mask=live[:, None], other=0.0)
            sf = tl.reshape(tl.broadcast_to(sf[:, :, None], (BLOCK_N, 16, 8)), (BLOCK_N, 128))
        else:  # TAB == 2: each packed byte loads its block's scale (same address 8x per block: merged loads)
            b128 = tl.arange(0, 128) // 8
            sf = tl.load(SF + page[:, None] * SF_PAGE_STRIDE + _scale_offsets(tok, b128, SWZ), mask=live[:, None],
                         other=0.0)
        tlo, thi, smask = _tab_words3(sf.to(tl.float32))
    else:
        sb = tl.load(sf_ptr, mask=live[:, None], other=0.0).to(tl.uint8, bitcast=True).to(tl.int32)
        w = tl.load(Lut + sb[:, :, None] * 4 + tl.arange(0, 4)[None, None, :])
        a, b = tl.split(tl.reshape(w, (BLOCK_N, 16, 2, 2)))
        tlo, smask = tl.split(a)
        thi, _ = tl.split(b)
    if TAB == 0 or DEQ == 2:
        tlo = tl.reshape(tl.broadcast_to(tlo[:, :, None], (BLOCK_N, 16, 8)), (BLOCK_N, 128))
        thi = tl.reshape(tl.broadcast_to(thi[:, :, None], (BLOCK_N, 16, 8)), (BLOCK_N, 128))
        smask = tl.reshape(tl.broadcast_to(smask[:, :, None], (BLOCK_N, 16, 8)), (BLOCK_N, 128))
    if SEL == 0:
        ev, od = _select4(packed, tlo, thi, smask)
        return tl.reshape(tl.join(ev, od), (BLOCK_N, 256)).to(tl.float8e4nv, bitcast=True)
    else:
        a, b = _select4n(packed, tlo, thi, smask)
        j = tl.join(tl.reshape(a, (BLOCK_N, 32, 4)), tl.reshape(b, (BLOCK_N, 32, 4)))
        return tl.reshape(tl.permute(j, (0, 1, 3, 2)), (BLOCK_N, 256)).to(tl.float8e4nv, bitcast=True)


@triton.jit
def slots_kernel6(Positions, POS_ROW, Lengths, Requests, BlockTable, TABLE_ROW, Slots,
                  TOP_K: tl.constexpr, PAGE: tl.constexpr, CHUNK: tl.constexpr, HAS_LENGTHS: tl.constexpr):
    """Slots[row, j] = block_table[request, key // PAGE] * PAGE + key % PAGE for the row's live keys, else -1;
    with lengths, chunks wholly past the row's length are skipped (the attention reads slots below it only)."""
    row = tl.program_id(0).to(tl.int64)
    c0 = tl.program_id(1) * CHUNK
    if HAS_LENGTHS:
        n = tl.load(Lengths + row)
    else:
        n = TOP_K
    if c0 < n:
        cols = c0 + tl.arange(0, CHUNK)
        key = tl.load(Positions + row * POS_ROW + cols)
        live = (key >= 0) & (cols < n)
        key = tl.maximum(key, 0)
        request = tl.load(Requests + row).to(tl.int64)
        page = tl.load(BlockTable + request * TABLE_ROW + key // PAGE, mask=live, other=0)
        tl.store(Slots + row * TOP_K + cols, tl.where(live, page * PAGE + key % PAGE, -1))


@triton.jit
def _tile_slots(Slots, Positions, POS_ROW, BlockTable, TABLE_ROW, row, req, cols, hi, TOP_K: tl.constexpr,
                PAGE: tl.constexpr, FUSED_SLOTS: tl.constexpr):
    if FUSED_SLOTS:
        key = tl.load(Positions + row * POS_ROW + cols, mask=cols < hi, other=-1)
        live = key >= 0
        key = tl.maximum(key, 0)
        pg = tl.load(BlockTable + req * TABLE_ROW + key // PAGE, mask=live, other=0)
        return tl.where(live, pg * PAGE + key % PAGE, -1)
    else:
        return tl.load(Slots + row * TOP_K + cols, mask=cols < hi, other=-1)


@triton.jit
def nvfp4_sparse_attn_kernel6(
    Q, Out, Lse, PartO, PartML,
    K, V, KS, VS, PAGE_STRIDE, SF_PAGE_STRIDE,
    Slots, Lengths, Positions, POS_ROW, Requests, BlockTable, TABLE_ROW, Lut, DbgK, DbgV,
    qk_scale_log2, out_scale,
    H: tl.constexpr, HB: tl.constexpr, TOP_K: tl.constexpr, PAGE: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_LENGTHS: tl.constexpr, HAS_LSE: tl.constexpr, V_SF_SWIZZLED: tl.constexpr,
    P_SCALE: tl.constexpr, SPLITS: tl.constexpr, DEQ: tl.constexpr, FUSED_SLOTS: tl.constexpr,
    DEBUG_KV: tl.constexpr, LACC: tl.constexpr, SEL: tl.constexpr = 0, TAB: tl.constexpr = 0,
    OVL: tl.constexpr = 0, WS: tl.constexpr = False, VPF: tl.constexpr = False, EVEN: tl.constexpr = False,
    TAIL: tl.constexpr = 0, R_MAIN=0, ROWS=0,
):
    if TAIL > 0:  # rows >= R_MAIN (the last, partial wave) are split TAIL ways; earlier rows run whole
        pid = tl.program_id(0)
        tail = pid >= R_MAIN
        t = tl.maximum(pid - R_MAIN, 0)
        row = tl.where(tail, R_MAIN + t // TAIL, pid).to(tl.int64)
        split = tl.where(tail, t % TAIL, 0)
        nsp = tl.where(tail, TAIL, 1)
        rows = ROWS
    else:
        row = tl.program_id(0).to(tl.int64)
        split = tl.program_id(2)
        rows = tl.num_programs(0)
        nsp = SPLITS
    heads = tl.program_id(1) * HB + tl.arange(0, HB)
    hmask = heads < H
    d = tl.arange(0, 256)
    qT = tl.load(Q + (row * H + heads[None, :]) * 256 + d[:, None], mask=hmask[None, :], other=0.0)
    if HAS_LENGTHS:
        count = tl.minimum(tl.load(Lengths + row), TOP_K)
    else:
        count = TOP_K
    if FUSED_SLOTS:
        req = tl.load(Requests + row).to(tl.int64)
    else:
        req = row
    if EVEN or TAIL > 0:  # split the row's own keys evenly (count, not TOP_K: DCP4 rows keep ~1/4 of TOP_K)
        per = ((count + nsp - 1) // nsp + BLOCK_N - 1) // BLOCK_N * BLOCK_N
    else:
        per = (TOP_K // SPLITS + BLOCK_N - 1) // BLOCK_N * BLOCK_N
    lo = split * per
    hi = tl.minimum(lo + per, count)
    m_i = tl.full([HB], float("-inf"), tl.float32)
    l_i = tl.zeros([HB], tl.float32)
    accT = tl.zeros([256, HB], tl.float32)
    if LACC:
        l_acc = tl.zeros([BLOCK_N, HB], tl.float32)
    cols = lo + tl.arange(0, BLOCK_N)
    slot = _tile_slots(Slots, Positions, POS_ROW, BlockTable, TABLE_ROW, row, req, cols, hi, TOP_K, PAGE,
                       FUSED_SLOTS)
    if OVL == 2:  # K of the first tile decoded ahead; each iteration decodes the next tile's K after its P.V MMA
        live = slot >= 0
        sl = tl.maximum(slot, 0).to(tl.int64)
        page = sl // PAGE
        tok = sl % PAGE
        k = _side6(K, KS, Lut, PAGE_STRIDE, SF_PAGE_STRIDE, page, tok, live, BLOCK_N, False, DEQ, SEL, TAB)
    blk16 = tl.arange(0, 16)
    if VPF:  # V scales of the first tile; each iteration loads the next tile's (the swizzled V scales are byte
        #      gathers that Triton does not pipeline: without this their latency sits inside every iteration)
        live0 = slot >= 0
        sl0 = tl.maximum(slot, 0).to(tl.int64)
        sfv = tl.load(VS + (sl0 // PAGE)[:, None] * SF_PAGE_STRIDE + _scale_offsets(sl0 % PAGE, blk16, V_SF_SWIZZLED),
                      mask=live0[:, None], other=0.0)
    for start in tl.range(lo, hi, BLOCK_N, warp_specialize=WS):
        if OVL != 2:
            live = slot >= 0
            sl = tl.maximum(slot, 0).to(tl.int64)
            page = sl // PAGE
            tok = sl % PAGE
        ncols = start + BLOCK_N + tl.arange(0, BLOCK_N)
        slot = _tile_slots(Slots, Positions, POS_ROW, BlockTable, TABLE_ROW, row, req, ncols, hi, TOP_K, PAGE,
                           FUSED_SLOTS)
        if VPF:
            live_n = slot >= 0
            sl_n = tl.maximum(slot, 0).to(tl.int64)
            sfv_n = tl.load(VS + (sl_n // PAGE)[:, None] * SF_PAGE_STRIDE
                            + _scale_offsets(sl_n % PAGE, blk16, V_SF_SWIZZLED), mask=live_n[:, None], other=0.0)
        if OVL != 2:
            k = _side6(K, KS, Lut, PAGE_STRIDE, SF_PAGE_STRIDE, page, tok, live, BLOCK_N, False, DEQ, SEL, TAB)
        sT = tl.dot(k, qT)                                    # [BLOCK_N, HB]
        if OVL != 0:  # V decoded while the Q.K MMA runs
            if VPF:
                v = _side6(V, VS, Lut, PAGE_STRIDE, SF_PAGE_STRIDE, page, tok, live, BLOCK_N, V_SF_SWIZZLED, DEQ,
                           SEL, TAB, sfv, True)
            else:
                v = _side6(V, VS, Lut, PAGE_STRIDE, SF_PAGE_STRIDE, page, tok, live, BLOCK_N, V_SF_SWIZZLED, DEQ,
                           SEL, TAB)
        sT = tl.where(live[:, None], sT * qk_scale_log2, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sT, 0))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_use)
        p = tl.exp2(sT - m_use[None, :])
        if LACC:
            l_acc = l_acc * alpha[None, :] + p                # row sums per key slot, reduced once at the end
        else:
            l_i = l_i * alpha + tl.sum(p, 0)
        p8 = (p * P_SCALE).to(tl.float8e4nv)                  # [BLOCK_N, HB]
        if OVL == 0:
            if VPF:
                v = _side6(V, VS, Lut, PAGE_STRIDE, SF_PAGE_STRIDE, page, tok, live, BLOCK_N, V_SF_SWIZZLED, DEQ,
                           SEL, TAB, sfv, True)
            else:
                v = _side6(V, VS, Lut, PAGE_STRIDE, SF_PAGE_STRIDE, page, tok, live, BLOCK_N, V_SF_SWIZZLED, DEQ,
                           SEL, TAB)
        if DEBUG_KV:
            kc = start + tl.arange(0, BLOCK_N)
            dd = tl.arange(0, 256)
            dptr = (row * TOP_K + kc[:, None]) * 512 + dd[None, :]
            tl.store(DbgK + dptr, k.to(tl.uint8, bitcast=True), mask=live[:, None])
            tl.store(DbgK + dptr + 256, v.to(tl.uint8, bitcast=True), mask=live[:, None])
        accT = tl.dot(tl.trans(v), p8, accT * alpha[None, :])  # [256, HB]
        m_i = m_new
        if VPF:
            sfv = sfv_n
        if OVL == 2:
            live = slot >= 0
            sl = tl.maximum(slot, 0).to(tl.int64)
            page = sl // PAGE
            tok = sl % PAGE
            k = _side6(K, KS, Lut, PAGE_STRIDE, SF_PAGE_STRIDE, page, tok, live, BLOCK_N, False, DEQ, SEL, TAB)
    if LACC:
        l_i = tl.sum(l_acc, 0)
    has = l_i > 0
    if TAIL > 0:
        whole = nsp == 1
        inv = tl.where(has, tl.where(whole, out_scale, 1.0) / tl.where(has, l_i, 1.0), 0.0)
        if whole:
            tl.store(Out + (row * H + heads[None, :]) * 256 + d[:, None], (accT * inv[None, :]).to(tl.bfloat16),
                     mask=hmask[None, :])
            if HAS_LSE:
                lse = tl.where(has, m_i + tl.log2(tl.where(has, l_i, 1.0)), float("-inf"))
                tl.store(Lse + row * H + heads, lse, mask=hmask)
        else:
            tl.store(PartO + ((split * rows + row) * H + heads[None, :]) * 256 + d[:, None], accT * inv[None, :],
                     mask=hmask[None, :])
            mrow = PartML + ((split * rows + row) * H + heads) * 2
            tl.store(mrow, m_i, mask=hmask)
            tl.store(mrow + 1, l_i, mask=hmask)
    elif SPLITS == 1:
        inv = tl.where(has, out_scale / tl.where(has, l_i, 1.0), 0.0)
        tl.store(Out + (row * H + heads[None, :]) * 256 + d[:, None], (accT * inv[None, :]).to(tl.bfloat16),
                 mask=hmask[None, :])
        if HAS_LSE:
            lse = tl.where(has, m_i + tl.log2(tl.where(has, l_i, 1.0)), float("-inf"))
            tl.store(Lse + row * H + heads, lse, mask=hmask)
    else:
        inv = tl.where(has, 1.0 / tl.where(has, l_i, 1.0), 0.0)
        tl.store(PartO + ((split * rows + row) * H + heads[None, :]) * 256 + d[:, None], accT * inv[None, :],
                 mask=hmask[None, :])
        mrow = PartML + ((split * rows + row) * H + heads) * 2
        tl.store(mrow, m_i, mask=hmask)
        tl.store(mrow + 1, l_i, mask=hmask)


@triton.jit
def combine_tail_kernel6(PartO, PartML, Out, Lse, out_scale, ROW0, ROWS, H: tl.constexpr, SPLITS: tl.constexpr,
                         HAS_LSE: tl.constexpr):
    """combine_kernel6 for rows ROW0 + program_id(0) of a ROWS-row partial buffer (the tail-split rows)."""
    row = (ROW0 + tl.program_id(0)).to(tl.int64)
    h = tl.program_id(1)
    rows = ROWS
    d = tl.arange(0, 256)
    sp = tl.arange(0, SPLITS)
    ml = PartML + ((sp * rows + row) * H + h) * 2
    m = tl.load(ml)
    l = tl.load(ml + 1)
    M = tl.max(m, 0)
    Mu = tl.where(M == float("-inf"), 0.0, M)
    w = tl.where(l > 0, l * tl.exp2(m - Mu), 0.0)
    W = tl.sum(w, 0)
    o = tl.load(PartO + ((sp[:, None] * rows + row) * H + h) * 256 + d[None, :])
    acc = tl.sum(o * w[:, None], 0)
    inv = tl.where(W > 0, out_scale / tl.where(W > 0, W, 1.0), 0.0)
    tl.store(Out + (row * H + h) * 256 + d, (acc * inv).to(tl.bfloat16))
    if HAS_LSE:
        tl.store(Lse + row * H + h, tl.where(W > 0, Mu + tl.log2(tl.where(W > 0, W, 1.0)), float("-inf")))


@triton.jit
def combine_kernel6(PartO, PartML, Out, Lse, out_scale, H: tl.constexpr, SPLITS: tl.constexpr,
                    HAS_LSE: tl.constexpr):
    """LSE-weighted merge of the splits' partial outputs (FP32) -> BF16 out (+ base-2 LSE)."""
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    rows = tl.num_programs(0)
    d = tl.arange(0, 256)
    sp = tl.arange(0, SPLITS)
    ml = PartML + ((sp * rows + row) * H + h) * 2
    m = tl.load(ml)
    l = tl.load(ml + 1)
    M = tl.max(m, 0)
    Mu = tl.where(M == float("-inf"), 0.0, M)
    w = tl.where(l > 0, l * tl.exp2(m - Mu), 0.0)
    W = tl.sum(w, 0)
    o = tl.load(PartO + ((sp[:, None] * rows + row) * H + h) * 256 + d[None, :])
    acc = tl.sum(o * w[:, None], 0)
    inv = tl.where(W > 0, out_scale / tl.where(W > 0, W, 1.0), 0.0)
    tl.store(Out + (row * H + h) * 256 + d, (acc * inv).to(tl.bfloat16))
    if HAS_LSE:
        tl.store(Lse + row * H + h, tl.where(W > 0, Mu + tl.log2(tl.where(W > 0, W, 1.0)), float("-inf")))


def nvfp4_native_decode(q, kv, kv_sf, positions, requests, block_table, bmm1_scale, bmm2_scale, out,
                        lengths=None, lse=None, top_k=None, v_sf_swizzled=True, p_scale=448.0,
                        block_n=64, num_warps=8, num_stages=2, heads_per_program=None, splits=1,
                        slots=None, part=None, deq=None, lacc=None, maxnreg=None):
    sel, tab, ovl, ws, vpf = CFG["sel"], CFG["tab"], CFG["ovl"], CFG["ws"], CFG["vpf"]
    even, tail = CFG["even"], CFG["tail"]
    """Attention of q's rows ([rows, H, 256] FP8 E4M3) over their selected NVFP4 K/V tokens into out ([rows, H,
    256] BF16), optional base-2 LSE ([rows, H] FP32). kv = (K, V) data views [pages, 1, PAGE, 128] uint8, kv_sf = (K,
    V) scale views [pages, 1, PAGE, 16] FP8 (V swizzled); positions [rows, >= top_k] int32 (valid keys first, then
    -1, or a valid prefix of `lengths`); requests [rows] int32 = each row's block-table row; bmm1 / bmm2 as given to
    trtllm-gen over today's FP8 rows (x6 included). Buffers: slots int32 [rows, top_k]; part = (FP32 [splits, rows,
    H, 256], FP32 [splits, rows, H, 2]) when splits > 1 (allocated if not given). deq / lacc / maxnreg default to
    CFG. Graph safe."""
    rows, H, D = q.shape
    k, v = kv
    ks, vs = kv_sf
    top_k = positions.shape[1] if top_k is None else top_k
    if rows == 0:
        return out
    deq = CFG["deq"] if deq is None else deq
    lacc = CFG["lacc"] if lacc is None else lacc
    maxnreg = CFG["mr"] if maxnreg is None else maxnreg
    dev = q.device
    if slots is None:
        slots = torch.empty((rows, top_k), dtype=torch.int32, device=dev)
    chunk = min(1024 if lengths is None else 512, top_k)
    slots_kernel6[(rows, top_k // chunk)](positions, positions.stride(0),
                                          lengths if lengths is not None else requests, requests, block_table,
                                          block_table.stride(0), slots, TOP_K=top_k, PAGE=k.shape[2],
                                          CHUNK=chunk, HAS_LENGTHS=lengths is not None, num_warps=4)
    r_main = rows
    if tail and splits == 1:
        slots_gpu = CFG["occ"] * torch.cuda.get_device_properties(dev).multi_processor_count
        rem = rows % slots_gpu
        if 0 < rem and rem * tail <= slots_gpu:
            r_main = rows - rem
    use_tail = r_main < rows
    nparts = tail if use_tail else splits
    if nparts > 1 and (part is None or part[0].shape[0] < nparts):
        part = (torch.empty((nparts, rows, H, 256), dtype=torch.float32, device=dev),
                torch.empty((nparts, rows, H, 2), dtype=torch.float32, device=dev))
    hb = heads_per_program or max(16, triton.next_power_of_2(H))
    grid = ((r_main + (rows - r_main) * tail) if use_tail else rows, triton.cdiv(H, hb), 1 if use_tail else splits)
    po, pml = part if nparts > 1 else (out, out)
    nvfp4_sparse_attn_kernel6[grid](
        q, out, lse if lse is not None else out, po, pml,
        k, v, ks, vs, k.stride(0), ks.stride(0),
        slots, lengths if lengths is not None else requests,
        positions, positions.stride(0), requests, block_table, block_table.stride(0),
        requests, requests, requests,
        float(bmm1_scale) * LOG2E, float(bmm2_scale) / p_scale,
        H=H, HB=hb, TOP_K=top_k, PAGE=k.shape[2], BLOCK_N=block_n,
        HAS_LENGTHS=lengths is not None, HAS_LSE=lse is not None and splits == 1, V_SF_SWIZZLED=v_sf_swizzled,
        P_SCALE=float(p_scale), SPLITS=splits, DEQ=deq, FUSED_SLOTS=False, DEBUG_KV=False, LACC=bool(lacc),
        SEL=sel, TAB=tab, OVL=ovl, WS=bool(ws), VPF=bool(vpf) and tab == 1 and deq == 1, EVEN=bool(even),
        TAIL=tail if use_tail else 0, R_MAIN=r_main, ROWS=rows, num_warps=num_warps, num_stages=num_stages,
        **({"maxnreg": maxnreg} if maxnreg else {}),
    )
    if use_tail:
        combine_tail_kernel6[(rows - r_main, H)](po, pml, out, lse if lse is not None else out,
                                                 float(bmm2_scale) / p_scale, r_main, rows, H=H, SPLITS=tail,
                                                 HAS_LSE=lse is not None, num_warps=4)
    elif splits > 1:
        combine_kernel6[(rows, H)](po, pml, out, lse if lse is not None else out, float(bmm2_scale) / p_scale,
                                   H=H, SPLITS=splits, HAS_LSE=lse is not None, num_warps=4)
    return out


def launch_config(heads: int, rows: int, sms: int) -> tuple[int, int, int, int]:
    """(BLOCK_N, num_warps, num_stages, splits) per run ([internal] on GB300): one program per row while the rows
    fill the GPU (>= CFG minsp programs per SM), else 2-16 KV splits."""
    splits = 1
    while splits < 16 and rows * splits < CFG["minsp"] * sms:
        splits *= 2
    if splits == 1:
        return (CFG["tbn"] if heads <= 16 else CFG["ubn"]), CFG["unw"], CFG["uns"], 1
    return CFG["sbn"], CFG["snw"], CFG["sns"], splits


def scratch_views(slots_scratch: torch.Tensor, part_scratch: torch.Tensor, rows: int, top_k: int, heads: int,
                  splits: int):
    """slots int32 [rows, top_k] from an int32 scratch, and (PartO, PartML) FP32 views of a byte scratch."""
    slots = slots_scratch.view(-1)[: rows * top_k].view(rows, top_k)
    if splits == 1 and CFG["tail"]:
        splits = CFG["tail"]  # room for a tail split's partials (decided per launch in nvfp4_native_decode)
    if splits == 1:
        return slots, None
    flat = part_scratch.view(torch.uint8).view(-1)
    n_o, n_ml = splits * rows * heads * 256, splits * rows * heads * 2
    f32 = flat[: 4 * (n_o + n_ml)].view(torch.float32)
    return slots, (f32[:n_o].view(splits, rows, heads, 256), f32[n_o:].view(splits, rows, heads, 2))
