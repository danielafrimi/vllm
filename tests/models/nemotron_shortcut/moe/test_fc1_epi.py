# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_NM4_MOE_FC1 (fc1_epi.py): exactness of the pre-FC2 epilogue rewrites.

1. ops (Triton inline PTX, the instructions the CuTe-DSL epilogue emits):
   - p2div, exhaustive over all 2^32 FP32 inputs: div.full.f32(v, 16) vs
     mul.rn.f32(v, 0.0625); and div.full(1, 16) == 0.0625;
   - bfch, exhaustive over all 2^32 FP32 inputs y: FlashInfer's chain
     bf16(max(bf16(y), 0)^2) (cvt, widen, max.f32, mul.rn.f32, cvt) vs the packed
     cvt.rn.bf16x2 / max.bf16x2 / mul.rn.bf16x2 step; mismatches counted over all
     y and over |y| >= 2^-60 (that one must be 0);
   - afold, 2^28 random (v, alpha) pairs over the whole FP32 range: bf16(v * alpha)
     then div.full(., 16) vs bf16(v * (alpha * 0.0625)); mismatches counted in the
     domain 2^-120 <= |v * alpha| < 2^127 (must be 0), and outside it (the subnormal
     end and the overflow end, where bf16(v * alpha) is inf but v * alpha / 16 is
     not; the epilogue never gets there: |acc * alpha| < 1e5 for FP4 x E4M3 at the model's K).
2. GEMM1 (FlashInfer's gather grouped GEMM with the pre-FC2 epilogue), today's
   kernel vs the patched one, on random NVFP4 weights at the model's shapes
   (experts, top-k, hidden and N per TP rank from NM4_TEST_FC1_SHAPE), every T in --tokens with uniform and
   skewed routing: FP4 bytes and E4M3 scale bytes of every valid row bitwise
   equal; CUDA-graph replay == eager for the patched kernel.
Run as a script (one GPU): prints `UNIT: PASS` or `UNIT: FAIL` last; --json
writes the results. Deletes nothing.
"""

import argparse
import importlib
import json
import os
import sys

import torch

E, TOPK, HID, N_TP = (int(v) for v in os.environ.get("NM4_TEST_FC1_SHAPE", "256,8,1024,2048").split(","))
CLAMP = 16.0
WRAPPER = "flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion"
# FlashInfer's chain for one value (lane = upper half): round, widen, relu, square, round, widen.
ORIG_CHAIN = ("{ .reg .b32 p, q; .reg .f32 r, s; cvt.rn.bf16x2.f32 p, $1, $1; and.b32 r, p, 0xffff0000; "
              "max.f32 r, r, 0f00000000; mul.rn.f32 s, r, r; cvt.rn.bf16x2.f32 q, s, s; "
              "and.b32 $0, q, 0xffff0000; }")


def bfch_one_lane(asm2: str) -> str:
    """fc1_epi.BFCH_ASM for one value in both lanes, returning the upper lane's bits."""
    a = asm2.replace("cvt.rn.bf16x2.f32 p, $3, $2", "cvt.rn.bf16x2.f32 p, $1, $1")
    a = a.replace("shl.b32 $0, p, 16; and.b32 $1, p, 0xffff0000;", "and.b32 $0, p, 0xffff0000;")
    assert "$2" not in a and "$3" not in a and "max.bf16x2" in a and "mul.rn.bf16x2" in a, a
    return a


# ---------------------------------------------------------------- 1. ops
_OPS_SRC = """
import triton
import triton.language as tl


@triton.jit
def k_all(base, cnt_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    u = (base + pid * BLOCK + tl.arange(0, BLOCK)).to(tl.uint32)
    x = u.to(tl.float32, bitcast=True)
    notnan = x == x
    big = tl.abs(x) >= 8.673617379884035e-19  # 2^-60
    dv = tl.inline_asm_elementwise("div.full.f32 $0, $1, 0f41800000;", "=r,f", [x],
                                   dtype=tl.uint32, is_pure=True, pack=1)
    mr = tl.inline_asm_elementwise(@MUL@, "=r,f", [x], dtype=tl.uint32, is_pure=True, pack=1)
    oc = tl.inline_asm_elementwise(@ORIG@, "=r,f", [x], dtype=tl.uint32, is_pure=True, pack=1)
    nc = tl.inline_asm_elementwise(@NEW@, "=r,f", [x], dtype=tl.uint32, is_pure=True, pack=1)
    tl.atomic_add(cnt_ptr + 0, tl.sum(((dv != mr) & notnan).to(tl.int32), axis=0))
    tl.atomic_add(cnt_ptr + 1, tl.sum(((oc != nc) & notnan).to(tl.int32), axis=0))
    tl.atomic_add(cnt_ptr + 2, tl.sum(((oc != nc) & notnan & big).to(tl.int32), axis=0))


@triton.jit
def k_one(out_ptr):
    one = tl.full((1,), 1.0, tl.float32)
    r = tl.inline_asm_elementwise("div.full.f32 $0, $1, 0f41800000;", "=f,f", [one],
                                  dtype=tl.float32, is_pure=True, pack=1)
    tl.store(out_ptr + tl.arange(0, 1), r)


@triton.jit
def k_fold(v_ptr, a_ptr, cnt_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(v_ptr + offs)
    a = tl.load(a_ptr + offs)
    va = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [v, a], dtype=tl.float32,
                                   is_pure=True, pack=1)
    b = tl.inline_asm_elementwise("{ .reg .b32 p; cvt.rn.bf16x2.f32 p, $1, $1; and.b32 $0, p, 0xffff0000; }",
                                  "=f,f", [va], dtype=tl.float32, is_pure=True, pack=1)
    orig = tl.inline_asm_elementwise("div.full.f32 $0, $1, 0f41800000;", "=r,f", [b],
                                     dtype=tl.uint32, is_pure=True, pack=1)
    a2 = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, 0f3D800000;", "=f,f", [a], dtype=tl.float32,
                                   is_pure=True, pack=1)
    va2 = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [v, a2], dtype=tl.float32,
                                    is_pure=True, pack=1)
    new = tl.inline_asm_elementwise("{ .reg .b32 p; cvt.rn.bf16x2.f32 p, $1, $1; and.b32 $0, p, 0xffff0000; }",
                                    "=r,f", [va2], dtype=tl.uint32, is_pure=True, pack=1)
    ok = va == va
    lo = tl.abs(va) >= 7.52316384526264e-37  # 2^-120
    hi = tl.abs(va) < 1.7014118346046923e+38  # 2^127: below BF16 / FP32 overflow
    dom = lo & hi
    tl.atomic_add(cnt_ptr + 0, tl.sum(((orig != new) & ok & dom).to(tl.int32), axis=0))
    tl.atomic_add(cnt_ptr + 1, tl.sum(((orig != new) & ok & (~lo)).to(tl.int32), axis=0))
    tl.atomic_add(cnt_ptr + 2, tl.sum(((orig != new) & ok & (~hi)).to(tl.int32), axis=0))
"""


def _ops_module():
    """Triton kernels with the PTX strings as literals (Triton reads the source from a file)."""
    import importlib.util
    import os
    import tempfile
    from vllm.models.nemotron_shortcut.nvidia.moe import fc1_epi
    src = (_OPS_SRC.replace("@MUL@", repr(fc1_epi.MUL_RN_ASM.replace("$2", "0f3D800000")))
           .replace("@ORIG@", repr(ORIG_CHAIN)).replace("@NEW@", repr(bfch_one_lane(fc1_epi.BFCH_ASM))))
    d = tempfile.mkdtemp(prefix="fc1_epi_ops_")
    path = os.path.join(d, "fc1_epi_ops.py")
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("fc1_epi_ops", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ops_checks(chunk_log2: int = 28) -> dict:
    m = _ops_module()
    cnt = torch.zeros(3, dtype=torch.int32, device="cuda")
    BLOCK = 1024
    n = 1 << chunk_log2
    for base in range(0, 1 << 32, n):
        m.k_all[(n // BLOCK,)](base, cnt, BLOCK=BLOCK)
    one = torch.zeros(1, dtype=torch.float32, device="cuda")
    m.k_one[(1,)](one)
    fc = torch.zeros(3, dtype=torch.int32, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(231)
    for _ in range(8):
        k = 1 << 25
        # v: random sign / exponent / mantissa over the finite range; alpha > 0 over 2^-40 .. 2^10
        bits = torch.randint(0, 1 << 31, (k,), device="cuda", generator=g, dtype=torch.int64) % 0x7F800000
        bits = bits | (torch.randint(0, 2, (k,), device="cuda", generator=g, dtype=torch.int64) << 31)
        v = bits.to(torch.int32).view(torch.float32).contiguous()
        a = torch.exp2(torch.empty(k, device="cuda").uniform_(-40, 10, generator=g)).float().contiguous()
        m.k_fold[(k // BLOCK,)](v, a, fc, BLOCK=BLOCK)
    torch.cuda.synchronize()
    c, f = cnt.tolist(), fc.tolist()
    return dict(p2div_vs_div=c[0], bfch_all=c[1], bfch_ge_2m60=c[2], div_1_16=one.item(),
                afold_in_domain=f[0], afold_below_2m120=f[1], afold_overflow_2p127=f[2],
                ok_p2div=(c[0] == 0 and one.item() == 0.0625), ok_bfch=(c[2] == 0), ok_afold=(f[0] == 0))


def ops_ok(r: dict, opts) -> bool:
    """The op checks the selected options rely on."""
    ok = True
    if "p2div" in opts or "afold" in opts:
        ok &= r["ok_p2div"]
    if "afold" in opts:
        ok &= r["ok_afold"]
    if "bfch" in opts:
        ok &= r["ok_bfch"]
    return bool(ok)


# ---------------------------------------------------------------- 2. GEMM1, today's kernel vs the patched one
def _layer(dev, seed):
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
    g = torch.Generator(device=dev).manual_seed(seed)
    w1 = torch.randint(0, 256, (E, N_TP, HID // 2), dtype=torch.uint8, device=dev, generator=g)
    sf = torch.randint(0x28, 0x48, (E * N_TP, HID // 16), dtype=torch.uint8, device=dev, generator=g)
    sf1 = convert_sf_to_mma_layout(sf.view(torch.float8_e4m3fn), N_TP, HID, num_groups=E)
    alpha1 = (torch.rand(E, device=dev, generator=g) * 0.02 + 0.002).float().contiguous()
    scale2 = torch.full((E,), 0.5, device=dev).contiguous()
    return dict(w1=w1, sf1=sf1, alpha1=alpha1, scale2=scale2)


def _tokens(T, dev, seed, skew):
    from flashinfer import fp4_quantize
    g = torch.Generator(device=dev).manual_seed(seed)
    xb = torch.randn(T, HID, device=dev, generator=g) * 4.0
    xb[:, ::97] *= 8.0
    xb[:, 3::89] = 0.0
    x, x_sf = fp4_quantize(xb.bfloat16(), torch.tensor([1.0], device=dev), is_sf_swizzled_layout=False)
    x_sf = x_sf.view(torch.float8_e4m3fn).reshape(T, HID // 16).contiguous()
    if skew:
        # a few very hot experts plus a long tail, like captured real routing
        pop = torch.rand(E, device=dev, generator=g) ** 6 + 1e-3
        pop[torch.randperm(E, device=dev, generator=g)[:4]] = 50.0
        ids = torch.multinomial(pop.expand(T, E).contiguous(), TOPK, replacement=False, generator=g).int()
    else:
        ids = torch.rand(T, E, device=dev, generator=g).topk(TOPK, dim=1).indices.int()
    w = (torch.rand(T, TOPK, device=dev, generator=g) * 0.4 + 0.01).float()
    w[::7, 0] = 0.0  # zero route weights: the epilogue must still write the row's zeros
    return x.contiguous(), x_sf, ids.contiguous(), w.contiguous()


def _gemm1(L, x, x_sf, ids, w, s, zero_out, clamp):
    from flashinfer.tllm_enums import ActivationType
    W = importlib.import_module(WRAPPER)
    return W.blockscaled_contiguous_gather_grouped_gemm_act_fusion(
        a=x, b=L["w1"], a_scale=x_sf.unsqueeze(-1), b_scale=L["sf1"], alpha=L["alpha1"],
        tile_idx_to_expert_idx=s[0], tile_idx_to_mn_limit=s[1], token_id_mapping=s[3],
        num_non_exiting_tiles=s[5], global_scale=L["scale2"], topk=TOPK, a_dtype="float4_e2m1fn",
        b_dtype="float4_e2m1fn", sf_dtype="float8_e4m3fn", c_dtype="float4_e2m1fn", sf_vec_size=16,
        quantize_output=True, mma_tiler_mn=(128, 128), cluster_shape_mn=(1, 1), enable_pdl=False,
        activation_type=ActivationType.ClampedRelu2.value, gated=False, clamped_relu2_limit=clamp,
        routing_weights=w.reshape(-1), zero_output=zero_out)


def _valid(q, sf, inv):
    rows = torch.sort(inv.flatten().long()).values
    rows = rows[rows >= 0]
    kb = N_TP // 16
    kt = (kb + 3) // 4
    r = rows[:, None]
    b = torch.arange(kb, device=q.device)[None, :]
    idx = ((r // 128) * kt + b // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + b % 4
    return q.view(torch.uint8)[rows].clone(), sf.view(torch.uint8).flatten()[idx].clone()


def gemm1_check(opts, tokens, seed=7) -> list[dict]:
    from flashinfer.fused_moe.cute_dsl.moe_utils import moe_sort
    from vllm.models.nemotron_shortcut.nvidia.moe import fc1_epi
    dev = torch.device("cuda")
    W = importlib.import_module(WRAPPER)
    L = _layer(dev, seed)
    clamp = torch.tensor([CLAMP], device=dev)
    cases = []
    for T in tokens:
        for skew in (False, True):
            x, x_sf, ids, w = _tokens(T, dev, seed + T + int(skew), skew)
            s = moe_sort(token_selected_experts=ids, token_final_scales=w, num_experts=E, top_k=TOPK,
                         local_expert_offset=0, num_local_experts=E, tile_tokens_dim=128, enable_pdl=False)
            cases.append((T, skew, x, x_sf, ids, w, s, torch.zeros(T, HID, dtype=torch.bfloat16, device=dev)))
    assert fc1_epi.installed() is None, "patch already installed in this process"
    base = []
    for c in cases:
        q, qsf = _gemm1(L, c[2], c[3], c[4], c[5], c[6], c[7], clamp)
        base.append(_valid(q, qsf, c[6][2]))
    got = fc1_epi.install(opts, CLAMP)
    assert got == opts, (got, opts)
    assert not W._gather_kernel_cache, "install() must clear the compile cache"
    out = []
    for c, b in zip(cases, base):
        T, skew = c[0], c[1]
        q, qsf = _gemm1(L, c[2], c[3], c[4], c[5], c[6], c[7], clamp)
        torch.cuda.synchronize()
        v = _valid(q, qsf, c[6][2])
        qd = int((v[0] != b[0]).sum().item())
        sd = int((v[1] != b[1]).sum().item())
        g = torch.cuda.CUDAGraph()
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            _gemm1(L, c[2], c[3], c[4], c[5], c[6], c[7], clamp)
        torch.cuda.current_stream().wait_stream(st)
        with torch.cuda.graph(g):
            gq, gsf = _gemm1(L, c[2], c[3], c[4], c[5], c[6], c[7], clamp)
        g.replay()
        torch.cuda.synchronize()
        gv = _valid(gq, gsf, c[6][2])
        ge = bool(torch.equal(gv[0], v[0]) and torch.equal(gv[1], v[1]))
        out.append(dict(T=T, skew=skew, rows=int(b[0].shape[0]), q_diff=qd, sf_diff=sd, graph_eq_eager=ge,
                        ok=(qd == 0 and sd == 0 and ge)))
        del g
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opts", default="p2div,afold,pk,bfch")
    ap.add_argument("--tokens", default="6,240,1440,3584,5376,8192")
    ap.add_argument("--skip-ops", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    from vllm.models.nemotron_shortcut.nvidia.moe import fc1_epi
    res = {"opts": a.opts}
    ok = True
    # parse / guards (CPU)
    assert fc1_epi.parse("") == () and fc1_epi.parse("pk, p2div") == ("p2div", "pk")
    try:
        fc1_epi.parse("p2div,bogus")
        ok = False
        print("[fc1] FAIL parse accepted an unknown option")
    except ValueError:
        pass
    assert fc1_epi._is_power_of_two(16.0) and not fc1_epi._is_power_of_two(12.0)
    opts = fc1_epi.parse(a.opts)
    if not a.skip_ops:
        r = ops_checks()
        r["ok"] = ops_ok(r, opts)
        res["ops"] = r
        print("[fc1] ops", json.dumps(r))
        ok &= r["ok"]
    cases = gemm1_check(opts, [int(t) for t in a.tokens.split(",")])
    res["gemm1"] = cases
    for c in cases:
        print("[fc1] gemm1", json.dumps(c))
        ok &= c["ok"]
    res["pass"] = bool(ok)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    print("UNIT: PASS" if ok else "UNIT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
