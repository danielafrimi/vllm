# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_NM4_RQ=fc2_q8 (resid_quant.fc2_norm_quant_project): the MoE's routed
output transform runs RMSNorm + the latent fc2's static FP8 input quant as one
kernel, vLLM's rms_norm_static_fp8_quant.

Today's bytes come from two kernels: vLLM's C rms_norm (vllm_c, the IR priority
the transform sets) and Inductor's compiled QuantFP8 (static, per tensor),
copied verbatim below from r2's compile cache (as test_resid_quant.py's ref_q8).
The fused op must write the same FP8 bytes, eager and in a CUDA graph.

pytest: GPU checks on a GPU. Script: ``python test_latent_q.py --json out``
also times both (CUDA graphs of 24 calls) at the A shapes.
"""

import json
import os
import statistics
import sys

import pytest
import torch

from vllm.triton_utils import tl, triton

H = int(os.environ.get("NM4_TEST_LATENT", "1024"))  # moe_latent_size
TS = (1, 2, 3, 7, 16, 128, 240, 241, 255, 256, 1440, 1536, 2048, 3584, 5376, 8192)
SCALES = (9.0 / 448.0, 0.0123, 0.0371, 0.5, 1.7, 1e-3)
EPS = 1e-5
# The checkpoint's latent fc2 static input scales (float32 bits, one per MoE layer), read from
# NM4_TEST_FC2_SCALES (comma-separated hex); the checkpoint check is empty when it is unset.
CKPT_FC2_SCALES = tuple(s for s in os.environ.get("NM4_TEST_FC2_SCALES", "").split(",") if s)


# The static FP8 quant (QuantFP8.forward_native, PER_TENSOR, as compiled).
@triton.jit
def triton_poi_fused__to_copy_clamp_mul_reciprocal_0(
    in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK: tl.constexpr
):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x2), xmask).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (0))
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK])
    tmp1 = tmp0.to(tl.float32)
    tmp4 = tl.full([1], 1.0, tl.float32)
    tmp5 = (tmp4 / tmp3)
    tmp6 = tmp1 * tmp5
    tmp7 = tl.full([1], -448.0, tl.float32)
    tmp8 = tl.maximum(tmp6, tmp7, tl.PropagateNan.ALL)
    tmp9 = tl.full([1], 448.0, tl.float32)
    tmp10 = tl.minimum(tmp8, tmp9, tl.PropagateNan.ALL)
    tmp11 = tmp10.to(tl.float8e4nv)
    tl.store(out_ptr0 + (x2), tmp11, xmask)


def ref_q8(x_bf16, s):
    out = torch.empty(x_bf16.shape, dtype=torch.float8_e4m3fn, device=x_bf16.device)
    n = x_bf16.numel()
    triton_poi_fused__to_copy_clamp_mul_reciprocal_0[(triton.cdiv(n, 1024),)](
        x_bf16, s, out, n, XBLOCK=1024, num_warps=4
    )
    return out


def ref_norm(x, w, eps=EPS):
    # vllm_c's rms_norm (vllm/kernels/vllm_c.py): a fresh output, the C kernel.
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    torch.ops._C.rms_norm(out, x, w, eps)
    return out


def ref(x, w, s, eps=EPS):
    return ref_q8(ref_norm(x, w, eps), s)


def c_scale(s):
    # The lever's scale for the C op: its IEEE 1.0f / s' equals Inductor's 1 / s.
    from vllm.models.nemotron_shortcut.nvidia import resid_quant as rq

    # None if no float32 s' exists (the lever then keeps today's path for that layer).
    c = rq.c_scale_for(float(rq.inductor_reciprocal(s).item()))
    return None if c is None else torch.tensor([c], dtype=torch.float32, device=s.device)


NO_SP = []  # scales the lever leaves on today's path (no s')


def fused(x, w, s, eps=EPS, raw=False):
    """What the lever computes: the C op with s' (raw: with s itself); no s' -> today's path."""
    sc = s if raw else c_scale(s)
    if sc is None:
        NO_SP.append(float(s))
        return ref(x, w, s, eps)
    q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    torch.ops._C.rms_norm_static_fp8_quant(q, x, w, sc, eps)
    return q


def check_scales(n=400, T=4096, seed=11):
    """Random static scales (log-uniform 1e-4..2): raw s (the C op's IEEE reciprocal)
    vs the matched s' (the lever), against today's bytes on a 4096 x H input."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    ss = torch.exp(torch.empty(n).uniform_(-9.2, 0.7, generator=g)).tolist() + list(SCALES)
    x, w = _inputs(T, seed=seed)
    raw_bad = adj_bad = no_sp = 0
    raw_bytes = 0
    for v in ss:
        st = torch.tensor([v], dtype=torch.float32, device="cuda")
        r = ref(x, w, st)
        nr = _diff(r, fused(x, w, st, raw=True))
        raw_bad += nr > 0
        raw_bytes += nr
        if c_scale(st) is None:
            no_sp += 1  # the lever keeps today's path: nothing to compare
            continue
        adj_bad += _diff(r, fused(x, w, st)) > 0
    return {"scales": len(ss), "raw_scales_differing": int(raw_bad), "raw_bytes": int(raw_bytes),
            "no_s_prime": int(no_sp), "matched_scales_differing": int(adj_bad)}  # fmt: skip


def check_ckpt(T=16384, seed=13):
    """The checkpoint's per-layer scales: k = layers with an s' (the lever's eligible layers), and per
    layer raw s vs matched s' against today's bytes on a 16384 x H input. The norm weight is
    scaled by 64 s so that y / s spans E4M3's normal range (w ~ 1 would saturate at these s)."""
    import numpy as np

    from vllm.models.nemotron_shortcut.nvidia import resid_quant as rq

    x, w = _inputs(T, seed=seed)
    layers, k, adj_bad = [], 0, 0
    for hx in CKPT_FC2_SCALES:
        v = float(np.array([int(hx, 16)], dtype=np.uint32).view(np.float32)[0])
        st = torch.tensor([v], dtype=torch.float32, device="cuda")
        wl = (w.float() * (64.0 * v)).to(torch.bfloat16)
        inv = np.float32(rq.inductor_reciprocal(st).item())
        rn = np.float32(1.0) / np.float32(v)
        c = rq.c_scale_for(float(inv))
        r = ref(x, wl, st)
        nr = _diff(r, fused(x, wl, st, raw=True))
        na = None if c is None else _diff(r, fused(x, wl, st))
        k += c is not None
        adj_bad += bool(na)
        layers.append({"s": hx, "inductor_rcp": f"0x{int(inv.view(np.uint32)):08x}",
                       "ieee_rcp": f"0x{int(rn.view(np.uint32)):08x}", "rcp_equal": bool(inv == rn),
                       "s_prime": None if c is None else f"0x{int(np.float32(c).view(np.uint32)):08x}",
                       "raw_bytes": nr, "matched_bytes": na})  # fmt: skip
    return {"k": int(k), "n": len(CKPT_FC2_SCALES), "matched_layers_differing": int(adj_bad),
            "rcp_differs": int(sum(not d["rcp_equal"] for d in layers)), "layers": layers}  # fmt: skip


def _inputs(T, h=H, seed=0, dev="cuda"):
    g = torch.Generator(device=dev).manual_seed(seed)
    # Reduced latents: per-row magnitudes over five decades, plus edge rows.
    row = torch.exp(torch.randn(T, 1, generator=g, device=dev) * 2.5)
    x = torch.randn(T, h, generator=g, device=dev) * row
    if T >= 6:
        x[1] = 0.0  # rstd = rsqrt(eps)
        x[2] *= 1e-6  # tiny row
        x[3, 7] = 3e4  # one outlier: the rest of the row quantizes to ~0
        x[4] = torch.linspace(-1, 1, h, device=dev)  # dense ramp: every E4M3 bin
        x[5] = 1e3  # constant row: |normalized| = |w|
    w = (1.0 + 0.2 * torch.randn(h, generator=g, device=dev)).to(torch.bfloat16)
    w[:8] = torch.tensor([0, -1, 2, 0.5, 8, -0.25, 1e-3, 30.0], device=dev)  # zeros, negatives, saturating weights
    return x.to(torch.bfloat16), w


def _diff(a, b):
    return int((a.view(torch.uint8) != b.view(torch.uint8)).sum())


def check_bitwise(ts=TS, hs=(H, int(os.environ.get("NM4_TEST_HIDDEN", "4096")))):
    out = {}
    for h in hs:
        for T in ts if h == H else (1, 240, 1440, 5376):
            x, w = _inputs(T, h, seed=T + h)
            for s in SCALES:
                st = torch.tensor([s], dtype=torch.float32, device="cuda")
                n = _diff(ref(x, w, st), fused(x, w, st))
                out[f"H{h} T{T} s{s:.4g}"] = "ok" if n == 0 else f"DIFF {n}"
    # Strided rows (the C kernels take input.stride(-2)); 16-byte aligned rows.
    big = _inputs(1440, 2048, seed=7)[0]
    x = big[:, 8 : 8 + H]
    w = _inputs(1, H, seed=8)[1]
    st = torch.tensor([0.0371], dtype=torch.float32, device="cuda")
    n = _diff(ref(x, w, st), fused(x, w, st))
    out["strided T1440"] = "ok" if n == 0 else f"DIFF {n}"
    return out


def check_graph(ts=(1, 240, 1440, 5376)):
    out = {}
    for T in ts:
        x, w = _inputs(T, seed=100 + T)
        st = torch.tensor([0.0123], dtype=torch.float32, device="cuda")
        sc = c_scale(st)
        sc = st if sc is None else sc  # graph == eager of the C op itself
        e = fused(x, w, sc, raw=True)
        q = torch.empty_like(e)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            torch.ops._C.rms_norm_static_fp8_quant(q, x, w, sc, EPS)
        q.zero_()
        g.replay()
        torch.cuda.synchronize()
        r = ref(x, w, st)
        out[f"graph T{T}"] = "ok" if _diff(e, q) == 0 and _diff(r, q) == 0 else "DIFF"
    return out


def _graph_time(fn, n_inner=24, reps=15):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(n_inner):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / n_inner)
    return statistics.median(ts)


def time_all(ts=(1440, 3584, 5376)):
    res = {}
    for T in ts:
        x, w = _inputs(T, seed=5)
        st = torch.tensor([0.0123], dtype=torch.float32, device="cuda")
        n = _graph_time(lambda: ref_norm(x, w))
        r = _graph_time(lambda: ref(x, w, st))
        sc = c_scale(st)
        sc = st if sc is None else sc
        f = _graph_time(lambda: fused(x, w, sc, raw=True))
        res[f"T{T}"] = dict(norm_us=round(n, 2), ref_us=round(r, 2), fused_us=round(f, 2),
                            saving_us=round(r - f, 2), per_forward_ms=round(len(CKPT_FC2_SCALES) * (r - f) / 1000, 3))  # fmt: skip
    return res


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@cuda
def test_fc2_q8_bitwise():
    import vllm._custom_ops  # noqa: F401  (loads _C)

    d = check_bitwise()
    assert all(v == "ok" for v in d.values()), d


@cuda
def test_fc2_q8_graph_equals_eager():
    import vllm._custom_ops  # noqa: F401

    d = check_graph()
    assert all(v == "ok" for v in d.values()), d


def test_parse_opt_in():
    from vllm.models.nemotron_shortcut.nvidia import resid_quant as rq

    assert "fc2_q8" not in rq._parse("all")
    assert "fc2_q8" in rq._parse("all,fc2_q8")
    assert rq._parse("all,fc2_q8") - {"fc2_q8"} == rq._parse("all")
    with pytest.raises(ValueError):
        rq._parse("fc2_q9")


def main(argv):
    import vllm._custom_ops  # noqa: F401

    out_json = argv[argv.index("--json") + 1] if "--json" in argv else None
    res = {"device": torch.cuda.get_device_name()}
    test_parse_opt_in()
    res["bitwise"] = check_bitwise()
    res["graph"] = check_graph()
    res["scales"] = check_scales()
    print(f"[lq] scales {res['scales']}")
    res["ckpt"] = check_ckpt()
    ck = res["ckpt"]
    print(f"[lq] ckpt k {ck['k']}/{ck['n']} (inductor rcp != IEEE rcp at {ck['rcp_differs']}), "
          f"matched layers differing {ck['matched_layers_differing']}")  # fmt: skip
    for i, d in enumerate(ck["layers"]):
        print(f"[lq] ckpt {i:2d} {d}")
    res["fallback_scales"] = sorted(set(NO_SP))
    res["bitwise_pass"] = (
        all(v == "ok" for v in res["bitwise"].values())
        and res["scales"]["matched_scales_differing"] == 0
        and ck["matched_layers_differing"] == 0
    )
    res["graph_pass"] = all(v == "ok" for v in res["graph"].values())
    for k, v in {**res["bitwise"], **res["graph"]}.items():
        if v != "ok":
            print(f"[lq] {k}: {v}")
    print(f"[lq] bitwise {sum(v == 'ok' for v in res['bitwise'].values())}/{len(res['bitwise'])}, "
          f"graph {sum(v == 'ok' for v in res['graph'].values())}/{len(res['graph'])}")  # fmt: skip
    res["timing"] = time_all()
    for k, v in res["timing"].items():
        print(f"[lq] timing {k}: {v}")
    res["all_pass"] = res["bitwise_pass"] and res["graph_pass"]
    if out_json:
        with open(out_json, "w") as f:
            json.dump(res, f, indent=1)
    print(f"UNIT: {'PASS' if res['all_pass'] else 'FAIL'}")
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
