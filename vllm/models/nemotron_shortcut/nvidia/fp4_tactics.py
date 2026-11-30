# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-shape tactic table for the served dense NVFP4 GEMM (VLLM_NM4_FP4_TACTICS).

vLLM serves NVFP4 linears with ``mm_fp4(backend="cute-dsl")``, i.e. FlashInfer's
CuTe-DSL persistent dense SM100 kernel, and its warm-up skips FlashInfer's
autotuner for "fp4_gemm", so every call runs the runner's untuned analytical
tactic. That tactic is computed once per power-of-two M bucket, at the bucket's
top M, and reused for every M in the bucket. Just above a power of two it can
be far from the best tile (for some of the model's projection shapes the
bucket's tactic is clearly slower than the best one).

With ``VLLM_NM4_FP4_TACTICS=<table.json>`` a ``flashinfer_mm_fp4`` call whose
(N, K, M) has a table entry calls the same runner object ``mm_fp4`` uses
(FlashInfer's cached CuTe-DSL FP4 runner, PDL on) with the table's tactic
instead of the untuned one. Only tactics of the same persistent dense kernel
are accepted (kernel type "sm100": MMA tile, cluster shape, swap_ab, prefetch,
deep-K stage depth); split-K and other kernel families are refused at load.
Those variants issue the same MMA instructions along K into the same FP32
accumulator and apply the same epilogue, so the output is bit-identical to the
untuned tactic's. Calls without an entry, and every call on a device the table
was not built for, run the served path unchanged.

``VLLM_NM4_FP4_TACTICS=check:<table.json>`` does the same and, in calls outside
CUDA-graph capture, also runs the served path on the same operands and appends
one JSON line per call (bit-pattern equality, NaN masks, mismatch fraction,
max error relative to the served output) to
``$VLLM_NM4_FP4_TACTICS_LOG/check.rank<r>.<pid>.jsonl``. vLLM's profile run
feeds non-finite activations at M = max_num_batched_tokens, so NaN masks are
compared rather than values there.

Table (built by [internal tool] from a per-shape
microbenchmark): ``{"cc": [10, 3], "sm_count": <SMs>, "shapes": {"<N>x<K>":
{"n", "k", "entries": [{"m_lo", "m_hi", "tactic": "<repr of the tactic>"}]}}}``;
an entry covers m_lo <= M < m_hi. N is matched after rounding up to 32 (vLLM
pads NVFP4 weights to that). The dispatch follows VLLM_NM4_FP4_S103 (branch
an internal branch), restricted to the served kernel family.
"""

import ast
import json
import os

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_STATE: dict | None = None


def _round_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _same_kernel_tactic(tac) -> bool:
    """(mma_tiler_mn, cluster_shape_mn, swap_ab, use_prefetch, "sm100", slot):
    the served persistent dense kernel; slot is None (K tile 256) or the
    deep-K MMA count per stage (an int)."""
    return (
        isinstance(tac, tuple)
        and len(tac) == 6
        and isinstance(tac[0], tuple)
        and len(tac[0]) == 2
        and isinstance(tac[1], tuple)
        and len(tac[1]) == 2
        and isinstance(tac[2], bool)
        and isinstance(tac[3], bool)
        and tac[4] == "sm100"
        and (tac[5] is None or (isinstance(tac[5], int) and tac[5] > 0))
    )


def _init() -> dict:
    spec = envs.VLLM_NM4_FP4_TACTICS
    if not spec:
        return {"on": False}
    check = spec.startswith("check:")
    path = spec[len("check:") :] if check else spec
    try:
        tab = json.load(open(path))
        dev = torch.cuda.current_device()
        cc = tuple(torch.cuda.get_device_capability(dev))
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        if tuple(tab.get("cc", ())) != cc or int(tab.get("sm_count", -1)) != sms:
            logger.warning(
                "VLLM_NM4_FP4_TACTICS ignored: table built for cc %s with %s SMs, "
                "device is cc %s with %d SMs",
                tab.get("cc"),
                tab.get("sm_count"),
                cc,
                sms,
            )
            return {"on": False}
        table: dict[tuple[int, int], list] = {}
        n_entries = 0
        for ent in tab["shapes"].values():
            key = (_round_up(int(ent["n"]), 32), int(ent["k"]))
            rows = []
            for e in ent["entries"]:
                tac = ast.literal_eval(e["tactic"])
                if not _same_kernel_tactic(tac):
                    raise ValueError(f"not a persistent dense SM100 tactic: {tac!r}")
                lo, hi = int(e["m_lo"]), int(e["m_hi"])
                if not 0 < lo < hi:
                    raise ValueError(f"bad M range [{lo}, {hi}) for {key}")
                rows.append((lo, hi, tac))
            rows.sort(key=lambda r: r[0])
            for r0, r1 in zip(rows, rows[1:]):
                if r1[0] < r0[1]:
                    raise ValueError(f"overlapping M ranges for {key}")
            if key in table:
                raise ValueError(f"duplicate shape {key}")
            table[key] = rows
            n_entries += len(rows)
        from flashinfer.gemm import gemm_base as gb
    except Exception as e:  # noqa: BLE001
        logger.warning("VLLM_NM4_FP4_TACTICS disabled: %r", e)
        return {"on": False}
    st = {"on": True, "check": check, "table": table, "gb": gb, "cc": cc}
    if check:
        d = envs.VLLM_NM4_FP4_TACTICS_LOG
        os.makedirs(d, exist_ok=True)
        dist = torch.distributed
        rank = dist.get_rank() if dist.is_initialized() else 0
        st["log"] = open(os.path.join(d, f"check.rank{rank}.{os.getpid()}.jsonl"), "a")
    logger.info(
        "VLLM_NM4_FP4_TACTICS: %d entries for %d (N, K) shapes%s (%s)",
        n_entries,
        len(table),
        " with the served-tactic check in eager calls" if check else "",
        path,
    )
    return st


def _compare(ref: torch.Tensor, out: torch.Tensor) -> dict:
    same_bits = torch.equal(ref.view(torch.int16), out.view(torch.int16))
    rec: dict = {"bitwise": bool(same_bits)}
    if rec["bitwise"]:
        return rec
    rn, on = torch.isnan(ref), torch.isnan(out)
    rec["nan_mask_equal"] = bool(torch.equal(rn, on))
    keep = ~(rn | on)
    rec["equal_where_not_nan"] = bool(torch.equal(ref[keep], out[keep]))
    both_finite = keep & torch.isfinite(ref) & torch.isfinite(out)
    d = (ref.float() - out.float()).abs()[both_finite]
    fin = ref.float()[torch.isfinite(ref)]
    den = fin.abs().max().clamp(min=1e-30) if fin.numel() else torch.tensor(1.0)
    rec.update(
        mismatch_frac=float((d > 0).float().mean()) if d.numel() else 0.0,
        max_rel=float(d.max() / den) if d.numel() else 0.0,
        ref_finite=bool(torch.isfinite(ref).all()),
        out_finite=bool(torch.isfinite(out).all()),
    )
    return rec


def lookup(m: int, n: int, k: int):
    """The table's tactic for a BF16-out, scalar-alpha (M, N, K) call on this
    device (as maybe_mm_fp4_table picks it), else None. Used by VLLM_NM4_C1's
    fused fc1 kernel to run the tactic today's call runs."""
    global _STATE
    if _STATE is None:
        _STATE = _init()
    st = _STATE
    if not st["on"]:
        return None
    for lo, hi, t in st["table"].get((_round_up(n, 32), k)) or ():
        if lo <= m < hi:
            return t
    return None


def maybe_mm_fp4_table(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    alpha: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    """The served kernel's output with the table's tactic for a table hit,
    else None (the caller runs the served mm_fp4). Arguments as
    flashinfer.mm_fp4 takes them (b and b_scale are the transposed views)."""
    global _STATE
    if _STATE is None:
        _STATE = _init()
    st = _STATE
    if not st["on"] or out_dtype != torch.bfloat16 or alpha.numel() != 1:
        return None
    m, n, k = a.shape[0], b.shape[1], a.shape[1] * 2
    rows = st["table"].get((_round_up(n, 32), k))
    if not rows:
        return None
    tac = None
    for lo, hi, t in rows:
        if lo <= m < hi:
            tac = t
            break
    if tac is None:
        return None
    gb = st["gb"]
    # the cached runner mm_fp4(backend="cute-dsl") itself calls (enable_pdl
    # defaults to True there; vLLM does not pass it)
    runner = gb._cute_dsl_gemm_fp4_runner(
        st["cc"][0], st["cc"][1], True, out_dtype, True
    )
    out = torch.empty((m, n), device=a.device, dtype=out_dtype)
    checking = st["check"] and not torch.cuda.is_current_stream_capturing()
    if checking:
        out.fill_(float("nan"))  # a launch that writes nothing must not pass the check
    ws = gb._get_stream_cache_buf(
        "mm_fp4_workspace", gb.DEFAULT_WORKSPACE_SIZE, a.device
    )
    runner.forward(
        [a, b, a_scale, b_scale, alpha, out_dtype, out, 16, True, ws], tactic=tac
    )
    if checking:
        from flashinfer import mm_fp4

        ref = mm_fp4(a, b, a_scale, b_scale, alpha, out_dtype, backend="cute-dsl")
        rec = {"m": m, "n": n, "k": k, "tactic": repr(tac)}
        rec.update(_compare(ref, out))
        st["log"].write(json.dumps(rec) + "\n")
        st["log"].flush()
    return out
