# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-shot exact NVLink all-gather / reduce-scatter for the MoE dispatch / combine (``VLLM_NM4_EPONE``, default off).

With DP + EP on the all-gather / reduce-scatter transport (AgRsAll2AllManager), every MoE layer all-gathers its routed
input and reduce-scatters the experts' output over NCCL RING_LL. Here each is one kernel over torch symmetric memory:

- all-gather: every CTA pushes its tiles of this rank's rows (each tensor in its own dtype, as 32-bit words) into every
  peer's buffer, publishes a per-CTA flag (release, system scope), waits for the peers' same-index CTAs (acquire) and
  copies their rows out into fresh tensors laid out as NCCL's (rank order). Bytes are copied, never converted: bitwise.
- reduce-scatter: every CTA pushes its tiles of the peers' chunks into their buffers, publishes, waits, and sums its tiles
  of this rank's chunk with ``add.rn.bf16x2`` (the instruction NCCL's bf16 sum uses on sm_90+) in NCCL's own order:
  NCCL's ring reduce-scatter adds rank c's chunk as ((x_n1 + x_n2) + x_n3) + x_c along its ring, rounding to bf16 after
  every add. The order is not assumed: ``probe_order`` runs NCCL's reduce-scatter on crafted inputs at several sizes and
  identifies, for each output chunk, which of the 15 four-operand association classes NCCL used. The channel engages only
  if each chunk shows one left-deep chain, the same at every probed size; otherwise it stays off (NCCL).

Buffers alternate by a device epoch per op (two parities; a peer reuses parity p at epoch e + 2 only after it saw this
rank's epoch e + 1 flags, which this rank publishes after its epoch e kernel ended), so CUDA-graph replays of any size
sequence stay consistent with no host state. Grids are capped (<= SMs) so every CTA can be resident: no cross-GPU wait
depends on a CTA that cannot run. Flag off: nothing here is imported. Unsupported calls (uneven sizes, over capacity,
other dtypes) return None and the caller uses NCCL.

Knobs: VLLM_NM4_EPONE = 1 (both) | rs | ag; _RS_CTAS (64), _AG_CTAS (32), _TILE (2048 words); _CHECK=1 runs NCCL beside
every call and counts mismatching words (U); _FUZZ=<ns> adds a random per-rank GPU delay before every call (deadlock fuzz).
Check mode also counts, on the device (graph replays included), every call by outcome (CNT_FIELDS: one-shot, or which
fallback to NCCL). The counters are printed at exit; with _CHECK_DIR=<dir> each rank also writes them as JSON at most every
_REPORT_S seconds (default 5) at the end of a step (step_log's end-of-step hook, VLLM_STEP_LOG_DIR set: served workers are
killed at shutdown, so an exit report alone is not reliable there).
"""

import atexit
import json
import os
import time

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

WORLD = 4
MODE = os.environ.get("VLLM_NM4_EPONE", "0").strip().lower()
RS_ON = MODE in ("1", "rs")
AG_ON = MODE in ("1", "ag")
RS_CTAS = int(os.environ.get("VLLM_NM4_EPONE_RS_CTAS", "64"))
AG_CTAS = int(os.environ.get("VLLM_NM4_EPONE_AG_CTAS", "32"))
TILE = int(os.environ.get("VLLM_NM4_EPONE_TILE", "2048"))
CHECK = os.environ.get("VLLM_NM4_EPONE_CHECK", "0") == "1"
FUZZ_NS = int(os.environ.get("VLLM_NM4_EPONE_FUZZ", "0") or 0)
CHECK_DIR = os.environ.get("VLLM_NM4_EPONE_CHECK_DIR", "") if CHECK else ""
REPORT_S = float(os.environ.get("VLLM_NM4_EPONE_REPORT_S", "5") or 5)
# check mode: calls by outcome (device counters). *_fb_* = NCCL took the call: off (this op not engaged: flag or probe),
# shape (dtype / dims / width / tensor count / 4-byte rows), rows (M == 0 or over capacity), out (output layout), bytes (AG
# row budget), uneven (per-rank sizes differ; counted in all2all.py before the channel)
CNT_FIELDS = ("rs_oneshot", "rs_fb_off", "rs_fb_shape", "rs_fb_rows", "rs_fb_out", "rs_fb_uneven",
              "ag_oneshot", "ag_fb_off", "ag_fb_shape", "ag_fb_rows", "ag_fb_bytes", "ag_fb_uneven")
_CI = {k: i for i, k in enumerate(CNT_FIELDS)}
GMAX = 256                 # flag slots per source rank and op (>= any grid)
SPIN = (1 << 31) - 1       # a wait that gives up computes on stale data: wait as long as NCCL would; CTL[2] counts it


def enabled() -> bool:
    return RS_ON or AG_ON


# ----------------------------------------------------------------------------- device helpers
@triton.jit
def _badd(a, b):
    # NCCL's bf16 sum (__hadd2 -> add.bf16x2 on sm_90+): one correctly rounded add per bf16 lane
    return tl.inline_asm_elementwise("add.rn.bf16x2 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.int32,
                                     is_pure=True, pack=1)


@triton.jit
def _publish(F0, F1, F2, F3, slot, e, RANK: tl.constexpr):
    # every thread's pushes before one release per peer (system scope; cumulative through the CTA barrier)
    tl.debug_barrier()
    if RANK != 0:
        tl.atomic_xchg(F0 + slot, e, sem="release", scope="sys")
    if RANK != 1:
        tl.atomic_xchg(F1 + slot, e, sem="release", scope="sys")
    if RANK != 2:
        tl.atomic_xchg(F2 + slot, e, sem="release", scope="sys")
    if RANK != 3:
        tl.atomic_xchg(F3 + slot, e, sem="release", scope="sys")


@triton.jit
def _wait(FL, CTL, pid, e, RANK: tl.constexpr, GMAX: tl.constexpr, SPIN: tl.constexpr):
    # the 3 peers' same-index CTA flags in this rank's flag array, then an acquire on each (synchronizes with the release)
    offs = tl.arange(0, 4)
    ptr = FL + offs * GMAX + pid
    peer = offs != RANK
    f = tl.where(peer, tl.load(ptr, mask=peer, other=0, volatile=True), e)
    it = 0
    while (tl.min(f, axis=0) < e) & (it < SPIN):
        f = tl.where(peer, tl.load(ptr, mask=peer, other=0, volatile=True), e)
        it += 1
    tl.atomic_add(ptr, tl.zeros([4], dtype=tl.int64), mask=peer, sem="acquire", scope="sys")
    if it >= SPIN:
        tl.atomic_add(CTL + 2, 1)
    tl.debug_barrier()


@triton.jit
def _finish(CTL, e):
    # the last CTA to finish advances the epoch (every CTA read it at its start, before it counted itself done)
    tl.debug_barrier()
    old = tl.atomic_add(CTL + 1, 1, sem="acq_rel", scope="gpu")
    if old == tl.num_programs(0) - 1:
        tl.store(CTL + 1, 0)
        tl.store(CTL, e)


@triton.jit
def _ld_part(SRC, BL, base, w, m, NW, SLOTW, O: tl.constexpr, RANK: tl.constexpr):
    if O == RANK:
        return tl.load(SRC + RANK * NW + w, mask=m, other=0)
    else:
        return tl.load(BL + base + O * SLOTW + w, mask=m, other=0)


@triton.jit
def _rs_kernel(SRC, OUT, B0, B1, B2, B3, BL, F0, F1, F2, F3, FL, CTL, NW, SLOTW,
               RANK: tl.constexpr, O1: tl.constexpr, O2: tl.constexpr, O3: tl.constexpr, O4: tl.constexpr,
               TW: tl.constexpr, GMAX: tl.constexpr, SPIN: tl.constexpr):
    # SRC: this rank's partial [4 chunks x NW] int32 words (bf16 pairs); OUT: this rank's chunk [NW]. B*: every rank's
    # RS region [2 parities][4 slots][SLOTW]; slot s of rank c holds rank s's partial of chunk c.
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    e = tl.load(CTL) + 1
    base = (e % 2) * 4 * SLOTW
    ar = tl.arange(0, TW)
    nt = tl.cdiv(NW, TW)
    t = pid
    while t < nt:
        w = t.to(tl.int64) * TW + ar
        m = w < NW
        dst = base + RANK * SLOTW + w
        if RANK != 0:
            tl.store(B0 + dst, tl.load(SRC + w, mask=m, other=0), mask=m)
        if RANK != 1:
            tl.store(B1 + dst, tl.load(SRC + NW + w, mask=m, other=0), mask=m)
        if RANK != 2:
            tl.store(B2 + dst, tl.load(SRC + 2 * NW + w, mask=m, other=0), mask=m)
        if RANK != 3:
            tl.store(B3 + dst, tl.load(SRC + 3 * NW + w, mask=m, other=0), mask=m)
        t += G
    _publish(F0, F1, F2, F3, RANK * GMAX + pid, e, RANK)
    _wait(FL, CTL, pid, e, RANK, GMAX, SPIN)
    t = pid
    while t < nt:
        w = t.to(tl.int64) * TW + ar
        m = w < NW
        v1 = _ld_part(SRC, BL, base, w, m, NW, SLOTW, O1, RANK)
        v2 = _ld_part(SRC, BL, base, w, m, NW, SLOTW, O2, RANK)
        v3 = _ld_part(SRC, BL, base, w, m, NW, SLOTW, O3, RANK)
        v4 = _ld_part(SRC, BL, base, w, m, NW, SLOTW, O4, RANK)
        tl.store(OUT + w, _badd(_badd(_badd(v1, v2), v3), v4), mask=m)
        t += G
    _finish(CTL, e)


@triton.jit
def _ag_push_tile(S, O, B0, B1, B2, B3, dst, i, n, RANK: tl.constexpr, TW: tl.constexpr):
    w = i * TW + tl.arange(0, TW)
    m = w < n
    v = tl.load(S + w, mask=m, other=0)
    tl.store(O + RANK * n + w, v, mask=m)          # own rows straight into the output
    if RANK != 0:
        tl.store(B0 + dst + w, v, mask=m)
    if RANK != 1:
        tl.store(B1 + dst + w, v, mask=m)
    if RANK != 2:
        tl.store(B2 + dst + w, v, mask=m)
    if RANK != 3:
        tl.store(B3 + dst + w, v, mask=m)


@triton.jit
def _ag_copy_tile(O, BL, src, i, n, RANK: tl.constexpr, TW: tl.constexpr):
    w = i * TW + tl.arange(0, TW)
    m = w < n
    for s in tl.static_range(4):
        if s != RANK:
            tl.store(O + s * n + w, tl.load(BL + src + s * n + w, mask=m, other=0), mask=m)


@triton.jit
def _ag_kernel(S0, S1, S2, S3, O0, O1, O2, O3, B0, B1, B2, B3, BL, F0, F1, F2, F3, FL, CTL,
               N0, N1, N2, N3, REGW,
               RANK: tl.constexpr, TW: tl.constexpr, GMAX: tl.constexpr, SPIN: tl.constexpr):
    # S_k: this rank's rows of tensor k (N_k words); O_k: [4 x N_k] words in rank order. B*: every rank's AG region
    # [2 parities][REGW]; tensor k sits at OFF_k = 4 (N_0 + ... + N_{k-1}), rank s's rows at OFF_k + s N_k.
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    e = tl.load(CTL) + 1
    base = (e % 2) * REGW
    t0 = tl.cdiv(N0, TW)
    t1 = t0 + tl.cdiv(N1, TW)
    t2 = t1 + tl.cdiv(N2, TW)
    t3 = t2 + tl.cdiv(N3, TW)
    off1 = 4 * N0
    off2 = off1 + 4 * N1
    off3 = off2 + 4 * N2
    t = pid
    while t < t3:
        if t < t0:
            _ag_push_tile(S0, O0, B0, B1, B2, B3, base + RANK * N0, (t).to(tl.int64), N0, RANK, TW)
        elif t < t1:
            _ag_push_tile(S1, O1, B0, B1, B2, B3, base + off1 + RANK * N1, (t - t0).to(tl.int64), N1, RANK, TW)
        elif t < t2:
            _ag_push_tile(S2, O2, B0, B1, B2, B3, base + off2 + RANK * N2, (t - t1).to(tl.int64), N2, RANK, TW)
        else:
            _ag_push_tile(S3, O3, B0, B1, B2, B3, base + off3 + RANK * N3, (t - t2).to(tl.int64), N3, RANK, TW)
        t += G
    _publish(F0, F1, F2, F3, 4 * GMAX + RANK * GMAX + pid, e, RANK)
    _wait(FL + 4 * GMAX, CTL, pid, e, RANK, GMAX, SPIN)
    t = pid
    while t < t3:
        if t < t0:
            _ag_copy_tile(O0, BL, base, (t).to(tl.int64), N0, RANK, TW)
        elif t < t1:
            _ag_copy_tile(O1, BL, base + off1, (t - t0).to(tl.int64), N1, RANK, TW)
        elif t < t2:
            _ag_copy_tile(O2, BL, base + off2, (t - t1).to(tl.int64), N2, RANK, TW)
        else:
            _ag_copy_tile(O3, BL, base + off3, (t - t2).to(tl.int64), N3, RANK, TW)
        t += G
    _finish(CTL, e)


@triton.jit
def _skew_kernel(CTL, NS, RANK: tl.constexpr):
    # deadlock fuzz: a per-rank, per-call pseudo-random GPU delay (globaltimer spin) before a collective
    e = tl.load(CTL)
    h = ((e * 4 + RANK + 1) * 2654435761) % 1000003
    d = (h * NS) // 1000003
    t0 = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,l", [e], dtype=tl.int64, is_pure=False, pack=1)
    t = t0
    while t - t0 < d:
        t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,l", [e], dtype=tl.int64, is_pure=False,
                                      pack=1)


@triton.jit
def _count_diff_kernel(A, B, N, CNT, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    d = (tl.load(A + i, mask=m, other=0) != tl.load(B + i, mask=m, other=0)) & m
    tl.atomic_add(CNT, tl.sum(d.to(tl.int64), axis=0))


# ----------------------------------------------------------------------------- order probe (host)
def _bf16_classes(v: list[torch.Tensor]) -> list[tuple[str, tuple, torch.Tensor]]:
    """All 15 association classes of v[0] + v[1] + v[2] + v[3] in bf16 (torch's bf16 add = one correct rounding)."""
    out = []
    for last in range(4):
        rest = [i for i in range(4) if i != last]
        for third in rest:
            a, b = [i for i in rest if i != third]
            out.append(("chain", (a, b, third, last), ((v[a] + v[b]) + v[third]) + v[last]))
    for a, b, c, d in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)):
        out.append(("tree", (a, b, c, d), (v[a] + v[b]) + (v[c] + v[d])))
    return out


def probe_order(nccl_rs, rank: int, width: int, sizes: list[int], device) -> tuple | None:
    """NCCL's association order for this rank's chunk, or None. nccl_rs(out, inp) = the production reduce-scatter."""
    order = None
    for M in sizes:
        g = torch.Generator(device=device).manual_seed(1234 + M)
        xs = []
        for _ in range(WORLD):     # every rank builds all 4 inputs: same device generator, seed and draws
            shp = (WORLD * M, width)
            x = torch.exp2(torch.randint(-12, 13, shp, generator=g, device=device).float())
            x *= 1.0 + torch.randint(0, 128, shp, generator=g, device=device).float() / 128.0
            x *= torch.randint(0, 2, shp, generator=g, device=device).float() * 2 - 1
            xs.append(x.to(torch.bfloat16))   # exact: 8 significant bits
            del x
        out = torch.empty((M, width), dtype=torch.bfloat16, device=device)
        nccl_rs(out, xs[rank])
        torch.cuda.synchronize(device)
        chunk = [x[rank * M:(rank + 1) * M] for x in xs]
        ok = [(kind, o) for kind, o, r in _bf16_classes(chunk)
              if torch.equal(r.view(torch.int16), out.view(torch.int16))]
        if len(ok) != 1 or ok[0][0] != "chain":
            logger.warning("VLLM_NM4_EPONE: NCCL reduce-scatter order at %d rows: %s classes match all elements "
                           "(%s); the one-shot reduce-scatter stays off", M, len(ok), ok)
            return None
        if order is None:
            order = ok[0][1]
        elif order != ok[0][1]:
            logger.warning("VLLM_NM4_EPONE: NCCL reduce-scatter order changes with size (%s at %d rows vs %s); "
                           "the one-shot reduce-scatter stays off", ok[0][1], M, order)
            return None
    return order


# ----------------------------------------------------------------------------- channel
class EpOneShot:
    """One-shot all-gather / reduce-scatter for a group of 4 ranks on one node (torch symmetric memory)."""

    def __init__(self, cpu_group, rank: int, nccl_rs, max_rows: int, rs_width: int, ag_row_bytes: int = 1024):
        import torch.distributed._symmetric_memory as symm
        dev = torch.device("cuda", torch.cuda.current_device())
        self.rank, self.dev, self.max_rows, self.rs_width = rank, dev, max_rows, rs_width
        self.nccl_rs = nccl_rs
        self.slotw = max_rows * rs_width // 2                 # int32 words per RS slot
        self.regw = WORLD * max_rows * ag_row_bytes // 4      # int32 words per AG parity region
        rs_bytes = 2 * WORLD * self.slotw * 4
        ag_bytes = 2 * self.regw * 4
        fl_bytes = 2 * WORLD * GMAX * 8
        total = rs_bytes + ag_bytes + fl_bytes
        buf = symm.empty(total, dtype=torch.uint8, device=dev)
        handle = symm.rendezvous(buf, cpu_group.group_name)
        peers = [handle.get_buffer(p, (total,), torch.uint8, storage_offset=0) for p in range(WORLD)]
        buf.zero_()
        self.ctl_rs = torch.zeros(4, dtype=torch.int64, device=dev)
        self.ctl_ag = torch.zeros(4, dtype=torch.int64, device=dev)
        torch.cuda.synchronize(dev)
        dist.barrier(group=cpu_group)
        self.rs = [p[:rs_bytes].view(torch.int32) for p in peers]
        self.ag = [p[rs_bytes:rs_bytes + ag_bytes].view(torch.int32) for p in peers]
        self.fl = [p[rs_bytes + ag_bytes:total].view(torch.int64) for p in peers]
        self._handle, self._buf, self.nbytes = handle, buf, total
        self.ag_row_bytes = ag_row_bytes
        sizes = sorted({1, 3, 64, min(420, max_rows), min(1536, max_rows), min(4096, max_rows)})
        self.order = probe_order(nccl_rs, rank, rs_width, sizes, dev) if RS_ON else None
        self.rs_on = RS_ON and self.order is not None
        self.ag_on = AG_ON
        self.checks = torch.zeros(4, dtype=torch.int64, device=dev)   # [rs calls, rs bad words, ag calls, ag bad words]
        self.cnt = torch.zeros(len(CNT_FIELDS), dtype=torch.int64, device=dev)   # check mode: calls by outcome
        self._next_report = 0.0
        self._report_err = False
        if CHECK:
            atexit.register(self.report)
            if CHECK_DIR:
                from vllm.v1.worker import step_log
                if not step_log.on_step_end(self.maybe_report):
                    logger.warning("VLLM_NM4_EPONE_CHECK_DIR: the step hooks are off (VLLM_STEP_LOG_DIR unset): the "
                                   "check counters are written at exit only")
        logger.info("VLLM_NM4_EPONE=%s: one-shot EP collectives on rank %d (rs %s order %s, ag %s, max rows %d, "
                    "%.1f MB symmetric, ctas rs %d ag %d, tile %d words, check %s, fuzz %d ns)", MODE, rank,
                    self.rs_on, self.order, self.ag_on, max_rows, total / 2**20, RS_CTAS, AG_CTAS, TILE, CHECK,
                    FUZZ_NS)

    def report(self, final: bool = True) -> str:
        torch.cuda.synchronize(self.dev)
        c, n, r, a = self.checks.tolist(), self.cnt.tolist(), self.ctl_rs.tolist(), self.ctl_ag.tolist()
        s = (f"[epone-check] rank {self.rank} rs calls {c[0]} bad words {c[1]} | ag calls {c[2]} bad words {c[3]} | "
             f"spin give-ups rs {r[2]} ag {a[2]} | epochs rs {r[0]} ag {a[0]} | "
             + " ".join(f"{k} {v}" for k, v in zip(CNT_FIELDS, n)))
        if final:
            print(s, flush=True)
        if CHECK_DIR:
            rec = {"rank": self.rank, "pid": os.getpid(), "time": time.time(), "final": final, "mode": MODE,
                   "rs_on": self.rs_on, "ag_on": self.ag_on, "order": list(self.order) if self.order else None,
                   "max_rows": self.max_rows, "fuzz_ns": FUZZ_NS, "rs_calls": c[0], "rs_bad_words": c[1],
                   "ag_tensor_calls": c[2], "ag_bad_words": c[3], "spin_giveups_rs": r[2], "spin_giveups_ag": a[2],
                   "epochs_rs": r[0], "epochs_ag": a[0], "cnt": dict(zip(CNT_FIELDS, n))}
            os.makedirs(CHECK_DIR, exist_ok=True)
            p = os.path.join(CHECK_DIR, f"epone_check_r{self.rank}_{os.getpid()}.json")
            with open(p + ".tmp", "w") as f:
                json.dump(rec, f)
            os.replace(p + ".tmp", p)
        return s

    def maybe_report(self) -> None:
        """End-of-step hook (host, outside graph capture): the counters as JSON at most every REPORT_S seconds."""
        now = time.monotonic()
        if now < self._next_report:
            return
        self._next_report = now + REPORT_S
        try:
            self.report(final=False)
        except Exception as ex:  # noqa: BLE001  (a report never stops serving)
            if not self._report_err:
                self._report_err = True
                logger.warning("VLLM_NM4_EPONE: check report failed (%s)", ex)

    def count(self, field: str) -> None:
        """Check mode: one call with this outcome (a device op, so CUDA-graph replays count too)."""
        if CHECK:
            i = _CI[field]
            self.cnt[i:i + 1].add_(1)

    def _fallback(self, field: str) -> None:
        self.count(field)
        return None

    def _grid(self, nt: int, cap: int) -> int:
        return max(1, min(nt, cap, GMAX))

    def _compare(self, a: torch.Tensor, b: torch.Tensor, slot: int) -> None:
        a32, b32 = a.reshape(-1).view(torch.int32), b.reshape(-1).view(torch.int32)
        n = a32.numel()
        if n:
            _count_diff_kernel[(triton.cdiv(n, 4096),)](a32, b32, n, self.checks[slot + 1:], BLOCK=4096, num_warps=4)
        self.checks[slot:slot + 1].add_(1)

    def reduce_scatter(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor | None:
        """x [4M, W] bf16 (this rank's partial) -> [M, W]: NCCL's reduce-scatter, bit for bit; None = not handled."""
        if not self.rs_on:
            return self._fallback("rs_fb_off")
        if x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] != self.rs_width:
            return self._fallback("rs_fb_shape")
        M = x.shape[0] // WORLD
        if x.shape[0] != WORLD * M or M > self.max_rows or M == 0:
            return self._fallback("rs_fb_rows")
        x = x.contiguous()
        if out is None:
            out = torch.empty((M, self.rs_width), dtype=x.dtype, device=x.device)
        elif out.shape != (M, self.rs_width) or not out.is_contiguous() or out.dtype != x.dtype:
            return self._fallback("rs_fb_out")
        if FUZZ_NS:
            _skew_kernel[(1,)](self.ctl_rs, FUZZ_NS, RANK=self.rank, num_warps=1)
        nw = M * self.rs_width // 2
        nt = triton.cdiv(nw, TILE)
        o = self.order
        _rs_kernel[(self._grid(nt, RS_CTAS),)](
            x.view(-1).view(torch.int32), out.view(-1).view(torch.int32), *self.rs, self.rs[self.rank], *self.fl,
            self.fl[self.rank], self.ctl_rs, nw, self.slotw, RANK=self.rank, O1=o[0], O2=o[1], O3=o[2], O4=o[3],
            TW=TILE, GMAX=GMAX, SPIN=SPIN, num_warps=8)
        if CHECK:
            self.count("rs_oneshot")
            ref = torch.empty_like(out)
            self.nccl_rs(ref, x)
            self._compare(out, ref, 0)
        return out

    def all_gather(self, tensors: list[torch.Tensor], nccl_ag=None) -> list[torch.Tensor] | None:
        """Up to 4 tensors with this rank's M rows -> [4M, ...] each, as NCCL's all-gather; None = not handled."""
        if not self.ag_on:
            return self._fallback("ag_fb_off")
        if not tensors or len(tensors) > 4:
            return self._fallback("ag_fb_shape")
        M = tensors[0].shape[0]
        if M == 0 or M > self.max_rows or any(t.shape[0] != M or t.dim() < 1 for t in tensors):
            return self._fallback("ag_fb_rows" if M == 0 or M > self.max_rows else "ag_fb_shape")
        words = []
        for t in tensors:
            nb = t.numel() * t.element_size()
            if nb % (4 * M):
                return self._fallback("ag_fb_shape")
            words.append(nb // 4)
        if sum(words) * 4 > M * self.ag_row_bytes:
            return self._fallback("ag_fb_bytes")
        if FUZZ_NS:
            _skew_kernel[(1,)](self.ctl_ag, FUZZ_NS, RANK=self.rank, num_warps=1)
        srcs = [t.contiguous().view(-1).view(torch.int32) for t in tensors]
        outs = [torch.empty((WORLD * M, *t.shape[1:]), dtype=t.dtype, device=t.device) for t in tensors]
        o32 = [o.view(-1).view(torch.int32) for o in outs]
        n = list(words)
        while len(srcs) < 4:
            srcs.append(srcs[0])
            o32.append(o32[0])
            n.append(0)
        nt = sum(triton.cdiv(k, TILE) for k in n)
        _ag_kernel[(self._grid(nt, AG_CTAS),)](
            *srcs, *o32, *self.ag, self.ag[self.rank], *self.fl, self.fl[self.rank], self.ctl_ag,
            n[0], n[1], n[2], n[3], self.regw, RANK=self.rank, TW=TILE, GMAX=GMAX, SPIN=SPIN, num_warps=8)
        if CHECK:
            self.count("ag_oneshot")
        if CHECK and nccl_ag is not None:
            refs = nccl_ag(tensors)
            for o, r in zip(outs, refs):
                self._compare(o, r, 2)
        return outs


_CHANNELS: dict[int, EpOneShot | None] = {}


def note_uneven(group, op: str) -> None:
    """Check mode: count a call NCCL takes because the ranks' sizes differ (on the group's channel, if built)."""
    if CHECK:
        ch = _CHANNELS.get(id(group))
        if ch is not None:
            ch.count("rs_fb_uneven" if op == "rs" else "ag_fb_uneven")


def _moe_combine_width(model_config) -> int:
    """Row width of the MoE combine's reduce-scatter: the MoE latent width when the model has one, else the hidden size.
    Calls of any other width fall back to NCCL."""
    text_config = model_config.hf_text_config
    latent = getattr(text_config, "moe_latent_size", None)
    return latent if latent is not None else text_config.hidden_size


def channel_for(group) -> EpOneShot | None:
    """The channel of a GroupCoordinator (built at its first eager call; never during graph capture)."""
    key = id(group)
    if key in _CHANNELS:
        return _CHANNELS[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    ch = None
    comm = group.device_communicator
    pyn = getattr(comm, "pynccl_comm", None)
    if group.world_size == WORLD and pyn is not None and not pyn.disabled:
        from vllm.config import get_current_vllm_config
        cfg = get_current_vllm_config()
        max_rows = max(cfg.scheduler_config.max_num_batched_tokens,
                       cfg.compilation_config.max_cudagraph_capture_size or 0)
        try:
            ch = EpOneShot(group.cpu_group, group.rank_in_group, lambda o, i: pyn.reduce_scatter(o, i), max_rows,
                           rs_width=_moe_combine_width(cfg.model_config))
        except Exception as ex:  # noqa: BLE001  (e.g. no symmetric memory or no model config: keep NCCL)
            logger.warning("VLLM_NM4_EPONE: channel unavailable (%s); keeping NCCL", ex)
            ch = None
    else:
        logger.warning("VLLM_NM4_EPONE: needs a group of %d with PyNccl (got %d); keeping NCCL", WORLD,
                       group.world_size)
    _CHANNELS[key] = ch
    return ch
