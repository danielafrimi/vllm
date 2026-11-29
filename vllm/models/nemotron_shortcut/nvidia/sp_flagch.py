# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron Shortcut: the sequence-parallel channel on per-chunk flags (``VLLM_NM4_SP_FLAGS=1``, default off).

``sp_resid.SpChannel`` runs every reduce-scatter as scatter -> barrier kernel -> reduce and every all-gather as
push -> barrier kernel -> one copy-out per gathered tensor (+ the packing / unpacking copies around it). At T 5,376
that is 184 barrier launches (~2 ms) and 255 copy-outs (~0.9 ms) per mixed forward. This channel moves the
same bytes with the same arithmetic, without the barrier kernels:

- senders (a persistent grid) store a chunk of RC rows, then publish it with one release flag store (``bar.sync``,
  then ``atom.release.sys``: the chunk's stores are visible to whoever reads the flag) carrying the op's epoch + 1;
- receivers are launched with programmatic dependent launch (PDL), so they start while the senders still run: a
  dependent grid launches only after every sender CTA has started, so a spinning receiver never holds an SM a sender
  CTA waits for. Each receiver program waits for its chunk's flags (volatile spin, then ``fence.acq_rel.sys``) and
  then reduces it (reduce-scatter: FlashInfer's two-shot arithmetic, the statements of ``_rs_reduce_kernel``: FP32
  sum in rank order, one BF16 rounding, -0.0 -> +0.0) or copies it into the op's outputs (all-gather: every gathered
  tensor in one launch, in its own dtype and shape, no packing);
- flags carry absolute epochs (monotonic, never reset). Each op type alternates two buffers by its own device-side
  epoch, which the receiver kernel's last program bumps after ``griddepcontrol.wait`` (the sender grid is complete).
  A peer writes buffer e % 2 again at epoch e + 2 only after its epoch e + 1 receiver saw this rank's epoch e + 1
  chunks, which this rank sends after its epoch e receiver has finished (stream order), so no reset barrier is needed.

Graph replays of any size sequence stay consistent (epochs on the device, one per call on every rank, as today).
Exactness: data movement only; the reduction is today's, statement for statement ([internal] checks it bitwise, eager and
graph, and fuzzes the protocol with per-rank delays).
"""

import os

import torch
import torch.distributed as dist

from vllm.triton_utils import tl, triton

from . import resid_fast as _rf

WORLD = 4
RC_RS = int(os.environ.get("VLLM_NM4_SP_FLAGS_RC", "8") or 8)     # rows per reduce-scatter chunk (multiple of 4)
RC_AG = int(os.environ.get("VLLM_NM4_SP_FLAGS_RCG", "8") or 8)    # rows per all-gather chunk (multiple of 4)
P_SM = int(os.environ.get("VLLM_NM4_SP_FLAGS_PSM", "2") or 2)     # reduce-scatter sender CTAs per SM (persistent)
PG_SM = int(os.environ.get("VLLM_NM4_SP_FLAGS_PGSM", "1") or 1)   # all-gather sender CTAs per SM (persistent)
R_SM = int(os.environ.get("VLLM_NM4_SP_FLAGS_RSM", "2") or 2)     # receiver CTAs per SM (persistent)
RB = int(os.environ.get("VLLM_NM4_SP_FLAGS_RB", "4") or 4)        # rows per reduce-scatter tile
MAXK = 8                                                           # tensors per gather launch
_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
_PDL = {} if _INTERP else {"launch_pdl": True}
_SPIN = (1 << 31) - 1

if os.environ.get("TRITON_INTERPRET", "0") == "1":
    # The CPU interpreter has no inline asm (CPU preflight only: programs run one after another there).

    @triton.jit
    def _fence_sys():
        pass

    @triton.jit
    def _backoff():
        pass

    @triton.jit
    def _gdc_launch():
        pass

else:

    @triton.jit
    def _fence_sys():
        # acquire side of the flag protocol: after the spin's volatile (relaxed.sys) load saw the flag
        tl.inline_asm_elementwise("fence.acq_rel.sys; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)

    @triton.jit
    def _backoff():
        tl.inline_asm_elementwise("nanosleep.u32 64; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)

    @triton.jit
    def _gdc_launch():
        tl.inline_asm_elementwise("griddepcontrol.launch_dependents; // $0", "=r", [], dtype=tl.int32,
                                  is_pure=False, pack=1)


@triton.jit
def _sanitize(v):
    return tl.where(v.to(tl.int16, bitcast=True) == -32768, tl.zeros_like(v), v)


@triton.jit
def _wait_ge(F, want, SPIN: tl.constexpr):
    """Spin until *F >= want; 1 if it gave up (a dead peer: the error counter records it), else 0."""
    f = tl.load(F, volatile=True)
    it = 0
    while (f < want) & (it < SPIN):
        _backoff()
        f = tl.load(F, volatile=True)
        it += 1
    return (it >= SPIN).to(tl.int32)


@triton.jit
def _finish(EP, CTR, e, nprog, bad):
    """Receiver epilogue: after the sender grid completed, the last program bumps the op's epoch."""
    _rf._gdc_wait()
    if bad > 0:
        tl.atomic_add(CTR + 1, 1)
    d = tl.atomic_add(CTR, 1, sem="acq_rel", scope="gpu")
    if d == nprog - 1:
        tl.atomic_xchg(CTR, 0)
        tl.store(EP, e + 1)


@triton.jit
def _st_owner(C0, C1, C2, C3, owner, off, v, m):
    if owner == 0:
        tl.store(C0 + off, v, mask=m)
    elif owner == 1:
        tl.store(C1 + off, v, mask=m)
    elif owner == 2:
        tl.store(C2 + off, v, mask=m)
    else:
        tl.store(C3 + off, v, mask=m)


@triton.jit
def _flag_owner(F0, F1, F2, F3, owner, idx, val):
    if owner == 0:
        tl.atomic_xchg(F0 + idx, val, sem="release", scope="sys")
    elif owner == 1:
        tl.atomic_xchg(F1 + idx, val, sem="release", scope="sys")
    elif owner == 2:
        tl.atomic_xchg(F2 + idx, val, sem="release", scope="sys")
    else:
        tl.atomic_xchg(F3 + idx, val, sem="release", scope="sys")


# ----------------------------------------------------------------------------- reduce-scatter
@triton.jit(do_not_specialize=["NQ"])
def _rs_send_kernel(P0, P1, C0, C1, C2, C3, F0, F1, F2, F3, BND, EP, BUFSZ, NQ,
                    H0: tl.constexpr, H1: tl.constexpr, SLOT: tl.constexpr, WIDTH: tl.constexpr,
                    RANK: tl.constexpr, RC: tl.constexpr, MAXC: tl.constexpr, RB: tl.constexpr,
                    BC: tl.constexpr):
    # This rank's partial(s) -> slot RANK of each row's owner, chunk by chunk (q -> owner q % 4, chunk q // 4: the
    # running programs' stores use every NVLink peer at once), each chunk published by one flag on its owner.
    e = tl.load(EP)
    _gdc_launch()
    bufoff = (e % 2) * BUFSZ
    rr = tl.arange(0, RB)
    cc = tl.arange(0, BC)
    for q in tl.range(tl.program_id(0), NQ, tl.num_programs(0)):
        owner = q % 4
        c = q // 4
        lo = tl.load(BND + owner)
        hi = tl.load(BND + owner + 1)
        t0 = lo + c * RC
        t1 = tl.minimum(t0 + RC, hi)
        if t0 < t1:
            for tb in tl.range(t0, t1, RB):
                t = (tb + rr).to(tl.int64)
                mr = (t < t1)[:, None]
                jj = t - lo
                for cb in tl.static_range(0, H0, BC):
                    col = cb + cc
                    v = _sanitize(tl.load(P0 + t[:, None] * H0 + col[None, :], mask=mr, other=0.0))
                    _st_owner(C0, C1, C2, C3, owner, bufoff + (RANK * SLOT + jj[:, None]) * WIDTH + col[None, :],
                              v, mr)
                for cb in tl.static_range(0, H1, BC):
                    col = cb + cc
                    v = _sanitize(tl.load(P1 + t[:, None] * H1 + col[None, :], mask=mr, other=0.0))
                    _st_owner(C0, C1, C2, C3, owner,
                              bufoff + (RANK * SLOT + jj[:, None]) * WIDTH + H0 + col[None, :], v, mr)
            tl.debug_barrier()
            _flag_owner(F0, F1, F2, F3, owner, RANK * MAXC + c, e + 1)


@triton.jit(do_not_specialize=["N", "NCH"])
def _rs_recv_kernel(CL, FL, O0, O1, EP, CTR, BUFSZ, N, NCH,
                    H0: tl.constexpr, H1: tl.constexpr, SLOT: tl.constexpr, WIDTH: tl.constexpr,
                    RC: tl.constexpr, MAXC: tl.constexpr, RB: tl.constexpr, BC: tl.constexpr,
                    SPIN: tl.constexpr):
    # Items (chunk c, column tile) in chunk order over a persistent grid; each waits for chunk c's 4 flags.
    # FlashInfer's two-shot: acc = 0 + v0 + v1 + v2 + v3 (FP32, rank order), one BF16 rounding, -0.0 -> +0.0
    NCB: tl.constexpr = (H0 + H1) // BC
    e = tl.load(EP)
    bufoff = (e % 2) * BUFSZ
    rr = tl.arange(0, RB)
    cc = tl.arange(0, BC)
    bad = 0
    for w in tl.range(tl.program_id(0), NCH * NCB, tl.num_programs(0)):
        c = w // NCB
        cb = (w % NCB) * BC
        bad += _wait_ge(FL + c, e + 1, SPIN)
        bad += _wait_ge(FL + MAXC + c, e + 1, SPIN)
        bad += _wait_ge(FL + 2 * MAXC + c, e + 1, SPIN)
        bad += _wait_ge(FL + 3 * MAXC + c, e + 1, SPIN)
        _fence_sys()
        j0 = c * RC
        j1 = tl.minimum(j0 + RC, N)
        col = cb + cc
        for jb in tl.range(j0, j1, RB):
            j = (jb + rr).to(tl.int64)
            mr = (j < j1)[:, None]
            base = bufoff + j[:, None] * WIDTH + col[None, :]
            # .cg: peer-written data is read at L2 (the coherence point), never from a stale L1 line
            s0 = tl.load(CL + base, mask=mr, other=0.0, cache_modifier=".cg")
            s1 = tl.load(CL + base + SLOT * WIDTH, mask=mr, other=0.0, cache_modifier=".cg")
            s2 = tl.load(CL + base + 2 * SLOT * WIDTH, mask=mr, other=0.0, cache_modifier=".cg")
            s3 = tl.load(CL + base + 3 * SLOT * WIDTH, mask=mr, other=0.0, cache_modifier=".cg")
            acc = tl.zeros([RB, BC], dtype=tl.float32)
            acc = acc + s0.to(tl.float32)
            acc = acc + s1.to(tl.float32)
            acc = acc + s2.to(tl.float32)
            acc = acc + s3.to(tl.float32)
            tot = tl.zeros([RB, BC], dtype=tl.float32) + acc
            r = _sanitize(tot.to(tl.bfloat16))
            if cb < H0:
                tl.store(O0 + j[:, None] * H0 + col[None, :], r, mask=mr)
            else:
                tl.store(O1 + j[:, None] * H1 + (col - H0)[None, :], r, mask=mr)
    _finish(EP, CTR, e, tl.num_programs(0), bad)


# ----------------------------------------------------------------------------- all-gather
@triton.jit
def _push1(S, B0, B1, B2, B3, dbase, j0, j1, W, BW: tl.constexpr):
    # rows [j0, j1) of one [N, W]-word tensor (contiguous words [j0 W, j1 W)) -> every rank's region at dbase
    ar = tl.arange(0, BW)
    hi = j1 * W
    for i in tl.range(j0 * W, hi, BW):
        w = i + ar
        m = w < hi
        v = tl.load(S + w, mask=m, other=0)
        tl.store(B0 + dbase + w, v, mask=m)
        tl.store(B1 + dbase + w, v, mask=m)
        tl.store(B2 + dbase + w, v, mask=m)
        tl.store(B3 + dbase + w, v, mask=m)


@triton.jit
def _copy1(CL, O, rbase, t0, t1, W, BW: tl.constexpr):
    # rows [t0, t1) of one gathered [T, W]-word region (at rbase of this rank's buffer) -> the output tensor
    ar = tl.arange(0, BW)
    hi = t1 * W
    for i in tl.range(t0 * W, hi, BW):
        w = i + ar
        m = w < hi
        tl.store(O + w, tl.load(CL + rbase + w, mask=m, other=0, cache_modifier=".cg"), mask=m)


@triton.jit(do_not_specialize=["N", "NCH", "W0", "W1", "W2", "W3", "W4", "W5", "W6", "W7"])
def _ag_send_kernel(S0, S1, S2, S3, S4, S5, S6, S7, B0, B1, B2, B3, F0, F1, F2, F3, EP, BUFSZ, ROW0, N, NCH,
                    G1, G2, G3, G4, G5, G6, G7, W0, W1, W2, W3, W4, W5, W6, W7,
                    K: tl.constexpr, RANK: tl.constexpr, RC: tl.constexpr, MAXC: tl.constexpr,
                    BW: tl.constexpr):
    # This rank's rows [ROW0, ROW0 + N) of K tensors (W_k int32 words per row; region k at word offset G_k, G_0 = 0)
    # -> every rank's buffer, chunk by chunk (RC rows of every tensor), each chunk published by one flag per rank.
    e = tl.load(EP)
    _gdc_launch()
    bufoff = (e % 2) * BUFSZ
    for c in tl.range(tl.program_id(0), NCH, tl.num_programs(0)):
        j0 = c * RC
        j1 = tl.minimum(j0 + RC, N)
        _push1(S0, B0, B1, B2, B3, bufoff + ROW0 * W0, j0, j1, W0, BW)
        if K > 1:
            _push1(S1, B0, B1, B2, B3, bufoff + G1 + ROW0 * W1, j0, j1, W1, BW)
        if K > 2:
            _push1(S2, B0, B1, B2, B3, bufoff + G2 + ROW0 * W2, j0, j1, W2, BW)
        if K > 3:
            _push1(S3, B0, B1, B2, B3, bufoff + G3 + ROW0 * W3, j0, j1, W3, BW)
        if K > 4:
            _push1(S4, B0, B1, B2, B3, bufoff + G4 + ROW0 * W4, j0, j1, W4, BW)
        if K > 5:
            _push1(S5, B0, B1, B2, B3, bufoff + G5 + ROW0 * W5, j0, j1, W5, BW)
        if K > 6:
            _push1(S6, B0, B1, B2, B3, bufoff + G6 + ROW0 * W6, j0, j1, W6, BW)
        if K > 7:
            _push1(S7, B0, B1, B2, B3, bufoff + G7 + ROW0 * W7, j0, j1, W7, BW)
        tl.debug_barrier()
        idx = RANK * MAXC + c
        tl.atomic_xchg(F0 + idx, e + 1, sem="release", scope="sys")
        tl.atomic_xchg(F1 + idx, e + 1, sem="release", scope="sys")
        tl.atomic_xchg(F2 + idx, e + 1, sem="release", scope="sys")
        tl.atomic_xchg(F3 + idx, e + 1, sem="release", scope="sys")


@triton.jit(do_not_specialize=["MCH", "W0", "W1", "W2", "W3", "W4", "W5", "W6", "W7"])
def _ag_recv_kernel(CL, FL, O0, O1, O2, O3, O4, O5, O6, O7, EP, CTR, BUFSZ, MCH, B1, B2, B3, T,
                    G1, G2, G3, G4, G5, G6, G7, W0, W1, W2, W3, W4, W5, W6, W7,
                    K: tl.constexpr, RC: tl.constexpr, MAXC: tl.constexpr, BW: tl.constexpr,
                    SPIN: tl.constexpr):
    # Items (chunk c, source rank s) in chunk order over a persistent grid: chunk c of s's rows [B_s, B_{s+1}) ->
    # the same rows of every output (tile bounds are multiples of 128 and RC of 4: every chunk starts 16-byte
    # aligned in every tensor)
    e = tl.load(EP)
    bufoff = (e % 2) * BUFSZ
    bad = 0
    for w in tl.range(tl.program_id(0), MCH * 4, tl.num_programs(0)):
        c = w // 4
        s = w % 4
        lo = tl.where(s == 0, 0, tl.where(s == 1, B1, tl.where(s == 2, B2, B3)))
        hi = tl.where(s == 0, B1, tl.where(s == 1, B2, tl.where(s == 2, B3, T)))
        t0 = lo + c * RC
        t1 = tl.minimum(t0 + RC, hi)
        if t0 < t1:
            bad += _wait_ge(FL + s * MAXC + c, e + 1, SPIN)
            _fence_sys()
            _copy1(CL, O0, bufoff, t0, t1, W0, BW)
            if K > 1:
                _copy1(CL, O1, bufoff + G1, t0, t1, W1, BW)
            if K > 2:
                _copy1(CL, O2, bufoff + G2, t0, t1, W2, BW)
            if K > 3:
                _copy1(CL, O3, bufoff + G3, t0, t1, W3, BW)
            if K > 4:
                _copy1(CL, O4, bufoff + G4, t0, t1, W4, BW)
            if K > 5:
                _copy1(CL, O5, bufoff + G5, t0, t1, W5, BW)
            if K > 6:
                _copy1(CL, O6, bufoff + G6, t0, t1, W6, BW)
            if K > 7:
                _copy1(CL, O7, bufoff + G7, t0, t1, W7, BW)
    _finish(EP, CTR, e, tl.num_programs(0), bad)


# ----------------------------------------------------------------------------- channel
def _balanced(items: int, nprog: int) -> int:
    """A persistent grid of at most nprog programs in which every program runs the same number of items (+-1)."""
    rounds = triton.cdiv(items, max(1, nprog))
    return max(1, triton.cdiv(items, rounds))


def _as_words(t: torch.Tensor) -> torch.Tensor:
    assert t.is_contiguous(), "gathered tensors must be contiguous"
    return t.view(-1).view(torch.uint8).view(torch.int32) if t.numel() else t.new_empty(0, dtype=torch.int32)


class SpFlagChannel:
    """Push reduce-scatter / push all-gather on torch symmetric memory with per-chunk flags (the TP group of 4).

    Same buffers as sp_resid.SpChannel (two RS buffers of 4 slots, two AG buffers) plus two flag tables."""

    BC = 512        # reduce-scatter column tile (hidden and latent sizes are multiples of 512)
    BW = 2048       # all-gather words per inner step

    def __init__(self, cpu_group, rank: int, max_tokens: int, hidden: int, latent: int, ag_bytes_per_row: int):
        import torch.distributed._symmetric_memory as symm
        from .sp_resid import tile_bounds
        dev = torch.device("cuda", torch.cuda.current_device())
        self.rank, self.dev, self.max_tokens = rank, dev, max_tokens
        assert RC_RS % 4 == 0 and RC_AG % 4 == 0 and RC_RS % RB == 0, (RC_RS, RC_AG, RB)
        b = tile_bounds(max_tokens)
        self.slot = max(b[i + 1] - b[i] for i in range(WORLD))
        self.width = hidden + latent
        self.rs_elems = WORLD * self.slot * self.width
        self.ag_words = max_tokens * ag_bytes_per_row // 4
        self.maxc = self.slot          # chunks per (source, op) with any RC >= 1
        rs_bytes = 2 * self.rs_elems * 2
        ag_bytes = 2 * self.ag_words * 4
        fl_bytes = WORLD * self.maxc * 8
        total = rs_bytes + ag_bytes + 2 * fl_bytes
        buf = symm.empty(total, dtype=torch.uint8, device=dev)
        handle = symm.rendezvous(buf, cpu_group.group_name)
        peers = [handle.get_buffer(p, (total,), torch.uint8, storage_offset=0) for p in range(WORLD)]
        buf.zero_()
        # [0] RS epoch, [2] RS done count, [3] RS give-ups, [4] AG epoch, [6] AG done count, [7] AG give-ups
        self.ctr = torch.zeros(8, dtype=torch.int64, device=dev)
        torch.accelerator.synchronize()
        dist.barrier(group=cpu_group)
        o1, o2 = rs_bytes, rs_bytes + ag_bytes
        self.rs = [p[:o1].view(torch.bfloat16) for p in peers]
        self.ag = [p[o1:o2].view(torch.int32) for p in peers]
        self.fl_rs = [p[o2:o2 + fl_bytes].view(torch.int64) for p in peers]
        self.fl_ag = [p[o2 + fl_bytes:total].view(torch.int64) for p in peers]
        self._handle, self._buf, self.nbytes = handle, buf, total
        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        self.nprog, self.nprog_ag, self.nprog_rx = max(4, P_SM * nsm), max(4, PG_SM * nsm), max(4, R_SM * nsm)
        self.spin = _SPIN
        self._bnd: dict[tuple, torch.Tensor] = {}

    def errors(self) -> int:
        return int(self.ctr[3].item() + self.ctr[7].item())

    def bounds_tensor(self, bounds: list[int]) -> torch.Tensor:
        key = tuple(bounds)
        t = self._bnd.get(key)
        if t is None:
            t = self._bnd[key] = torch.tensor(bounds, dtype=torch.int64, device=self.dev)
        return t

    def rs_outs(self, parts, bounds, outs=None):
        p0 = parts[0]
        n = bounds[self.rank + 1] - bounds[self.rank]
        h1 = parts[1].shape[1] if len(parts) > 1 else 0
        o0 = outs[0] if outs else p0.new_empty((n, p0.shape[1]))
        o1 = (outs[1] if outs and len(outs) > 1 else p0.new_empty((n, h1))) if h1 else o0
        assert o0.is_contiguous() and o1.is_contiguous()
        return [o0, o1]

    def rs_send(self, parts, bounds):
        p0 = parts[0]
        p1 = parts[1] if len(parts) > 1 else p0
        h0, h1 = p0.shape[1], (parts[1].shape[1] if len(parts) > 1 else 0)
        assert h0 % self.BC == 0 and h1 % self.BC == 0 and h0 + h1 <= self.width, (h0, h1)
        assert p0.is_contiguous() and p1.is_contiguous()
        r0, r1 = bounds[self.rank], bounds[self.rank + 1]
        n = r1 - r0
        nmax = max(bounds[i + 1] - bounds[i] for i in range(WORLD))
        nq = WORLD * triton.cdiv(nmax, RC_RS)
        _rs_send_kernel[(_balanced(nq, self.nprog),)](
            p0, p1, self.rs[0], self.rs[1], self.rs[2], self.rs[3], self.fl_rs[0], self.fl_rs[1], self.fl_rs[2],
            self.fl_rs[3], self.bounds_tensor(bounds), self.ctr, self.rs_elems, nq, H0=h0, H1=h1, SLOT=self.slot,
            WIDTH=self.width, RANK=self.rank, RC=RC_RS, MAXC=self.maxc, RB=RB, BC=self.BC, num_warps=4)

    def rs_recv(self, parts, bounds, o):
        o0, o1 = o
        h0, h1 = parts[0].shape[1], (parts[1].shape[1] if len(parts) > 1 else 0)
        n = bounds[self.rank + 1] - bounds[self.rank]
        nch = triton.cdiv(n, RC_RS)
        _rs_recv_kernel[(min(nch * ((h0 + h1) // self.BC), self.nprog_rx),)](
            self.rs[self.rank], self.fl_rs[self.rank], o0, o1, self.ctr, self.ctr[2:], self.rs_elems, n, nch,
            H0=h0, H1=h1, SLOT=self.slot, WIDTH=self.width, RC=RC_RS, MAXC=self.maxc, RB=RB, BC=self.BC,
            SPIN=self.spin, num_warps=4, **_PDL)

    def reduce_scatter(self, parts: list[torch.Tensor], bounds: list[int],
                       outs: list[torch.Tensor] | None = None) -> list[torch.Tensor]:
        """1 or 2 [T, w] bf16 partials -> this rank's rows of each, reduced as FlashInfer's two-shot reduces (into
        `outs`, contiguous [rows, w] views, when given). = SpChannel.reduce_scatter, bit for bit."""
        o = self.rs_outs(parts, bounds, outs)
        self.rs_send(parts, bounds)
        self.rs_recv(parts, bounds, o)
        return o[:2] if len(parts) > 1 else o[:1]

    def gather(self, rows: list[torch.Tensor], bounds: list[int],
               specs: list[tuple] | None = None) -> list[torch.Tensor]:
        """Up to 8 tensors of this rank's rows (contiguous, bytes per row a multiple of 4) -> [T, ...] tensors of
        every rank's rows, each in its own shape / dtype (or `specs[i]` = (shape, dtype) with the same row bytes)."""
        T, r0, r1 = bounds[-1], bounds[self.rank], bounds[self.rank + 1]
        n = r1 - r0
        k = len(rows)
        assert 1 <= k <= MAXK and all(t.shape[0] == n for t in rows), [tuple(t.shape) for t in rows]
        words = [(t.numel() * t.element_size()) // max(1, n) // 4 for t in rows]
        assert all(w * 4 * n == t.numel() * t.element_size() for w, t in zip(words, rows))
        outs, g, o = [], [], 0
        for i, t in enumerate(rows):
            shape, dt = specs[i] if specs else ((T,) + tuple(t.shape[1:]), t.dtype)
            out = torch.empty(shape, dtype=dt, device=self.dev)
            assert out.numel() * out.element_size() == T * words[i] * 4, (shape, dt, words[i])
            outs.append(out)
            g.append(o)
            o += T * words[i]
        assert o <= self.ag_words, (o, self.ag_words)
        self.ag_send(rows, bounds, words, g)
        self.ag_recv(outs, bounds, words, g)
        return outs

    def ag_send(self, rows, bounds, words, g):
        r0, r1 = bounds[self.rank], bounds[self.rank + 1]
        n, k = r1 - r0, len(rows)
        src = [_as_words(t) for t in rows] + [self.ag[self.rank]] * (MAXK - k)
        w8 = words + [0] * (MAXK - k)
        g8 = g + [0] * (MAXK - k)
        nch = triton.cdiv(n, RC_AG)
        _ag_send_kernel[(_balanced(nch, self.nprog_ag),)](
            *src, self.ag[0], self.ag[1], self.ag[2], self.ag[3], self.fl_ag[0], self.fl_ag[1], self.fl_ag[2],
            self.fl_ag[3], self.ctr[4:], self.ag_words, r0, n, nch, *g8[1:], *w8, K=k, RANK=self.rank,
            RC=RC_AG, MAXC=self.maxc, BW=self.BW, num_warps=4)

    def ag_recv(self, outs, bounds, words, g):
        T, k = bounds[-1], len(outs)
        dst = [_as_words(t) for t in outs] + [self.ag[self.rank]] * (MAXK - k)
        w8 = words + [0] * (MAXK - k)
        g8 = g + [0] * (MAXK - k)
        nmax = max(bounds[i + 1] - bounds[i] for i in range(WORLD))
        mch = triton.cdiv(nmax, RC_AG)
        _ag_recv_kernel[(min(mch * WORLD, self.nprog_rx),)](
            self.ag[self.rank], self.fl_ag[self.rank], *dst, self.ctr[4:], self.ctr[6:], self.ag_words,
            mch, bounds[1], bounds[2], bounds[3], T, *g8[1:], *w8, K=k, RC=RC_AG,
            MAXC=self.maxc, BW=self.BW, SPIN=self.spin, num_warps=4, **_PDL)

    def all_gather(self, rows: list[torch.Tensor], bounds: list[int]) -> list[torch.Tensor]:
        """SpChannel.all_gather's contract: up to 4 tensors (bytes per row a multiple of 4) -> fresh [T, bytes]
        uint8 tensors."""
        T = bounds[-1]
        specs = []
        for t in rows:
            nb = (t.numel() * t.element_size()) // max(1, t.shape[0])
            specs.append(((T, nb), torch.uint8))
        return self.gather([t.contiguous() for t in rows], bounds, specs)
