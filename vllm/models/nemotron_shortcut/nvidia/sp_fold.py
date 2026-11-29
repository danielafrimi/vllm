# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron Shortcut: the sequence-parallel channel with each barrier folded into its receiver (``VLLM_NM4_SP_FOLD=1``,
default off).

``sp_resid.SpChannel`` runs a reduce-scatter as scatter -> barrier kernel -> reduce, and an all-gather as push ->
barrier kernel -> one copy-out per gathered tensor, with packing / unpacking copies around it in sp_resid's step 4
(torch.cat before, slicing / dtype copies after). In a T 5,376 mixed forward the 184 barrier kernels cost
~10.7 us each, the 255 copy-outs ~0.9 ms, the packing ~180 small kernels. This channel moves the same bytes with the
same arithmetic and no barrier kernel:

- senders: today's scatter (its many small CTAs; one epoch store added), and a push that copies every gathered tensor
  (up to 8, each in its own dtype and shape: no packing) in flat 1,024-word blocks to the 4 ranks' buffers;
- receivers: the reduce (today's statements) and one copy-out launch for all gathered tensors. Each starts with the
  barrier: program 0 publishes the op's epoch to the 4 ranks (fence.acq_rel.sys, then 4 relaxed sys-scope atomic
  max: a release pattern with the 4 stores in flight together), and every program waits until the 4 flags of its
  rank reach the epoch (one lane per flag polls), then runs fence.acq_rel.sys and a CTA barrier before it reads the
  buffer;
- epochs: senders read EPS (ep[0]: the buffer parity) and copy it to EPR (ep[2]); receivers read EPR and their program
  0 writes EPS = EPR + 1. No kernel writes a word its own programs read, and stream order puts each write before the
  next kernel's reads. Flags carry absolute epochs (monotonic; atomic max, so a duplicate or late store never moves
  one back). A rank writes buffer e % 2 again at epoch e + 2 only after every peer published e + 1, which a peer does
  after its epoch-e receiver finished (stream order), as with today's barrier;
- a waiting program that has spun FALLBACK times publishes as well (idempotent): progress never depends on program 0
  being dispatched first;
- ``VLLM_NM4_SP_FOLD_PDL=1``: receivers are launched with programmatic dependent launch. They wait in
  griddepcontrol.wait, which hides the launch gap, and read the epoch after it.

Graph replays of any size sequence stay consistent (device-side epochs, one per call on every rank, as today).
Exactness: data movement only; the reduce is ``_rs_reduce_kernel``'s statements (sanitize, FP32 0 + v0 + v1 + v2 + v3
in rank order, one BF16 rounding, sanitize). [internal] checks it bitwise against SpChannel, eager and in graphs, and fuzzes
the protocol with per-rank delays.
"""

import os

import torch

from vllm.triton_utils import tl, triton

from .sp_resid import WORLD, SpChannel, _sanitize

PDL = os.environ.get("VLLM_NM4_SP_FOLD_PDL", "0") == "1"       # receivers launched with PDL
SLEEP = os.environ.get("VLLM_NM4_SP_FOLD_SLEEP", "1") == "1"   # nanosleep 64 between polls
FALLBACK = 1 << 16                                             # polls before a waiting program publishes too
MAXK = 8                                                       # tensors per gather
_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"

if _INTERP:
    # The CPU interpreter has no inline asm (CPU preflight only: programs run one after another there).

    @triton.jit
    def _fence_sys():
        pass

    @triton.jit
    def _backoff():
        pass

    @triton.jit
    def _gdc_wait():
        pass

else:

    @triton.jit
    def _fence_sys():
        tl.inline_asm_elementwise("fence.acq_rel.sys; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)

    @triton.jit
    def _backoff():
        tl.inline_asm_elementwise("nanosleep.u32 64; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)

    @triton.jit
    def _gdc_wait():
        # returns at once unless launched with PDL; then: the sender grid completed and its writes are visible
        tl.inline_asm_elementwise("griddepcontrol.wait; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _publish(F0, F1, F2, F3, RANK: tl.constexpr, e1):
    """Epoch e1 into slot RANK of the 4 ranks' flag tables. The fence makes the 4 relaxed stores a release pattern
    (the sender kernel's writes, complete in stream order, are visible to whoever observes a flag); no fence between
    them, so the 4 stores are in flight together. Results unused: one thread issues them, nobody waits."""
    _fence_sys()
    tl.atomic_max(F0 + RANK, e1, sem="relaxed", scope="sys")
    tl.atomic_max(F1 + RANK, e1, sem="relaxed", scope="sys")
    tl.atomic_max(F2 + RANK, e1, sem="relaxed", scope="sys")
    tl.atomic_max(F3 + RANK, e1, sem="relaxed", scope="sys")


@triton.jit
def _wait_flags(FL, e1, F0, F1, F2, F3, RANK: tl.constexpr, SPIN: tl.constexpr, FALLBACK: tl.constexpr,
                NL: tl.constexpr, SLEEP: tl.constexpr):
    """Wait until this rank's 4 flags reach e1. Lanes 0-3 poll (volatile = relaxed.sys loads; one request per poll per
    program). Then fence.acq_rel.sys (an acquire pattern for the polling lanes) and a CTA barrier, which carries it to
    every thread before any buffer load. 1 if it gave up (a dead peer: the error flag records it), else 0."""
    lane = tl.arange(0, NL)
    pm = lane < 4
    f = tl.load(FL + lane, mask=pm, other=0x7FFFFFFFFFFFFFFF, volatile=True)
    m = tl.min(f, axis=0)
    it = 0
    while (m < e1) & (it < SPIN):
        if SLEEP:
            _backoff()
        it += 1
        if it == FALLBACK:
            _publish(F0, F1, F2, F3, RANK, e1)
        f = tl.load(FL + lane, mask=pm, other=0x7FFFFFFFFFFFFFFF, volatile=True)
        m = tl.min(f, axis=0)
    _fence_sys()
    tl.debug_barrier()
    return (it >= SPIN).to(tl.int32)


# ----------------------------------------------------------------------------- reduce-scatter
@triton.jit
def _rs_scatter_fold_kernel(P0, P1, C0, C1, C2, C3, BND, EP, BUFSZ,
                            H0: tl.constexpr, H1: tl.constexpr, NB0: tl.constexpr,
                            SLOT: tl.constexpr, WIDTH: tl.constexpr, RANK: tl.constexpr, BLOCK: tl.constexpr):
    # sp_resid._rs_scatter_kernel + program 0 copies EPS to EPR for the receiver. This rank's partial(s) -> slot RANK
    # of each row's owner; program q -> owner q % 4, row bounds[owner] + q // 4 (every NVLink peer at once).
    e = tl.load(EP)
    BUFOFF = (e % 2).to(tl.int64) * BUFSZ
    cb = tl.program_id(0)
    q = tl.program_id(1)
    if (cb == 0) & (q == 0):
        tl.store(EP + 2, e)
    owner = q % 4
    jj = (q // 4).to(tl.int64)
    t = tl.load(BND + owner).to(tl.int64) + jj
    if t < tl.load(BND + owner + 1).to(tl.int64):
        ar = tl.arange(0, BLOCK)
        if cb < NB0:
            col = cb * BLOCK + ar
            m = col < H0
            v = tl.load(P0 + t * H0 + col, mask=m, other=0.0)
            colw = col
        else:
            col = (cb - NB0) * BLOCK + ar
            m = col < H1
            v = tl.load(P1 + t * H1 + col, mask=m, other=0.0)
            colw = H0 + col
        v = _sanitize(v)
        off = BUFOFF + (RANK * SLOT + jj) * WIDTH + colw
        if owner == 0:
            tl.store(C0 + off, v, mask=m)
        elif owner == 1:
            tl.store(C1 + off, v, mask=m)
        elif owner == 2:
            tl.store(C2 + off, v, mask=m)
        else:
            tl.store(C3 + off, v, mask=m)


@triton.jit(do_not_specialize=["N"])
def _rs_reduce_fold_kernel(CL, O0, O1, EP, F0, F1, F2, F3, FL, BUFSZ, N,
                           H0: tl.constexpr, H1: tl.constexpr, NB0: tl.constexpr, SLOT: tl.constexpr,
                           WIDTH: tl.constexpr, RANK: tl.constexpr, SPIN: tl.constexpr, FALLBACK: tl.constexpr,
                           NL: tl.constexpr, SLEEP: tl.constexpr, BLOCK: tl.constexpr):
    # The barrier, then sp_resid._rs_reduce_kernel's statements on rows j < N (grid rows >= 1 even when N == 0: the
    # barrier runs on every rank). FlashInfer's two-shot: acc = 0 + v0 + v1 + v2 + v3 (FP32, rank order), one BF16
    # rounding, -0.0 -> +0.0.
    _gdc_wait()
    e = tl.load(EP + 2)
    e1 = e + 1
    cb = tl.program_id(0)
    j = tl.program_id(1).to(tl.int64)
    first = (cb == 0) & (j == 0)
    if first:
        _publish(F0, F1, F2, F3, RANK, e1)
    bad = _wait_flags(FL, e1, F0, F1, F2, F3, RANK, SPIN, FALLBACK, NL, SLEEP)
    if first:
        tl.store(EP, e1)
    if bad > 0:
        tl.store(EP + 1, 1)
    if j < N:
        BUFOFF = (e % 2).to(tl.int64) * BUFSZ
        ar = tl.arange(0, BLOCK)
        if cb < NB0:
            col = cb * BLOCK + ar
            m = col < H0
            colw = col
        else:
            col = (cb - NB0) * BLOCK + ar
            m = col < H1
            colw = H0 + col
        base = BUFOFF + j * WIDTH + colw
        s0 = tl.load(CL + base, mask=m, other=0.0, cache_modifier=".cg")
        s1 = tl.load(CL + base + SLOT * WIDTH, mask=m, other=0.0, cache_modifier=".cg")
        s2 = tl.load(CL + base + 2 * SLOT * WIDTH, mask=m, other=0.0, cache_modifier=".cg")
        s3 = tl.load(CL + base + 3 * SLOT * WIDTH, mask=m, other=0.0, cache_modifier=".cg")
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        acc = acc + s0.to(tl.float32)
        acc = acc + s1.to(tl.float32)
        acc = acc + s2.to(tl.float32)
        acc = acc + s3.to(tl.float32)
        tot = tl.zeros([BLOCK], dtype=tl.float32) + acc
        r = _sanitize(tot.to(tl.bfloat16))
        if cb < NB0:
            tl.store(O0 + j * H0 + col, r, mask=m)
        else:
            tl.store(O1 + j * H1 + col, r, mask=m)


# ----------------------------------------------------------------------------- all-gather
@triton.jit
def _push_blk(S, C0, C1, C2, C3, dst, nw, b, BLOCK: tl.constexpr):
    # words [b BLOCK, (b + 1) BLOCK) of one tensor's rows (contiguous) -> the same words at dst of every rank's buffer
    i = b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < nw
    v = tl.load(S + i, mask=m, other=0)
    tl.store(C0 + dst + i, v, mask=m)
    tl.store(C1 + dst + i, v, mask=m)
    tl.store(C2 + dst + i, v, mask=m)
    tl.store(C3 + dst + i, v, mask=m)


@triton.jit(do_not_specialize=["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"])
def _ag_push_fold_kernel(S0, S1, S2, S3, S4, S5, S6, S7, C0, C1, C2, C3, EP, BUFSZ,
                         D0, D1, D2, D3, D4, D5, D6, D7, N0, N1, N2, N3, N4, N5, N6, N7,
                         B1, B2, B3, B4, B5, B6, B7, B8, K: tl.constexpr, BLOCK: tl.constexpr):
    # Tensor k: this rank's N_k words (its rows, contiguous) -> words [D_k, D_k + N_k) of every rank's buffer (D_k =
    # region of k + first row x row words); programs [B_k, B_{k+1}) copy tensor k (B_0 = 0) in BLOCK-word blocks.
    # Program 0 copies EPS to EPR for the receiver.
    e = tl.load(EP)
    bo = (e % 2).to(tl.int64) * BUFSZ
    p = tl.program_id(0)
    if p == 0:
        tl.store(EP + 2, e)
    if p < B1:
        _push_blk(S0, C0, C1, C2, C3, bo + D0, N0, p, BLOCK)
    if K > 1:
        if (p >= B1) & (p < B2):
            _push_blk(S1, C0, C1, C2, C3, bo + D1, N1, p - B1, BLOCK)
    if K > 2:
        if (p >= B2) & (p < B3):
            _push_blk(S2, C0, C1, C2, C3, bo + D2, N2, p - B2, BLOCK)
    if K > 3:
        if (p >= B3) & (p < B4):
            _push_blk(S3, C0, C1, C2, C3, bo + D3, N3, p - B3, BLOCK)
    if K > 4:
        if (p >= B4) & (p < B5):
            _push_blk(S4, C0, C1, C2, C3, bo + D4, N4, p - B4, BLOCK)
    if K > 5:
        if (p >= B5) & (p < B6):
            _push_blk(S5, C0, C1, C2, C3, bo + D5, N5, p - B5, BLOCK)
    if K > 6:
        if (p >= B6) & (p < B7):
            _push_blk(S6, C0, C1, C2, C3, bo + D6, N6, p - B6, BLOCK)
    if K > 7:
        if (p >= B7) & (p < B8):
            _push_blk(S7, C0, C1, C2, C3, bo + D7, N7, p - B7, BLOCK)


@triton.jit
def _copy_blk(CL, O, src, nw, b, BLOCK: tl.constexpr):
    # words [b BLOCK, (b + 1) BLOCK) of one gathered region (at src of this rank's buffer) -> the output tensor
    i = b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < nw
    tl.store(O + i, tl.load(CL + src + i, mask=m, other=0, cache_modifier=".cg"), mask=m)


@triton.jit(do_not_specialize=["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"])
def _ag_copy_fold_kernel(CL, O0, O1, O2, O3, O4, O5, O6, O7, EP, F0, F1, F2, F3, FL, BUFSZ,
                         G0, G1, G2, G3, G4, G5, G6, G7, N0, N1, N2, N3, N4, N5, N6, N7,
                         B1, B2, B3, B4, B5, B6, B7, B8, K: tl.constexpr, RANK: tl.constexpr, SPIN: tl.constexpr,
                         FALLBACK: tl.constexpr, NL: tl.constexpr, SLEEP: tl.constexpr, BLOCK: tl.constexpr):
    # The barrier, then every gathered tensor in one launch: region k (G_k, N_k = T x row words) -> output k; programs
    # [B_k, B_{k+1}) copy tensor k (sp_resid's copy-out per tensor, fused).
    _gdc_wait()
    e = tl.load(EP + 2)
    e1 = e + 1
    p = tl.program_id(0)
    if p == 0:
        _publish(F0, F1, F2, F3, RANK, e1)
    bad = _wait_flags(FL, e1, F0, F1, F2, F3, RANK, SPIN, FALLBACK, NL, SLEEP)
    if p == 0:
        tl.store(EP, e1)
    if bad > 0:
        tl.store(EP + 1, 1)
    bo = (e % 2).to(tl.int64) * BUFSZ
    if p < B1:
        _copy_blk(CL, O0, bo + G0, N0, p, BLOCK)
    if K > 1:
        if (p >= B1) & (p < B2):
            _copy_blk(CL, O1, bo + G1, N1, p - B1, BLOCK)
    if K > 2:
        if (p >= B2) & (p < B3):
            _copy_blk(CL, O2, bo + G2, N2, p - B2, BLOCK)
    if K > 3:
        if (p >= B3) & (p < B4):
            _copy_blk(CL, O3, bo + G3, N3, p - B3, BLOCK)
    if K > 4:
        if (p >= B4) & (p < B5):
            _copy_blk(CL, O4, bo + G4, N4, p - B4, BLOCK)
    if K > 5:
        if (p >= B5) & (p < B6):
            _copy_blk(CL, O5, bo + G5, N5, p - B5, BLOCK)
    if K > 6:
        if (p >= B6) & (p < B7):
            _copy_blk(CL, O6, bo + G6, N6, p - B6, BLOCK)
    if K > 7:
        if (p >= B7) & (p < B8):
            _copy_blk(CL, O7, bo + G7, N7, p - B7, BLOCK)


# ----------------------------------------------------------------------------- channel
def _as_words(t: torch.Tensor) -> torch.Tensor:
    assert t.is_contiguous(), "gathered tensors must be contiguous"
    return t.view(-1).view(torch.uint8).view(torch.int32) if t.numel() else t.new_empty(0, dtype=torch.int32)


def _starts(nwords: list[int], block: int) -> list[int]:
    """Program ranges per tensor: [0, B_1, ..., B_8] with B_k = sum of the first k tensors' block counts."""
    out, s = [0], 0
    for w in nwords:
        s += triton.cdiv(w, block)
        out.append(s)
    return out


class SpFoldChannel(SpChannel):
    """SpChannel's buffers and contract, with each barrier folded into the receiver kernel (module docstring).

    ep: [0] EPS (senders' epoch = buffer parity), [1] give-up flag, [2] EPR (receivers' epoch)."""

    PUSH_BLOCK = 1024
    COPY_BLOCK = 4096

    def __init__(self, cpu_group, rank: int, max_tokens: int, hidden: int, latent: int, ag_bytes_per_row: int):
        super().__init__(cpu_group, rank, max_tokens, hidden, latent, ag_bytes_per_row)
        self.pdl, self.sleep, self.fallback = PDL, SLEEP, FALLBACK

    def _rx(self) -> dict:
        return {"launch_pdl": True} if self.pdl and not _INTERP else {}

    def rs_send(self, parts: list[torch.Tensor], bounds: list[int]) -> None:
        p0 = parts[0]
        p1 = parts[1] if len(parts) > 1 else p0
        h0, h1 = p0.shape[1], (parts[1].shape[1] if len(parts) > 1 else 0)
        nb0, nb1 = triton.cdiv(h0, self.BLOCK), (triton.cdiv(h1, self.BLOCK) if h1 else 0)
        nmax = max(bounds[i + 1] - bounds[i] for i in range(WORLD))
        _rs_scatter_fold_kernel[(nb0 + nb1, WORLD * max(1, nmax))](
            p0, p1, self.rs[0], self.rs[1], self.rs[2], self.rs[3], self.bounds_tensor(bounds), self.ep,
            self.rs_elems, H0=h0, H1=h1, NB0=nb0, SLOT=self.slot, WIDTH=self.width, RANK=self.rank,
            BLOCK=self.BLOCK, num_warps=4)

    def rs_recv(self, parts: list[torch.Tensor], bounds: list[int], o0: torch.Tensor, o1: torch.Tensor) -> None:
        h0, h1 = parts[0].shape[1], (parts[1].shape[1] if len(parts) > 1 else 0)
        nb0, nb1 = triton.cdiv(h0, self.BLOCK), (triton.cdiv(h1, self.BLOCK) if h1 else 0)
        n = bounds[self.rank + 1] - bounds[self.rank]
        _rs_reduce_fold_kernel[(nb0 + nb1, max(1, n))](
            self.rs[self.rank], o0, o1, self.ep, self.fl[0], self.fl[1], self.fl[2], self.fl[3],
            self.fl[self.rank], self.rs_elems, n, H0=h0, H1=h1, NB0=nb0, SLOT=self.slot, WIDTH=self.width,
            RANK=self.rank, SPIN=self.spin, FALLBACK=self.fallback, NL=128, SLEEP=self.sleep, BLOCK=self.BLOCK,
            num_warps=4, **self._rx())

    def reduce_scatter(self, parts: list[torch.Tensor], bounds: list[int],
                       outs: list[torch.Tensor] | None = None) -> list[torch.Tensor]:
        """= SpChannel.reduce_scatter, bit for bit: 1 or 2 [T, w] bf16 partials -> this rank's rows of each (into
        `outs`, contiguous [rows, w] views, when given)."""
        p0 = parts[0]
        h0, h1 = p0.shape[1], (parts[1].shape[1] if len(parts) > 1 else 0)
        n = bounds[self.rank + 1] - bounds[self.rank]
        o0 = outs[0] if outs else p0.new_empty((n, h0))
        o1 = (outs[1] if outs and len(outs) > 1 else p0.new_empty((n, h1))) if h1 else o0
        assert all(t.is_contiguous() for t in parts) and o0.is_contiguous() and o1.is_contiguous()
        self.rs_send(parts, bounds)
        self.rs_recv(parts, bounds, o0, o1)
        return [o0, o1] if h1 else [o0]

    def ag_plan(self, rows: list[torch.Tensor], bounds: list[int], specs: list[tuple] | None = None) -> dict:
        """Output tensors and buffer regions of one gather (see gather)."""
        T, r0, r1 = bounds[-1], bounds[self.rank], bounds[self.rank + 1]
        n = r1 - r0
        k = len(rows)
        assert 1 <= k <= MAXK and all(t.shape[0] == n for t in rows), [tuple(t.shape) for t in rows]
        words = []
        for t in rows:
            nb = t.numel() * t.element_size()
            w = nb // max(1, n) // 4
            assert w * 4 * n == nb, ("bytes per row must be a multiple of 4", tuple(t.shape), t.dtype)
            words.append(w)
        outs, regs, o = [], [], 0
        for i, t in enumerate(rows):
            shape, dt = specs[i] if specs else ((T,) + tuple(t.shape[1:]), t.dtype)
            out = torch.empty(shape, dtype=dt, device=self.dev)
            assert out.numel() * out.element_size() == T * words[i] * 4, (shape, dt, words[i])
            outs.append(out)
            regs.append(o)
            o += T * words[i]
        assert o <= self.ag_words, (o, self.ag_words)
        return {"k": k, "n": n, "r0": r0, "T": T, "words": words, "regs": regs, "outs": outs}

    def ag_send(self, rows: list[torch.Tensor], plan: dict) -> None:
        # tensor i's n * w_i words (its rows) -> words [reg_i + r0 w_i, ...) of every rank's buffer
        k, n, r0, words, pad = plan["k"], plan["n"], plan["r0"], plan["words"], MAXK - plan["k"]
        src = [_as_words(t) for t in rows] + [self.ag[self.rank]] * pad
        pd = [plan["regs"][i] + r0 * words[i] for i in range(k)] + [0] * pad
        pn = [n * w for w in words] + [0] * pad
        pb = _starts(pn, self.PUSH_BLOCK)
        _ag_push_fold_kernel[(max(1, pb[-1]),)](
            *src, self.ag[0], self.ag[1], self.ag[2], self.ag[3], self.ep, self.ag_words, *pd, *pn, *pb[1:],
            K=k, BLOCK=self.PUSH_BLOCK, num_warps=4)

    def ag_recv(self, plan: dict) -> None:
        # the barrier, then region i (T * w_i words at reg_i) -> output i, every tensor in one launch
        k, T, words, pad = plan["k"], plan["T"], plan["words"], MAXK - plan["k"]
        dst = [_as_words(t) for t in plan["outs"]] + [self.ag[self.rank]] * pad
        cg = plan["regs"] + [0] * pad
        cn = [T * w for w in words] + [0] * pad
        cb = _starts(cn, self.COPY_BLOCK)
        _ag_copy_fold_kernel[(max(1, cb[-1]),)](
            self.ag[self.rank], *dst, self.ep, self.fl[0], self.fl[1], self.fl[2], self.fl[3], self.fl[self.rank],
            self.ag_words, *cg, *cn, *cb[1:], K=k, RANK=self.rank, SPIN=self.spin, FALLBACK=self.fallback, NL=256,
            SLEEP=self.sleep, BLOCK=self.COPY_BLOCK, num_warps=8, **self._rx())

    def gather(self, rows: list[torch.Tensor], bounds: list[int],
               specs: list[tuple] | None = None) -> list[torch.Tensor]:
        """Up to 8 contiguous tensors of this rank's rows (bytes per row a multiple of 4) -> [T, ...] tensors of every
        rank's rows, each in its own shape / dtype, or specs[i] = (shape, dtype) with the same bytes per row."""
        plan = self.ag_plan(rows, bounds, specs)
        self.ag_send(rows, plan)
        self.ag_recv(plan)
        return plan["outs"]

    def all_gather(self, rows: list[torch.Tensor], bounds: list[int]) -> list[torch.Tensor]:
        """SpChannel.all_gather's contract: up to 4 tensors (bytes per row a multiple of 4) -> fresh [T, bytes]
        uint8 tensors."""
        T = bounds[-1]
        rows = [t.contiguous() for t in rows]
        specs = [((T, (t.numel() * t.element_size()) // max(1, t.shape[0])), torch.uint8) for t in rows]
        return self.gather(rows, bounds, specs)
