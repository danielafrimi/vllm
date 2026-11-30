# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron Shortcut: sequence-parallel block boundaries in mixed steps (``VLLM_NM4_SP``, default off).

At TP4 every block boundary all-reduces the branch output on all T rows, then every rank runs the same wide-residual
kernel (3 FP32 streams), the same norms / quants and the same replicated layers (router, routing chain, latent
fc1 / fc2, SDSA indexer q/k) on all T rows. With ``VLLM_NM4_SP=<min rows>`` (needs ``VLLM_NM4_RQ``'s backbone, TP 4,
no DP / PP), a forward of ``T >= min rows`` (mixed steps: piecewise graphs at capture sizes; decode keeps today's
path) runs every boundary as one op, ``nm4_sp_boundary``:

1. the reduction: today's all-reduce (``VLLM_NM4_SP_RS=0``, default: exact at every T) or an exact reduce-scatter
   (``VLLM_NM4_SP_RS=1``: FlashInfer's two-shot arithmetic, FP32 sum in rank order, one BF16 rounding, -0.0 -> +0.0,
   used only up to the size FlashInfer's all-reduce serves, so the rows equal today's bit for bit);
2. r3's boundary kernel (``resid_quant.resid_fused_q``) on this rank's rows only: 128-row tiles, rank r owns tiles
   [r n / 4, (r + 1) n / 4) of n = T / 128 (whole tiles keep NVFP4's swizzled scale factors contiguous per rank);
3. the next block's replicated consumers on those rows (the latent fc1 + router + routing of a shortcut block, the
   indexer q / k projections of an SDSA block), with the same modules and kernels as today;
4. one packed all-gather (torch symmetric memory, push + flag barrier) of what the next block's tensor-parallel ops
   read: NVFP4 data + scale factors, the qkv FP8 read, latent, routing, indexer q / k.

Shapes never change, so torch.compile's dynamic T and the piecewise graphs see the same graph for every T: the op
branches on T inside. In a sequence-parallel forward the streams tensor [T, 3H] holds this rank's rows in its first n
rows ("compact"); the gathered tensors are full. The op computes the next block's consumers in every forward (on all
rows below the threshold), so the traced backbone has one path. The symmetric buffer of a call is chosen on the device
from the barrier epoch (one barrier per call, the same count on every rank), so CUDA-graph replays of any size
sequence stay consistent; every call consumes its buffer before its rank reaches the next barrier (reduce, copy-out).

[internal]: one-block microbenchmark and kernel-level checks.
"""

import os

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from . import resid_fast as _rf
from . import resid_quant as _rq

logger = init_logger(__name__)

WORLD = 4
SP_MIN = int(os.environ.get("VLLM_NM4_SP", "0") or 0)          # 0 = off
SP_RS = os.environ.get("VLLM_NM4_SP_RS", "0") == "1"            # exact reduce-scatter instead of all-reduce + rows
# MoE ends: latent fc2 (FlashInfer FP8, autotuned per M) on this rank's rows instead of all rows (with the RS: the
# latent reduce-scattered with the shared output): faster, not bit-identical (accumulation reorder)
SP_FC2_ROWS = os.environ.get("VLLM_NM4_SP_FC2_ROWS", "0") == "1"
# SDSA consumers: the indexer q / k GEMMs (FlashInfer FP8, autotuned per M) at M = this rank's rows instead of
# today's M = T: fewer rows, not bit-identical (accumulation reorder)
SP_IDX_ROWS = os.environ.get("VLLM_NM4_SP_IDX_ROWS", "0") == "1"
# The channel on per-chunk flags (sp_flagch.py, [internal]): no barrier kernels, receivers overlapped with the senders
# (PDL), every gathered tensor in one launch in its own shape / dtype (no packing / unpacking copies). Data movement
# only: the same bytes, the same reduction statements (exact).
SP_FLAGS = os.environ.get("VLLM_NM4_SP_FLAGS", "0") == "1"
# The channel with each barrier folded into its receiver kernel (sp_fold.py, [internal]): no barrier kernels, one copy-out
# launch per gather, every gathered tensor in its own dtype / shape (no packing / unpacking copies). Data movement
# only: the same bytes, the same reduction statements (exact).
SP_FOLD = os.environ.get("VLLM_NM4_SP_FOLD", "0") == "1"

_MODEL = None
_CH = None
_RS_MAX_BYTES = 0    # largest [T, w] bf16 partial FlashInfer's all-reduce serves (the RS's exactness range)


def enabled() -> bool:
    return SP_MIN > 0


def tile_bounds(T: int, world: int = WORLD) -> list[int]:
    n = -(-T // 128)
    b = [min(T, ((r * n) // world) * 128) for r in range(world + 1)]
    b[-1] = T
    return b


# ----------------------------------------------------------------------------- Triton: exact RS, push AG, barrier
@triton.jit
def _sanitize(v):
    return tl.where(v.to(tl.int16, bitcast=True) == -32768, tl.zeros_like(v), v)


@triton.jit
def _rs_scatter_kernel(P0, P1, C0, C1, C2, C3, BND, EP, BUFSZ,
                       H0: tl.constexpr, H1: tl.constexpr, NB0: tl.constexpr,
                       SLOT: tl.constexpr, WIDTH: tl.constexpr, RANK: tl.constexpr, BLOCK: tl.constexpr):
    # This rank's partial(s) -> slot RANK of each row's owner. Consecutive programs target different owners (program
    # q -> owner q % 4, row bounds[owner] + q // 4), so the running programs' stores use every NVLink peer at once
    #. Buffer = barrier epoch % 2.
    BUFOFF = (tl.load(EP) % 2).to(tl.int64) * BUFSZ
    cb = tl.program_id(0)
    q = tl.program_id(1)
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


@triton.jit
def _rs_reduce_kernel(CL, O0, O1, EP, BUFSZ, H0: tl.constexpr, H1: tl.constexpr, NB0: tl.constexpr,
                      SLOT: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    # FlashInfer's two-shot: acc = 0 + v0 + v1 + v2 + v3 (FP32, rank order), one BF16 rounding, -0.0 -> +0.0
    BUFOFF = ((tl.load(EP) - 1) % 2).to(tl.int64) * BUFSZ      # after this call's barrier
    cb = tl.program_id(0)
    j = tl.program_id(1).to(tl.int64)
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
    s0 = tl.load(CL + base, mask=m, other=0.0)
    s1 = tl.load(CL + base + SLOT * WIDTH, mask=m, other=0.0)
    s2 = tl.load(CL + base + 2 * SLOT * WIDTH, mask=m, other=0.0)
    s3 = tl.load(CL + base + 3 * SLOT * WIDTH, mask=m, other=0.0)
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


@triton.jit
def _ag_push_kernel(S0, S1, S2, S3, C0, C1, C2, C3, ROW0, EP, BUFSZ, O1, O2, O3,
                    W0: tl.constexpr, W1: tl.constexpr, W2: tl.constexpr, W3: tl.constexpr, BLOCK: tl.constexpr):
    # This rank's rows of up to 4 tensors (W_k int32 words per row) -> region k of every rank's buffer.
    BUFOFF = (tl.load(EP) % 2).to(tl.int64) * BUFSZ
    cb = tl.program_id(0)
    j = tl.program_id(1).to(tl.int64)
    k = tl.program_id(2)
    c = cb * BLOCK + tl.arange(0, BLOCK)
    g = ROW0 + j
    if k == 0:
        m = c < W0
        v = tl.load(S0 + j * W0 + c, mask=m, other=0)
        off = BUFOFF + g * W0 + c
    elif k == 1:
        m = c < W1
        v = tl.load(S1 + j * W1 + c, mask=m, other=0)
        off = BUFOFF + O1 + g * W1 + c
    elif k == 2:
        m = c < W2
        v = tl.load(S2 + j * W2 + c, mask=m, other=0)
        off = BUFOFF + O2 + g * W2 + c
    else:
        m = c < W3
        v = tl.load(S3 + j * W3 + c, mask=m, other=0)
        off = BUFOFF + O3 + g * W3 + c
    tl.store(C0 + off, v, mask=m)
    tl.store(C1 + off, v, mask=m)
    tl.store(C2 + off, v, mask=m)
    tl.store(C3 + off, v, mask=m)


@triton.jit
def _ag_copyout_kernel(CL, OUT, EP, BUFSZ, OFF, N, BLOCK: tl.constexpr):
    # this call's gathered words (after its barrier) -> a fresh tensor (no op output aliases the symmetric buffer)
    base = ((tl.load(EP) - 1) % 2).to(tl.int64) * BUFSZ + OFF
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    tl.store(OUT + i, tl.load(CL + base + i, mask=m, other=0), mask=m)


@triton.jit
def _barrier_kernel(F0, F1, F2, F3, FL, EP, RANK: tl.constexpr, SPIN: tl.constexpr):
    # int64 epoch / flags (EP, F*, FL): an int32 epoch would wrap after 2^31 barriers (~2 weeks of serving)
    e = tl.load(EP) + 1
    tl.atomic_xchg(F0 + RANK, e, sem="release", scope="sys")
    tl.atomic_xchg(F1 + RANK, e, sem="release", scope="sys")
    tl.atomic_xchg(F2 + RANK, e, sem="release", scope="sys")
    tl.atomic_xchg(F3 + RANK, e, sem="release", scope="sys")
    offs = tl.arange(0, 4)
    f = tl.load(FL + offs, volatile=True)
    it = 0
    while (tl.min(f, axis=0) < e) & (it < SPIN):
        f = tl.load(FL + offs, volatile=True)
        it += 1
    tl.atomic_add(FL + 8, 0, sem="acquire", scope="sys")
    tl.store(EP, e)
    if it >= SPIN:
        tl.store(EP + 1, 1)


@triton.jit
def _fp8_of_bf16_kernel(X, Y, S, N, BLOCK: tl.constexpr):
    # resid_quant's fc1 fold on the bf16 read: resid_fast._fp8_static_v(bf16 -> fp32 value, static scale)
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)[None, :]
    m = i < N
    x = tl.load(X + i, mask=m, other=0.0).to(tl.float32)
    s = tl.broadcast_to(tl.load(S + 0), [1, 1])
    tl.store(Y + i, _rf._fp8_static_v(x, s), mask=m)


# ----------------------------------------------------------------------------- channel
class SpChannel:
    """Push reduce-scatter / push all-gather on torch symmetric memory (the TP group of 4)."""

    BLOCK = 1024

    def __init__(self, cpu_group, rank: int, max_tokens: int, hidden: int, latent: int, ag_bytes_per_row: int):
        import torch.distributed._symmetric_memory as symm
        dev = torch.device("cuda", torch.cuda.current_device())
        self.rank, self.dev, self.max_tokens = rank, dev, max_tokens
        b = tile_bounds(max_tokens)
        self.slot = max(b[i + 1] - b[i] for i in range(WORLD))
        self.width = hidden + latent
        self.rs_elems = WORLD * self.slot * self.width
        self.ag_words = max_tokens * ag_bytes_per_row // 4
        rs_bytes = 2 * self.rs_elems * 2
        ag_bytes = 2 * self.ag_words * 4
        total = rs_bytes + ag_bytes + 256
        buf = symm.empty(total, dtype=torch.uint8, device=dev)
        handle = symm.rendezvous(buf, cpu_group.group_name)
        peers = [handle.get_buffer(p, (total,), torch.uint8, storage_offset=0) for p in range(WORLD)]
        buf.zero_()
        self.ep = torch.zeros(8, dtype=torch.int64, device=dev)
        torch.accelerator.synchronize()
        dist.barrier(group=cpu_group)
        self.rs = [p[:rs_bytes].view(torch.bfloat16) for p in peers]
        self.ag = [p[rs_bytes:rs_bytes + ag_bytes].view(torch.int32) for p in peers]
        self.fl = [p[rs_bytes + ag_bytes:total].view(torch.int64) for p in peers]
        self._handle, self._buf, self.nbytes = handle, buf, total
        # A barrier that gives up computes on stale data, so it waits as long as an NCCL collective would (~minutes:
        # a peer that died takes the engine down first); ep[1] records a give-up.
        self.spin = (1 << 31) - 1
        self._bnd: dict[tuple, torch.Tensor] = {}

    def errors(self) -> int:
        return int(self.ep[1].item())

    def bounds_tensor(self, bounds: list[int]) -> torch.Tensor:
        key = tuple(bounds)
        t = self._bnd.get(key)
        if t is None:
            t = self._bnd[key] = torch.tensor(bounds, dtype=torch.int64, device=self.dev)
        return t

    def barrier(self) -> None:
        _barrier_kernel[(1,)](self.fl[0], self.fl[1], self.fl[2], self.fl[3], self.fl[self.rank], self.ep,
                              RANK=self.rank, SPIN=self.spin, num_warps=1)

    def reduce_scatter(self, parts: list[torch.Tensor], bounds: list[int],
                       outs: list[torch.Tensor] | None = None) -> list[torch.Tensor]:
        """1 or 2 [T, w] bf16 partials -> this rank's rows of each, reduced as FlashInfer's two-shot reduces (into
        `outs`, contiguous [rows, w] views, when given)."""
        p0 = parts[0]
        p1 = parts[1] if len(parts) > 1 else p0
        h0, h1 = p0.shape[1], (parts[1].shape[1] if len(parts) > 1 else 0)
        T = p0.shape[0]
        r0, r1 = bounds[self.rank], bounds[self.rank + 1]
        nb0, nb1 = triton.cdiv(h0, self.BLOCK), (triton.cdiv(h1, self.BLOCK) if h1 else 0)
        nmax = max(bounds[i + 1] - bounds[i] for i in range(WORLD))
        _rs_scatter_kernel[(nb0 + nb1, WORLD * nmax)](p0, p1, self.rs[0], self.rs[1], self.rs[2], self.rs[3],
                                           self.bounds_tensor(bounds), self.ep, self.rs_elems, H0=h0, H1=h1,
                                           NB0=nb0, SLOT=self.slot, WIDTH=self.width, RANK=self.rank,
                                           BLOCK=self.BLOCK, num_warps=4)
        self.barrier()
        o0 = outs[0] if outs else p0.new_empty((r1 - r0, h0))
        o1 = (outs[1] if outs and len(outs) > 1 else p0.new_empty((r1 - r0, h1))) if h1 else o0
        if r1 > r0:
            _rs_reduce_kernel[(nb0 + nb1, r1 - r0)](self.rs[self.rank], o0, o1, self.ep, self.rs_elems, H0=h0,
                                                    H1=h1, NB0=nb0, SLOT=self.slot, WIDTH=self.width,
                                                    BLOCK=self.BLOCK, num_warps=4)
        return [o0, o1] if h1 else [o0]

    def all_gather(self, rows: list[torch.Tensor], bounds: list[int]) -> list[torch.Tensor]:
        """Up to 4 tensors of this rank's rows (bytes per row a multiple of 4) -> fresh [T, bytes] uint8 tensors."""
        T, r0 = bounds[-1], bounds[self.rank]
        n = rows[0].shape[0]
        words = [(t.numel() * t.element_size()) // max(1, t.shape[0]) // 4 for t in rows]
        offs, o = [], 0
        for w in words:
            offs.append(o)
            o += T * w
        assert o <= self.ag_words, (o, self.ag_words)
        k = len(rows)
        srcs = [t.contiguous().view(-1).view(torch.int32) for t in rows]
        while len(srcs) < 4:
            srcs.append(srcs[0])
            words.append(0)
            offs.append(0)
        if n > 0:
            _ag_push_kernel[(triton.cdiv(max(words), self.BLOCK), n, k)](
                srcs[0], srcs[1], srcs[2], srcs[3], self.ag[0], self.ag[1], self.ag[2], self.ag[3], r0, self.ep,
                self.ag_words, offs[1], offs[2], offs[3], W0=words[0], W1=words[1], W2=words[2], W3=words[3],
                BLOCK=self.BLOCK, num_warps=4)
        self.barrier()
        out = []
        for i in range(k):
            t = torch.empty((T, 4 * words[i]), dtype=torch.uint8, device=self.dev)
            nw = T * words[i]
            if nw:
                _ag_copyout_kernel[(triton.cdiv(nw, 4096),)](self.ag[self.rank], t.view(torch.int32), self.ep,
                                                              self.ag_words, offs[i], nw, BLOCK=4096, num_warps=8)
            out.append(t)
        return out


def sp_rows(T: int) -> tuple[int, int] | None:
    """This rank's rows if a forward of T rows runs sequence-parallel, else None."""
    ch = _CH
    if ch is None or T < SP_MIN or T % 128 or T > ch.max_tokens:
        return None
    b = tile_bounds(T)
    return b[ch.rank], b[ch.rank + 1]


# ----------------------------------------------------------------------------- helpers
def resid_into(x, out, u1, ret1, gain1, u2, u2b, ret2, gain2, la, na, lb, nb, sb0, sb1, sb2, qa_scale, qb_scale,
               store, nread, a_mode, b_mode, eps_a, eps_b, forget, r0_block, b_pat) -> list[torch.Tensor]:
    """resid_quant.resid_fused_q on the rows `x`, storing the streams into `out` (rows of a [T, 3H] tensor) instead
    of a fresh tensor; the same kernel, launch and arguments otherwise."""
    T, S = x.shape
    H = S // 3
    x = _rf._aligned(x)
    outs = list(_rq._q_outputs(x, T, H, False, nread, a_mode, b_mode))
    if store:
        assert out is not None and out.is_contiguous() and out.shape == x.shape and out.data_ptr() % 16 == 0
        outs[0] = out
    if T == 0:
        return outs
    so, out_a, out_a8, qa, sfa, out_b, out_b1, out_b2, qb, sfb = outs
    assert T <= _rf.SMALLT_MAX, T
    nvfp4 = a_mode == _rq.A_NVFP4 or (nread >= 2 and b_mode == _rq.B_NVFP4)
    pdl = _rf.SMALLT_PDL and T <= _rf.SMALLT_PDL_MAX
    extra = {"launch_pdl": True} if pdl else {}

    def p(t):
        return _rf._aligned(t) if t is not None and t.numel() > 0 else x

    def o(t):
        return t if t.numel() > 0 else x

    grid = _rq._round128(T) if nvfp4 else T
    kt = (H + 63) // 64
    _rq._nm4_resid_q_kernel[(grid,)](
        x, p(u1), p(u2), p(u2b), so if store else x,
        p(ret1), p(gain1), p(ret2), p(gain2),
        p(la), p(na), o(out_a), o(out_a8), o(qa), o(sfa), p(qa_scale),
        p(lb), p(nb), o(out_b), o(out_b1), o(out_b2), p(sb0), p(sb1), p(sb2),
        o(qb), o(sfb), p(qb_scale),
        T,
        H=H, HF=float(H), EPS_A=float(eps_a), EPS_B=float(eps_b), FORGET=float(forget),
        HAS_U1=u1 is not None, HAS_U2=u2 is not None, U2_SPLIT=u2b is not None,
        STORE=bool(store), NREAD=int(nread), A_MODE=int(a_mode), B_MODE=int(b_mode),
        B_PAT=int(b_pat), XBLOCK=1, R0_BLOCK=int(r0_block), USE_PDL=pdl,
        KT=kt, NKP2=triton.next_power_of_2(kt * 4), PF_MODE=0,
        num_warps=8, num_stages=1, **extra,
    )  # fmt: skip
    return outs


def fp8_of_bf16(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    y = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    n = x.numel()
    if n:
        _fp8_of_bf16_kernel[(triton.cdiv(n, 4096),)](x, y, scale, n, BLOCK=4096, num_warps=8)
    return y


def _gate_like_compiled(gate, x: torch.Tensor) -> torch.Tensor:
    """GateLinear's forward as the compiled backbone runs it: torch.compile traces it once at a large token count,
    so the small-M tiers (ll_bf16 <= 16 rows, ll_fp32w <= 32 rows) never run there; eager calls must skip them too."""
    saved = (getattr(gate, "allow_ll_bf16_gemm", False), getattr(gate, "allow_ll_fp32w_gemm", False))
    gate.allow_ll_bf16_gemm = False
    gate.allow_ll_fp32w_gemm = False
    try:
        out = gate(x)
    finally:
        gate.allow_ll_bf16_gemm, gate.allow_ll_fp32w_gemm = saved
    return out[0] if isinstance(out, tuple) else out


def _route_rows(layer, routed: torch.Tensor, routed8: torch.Tensor | None):
    """The next shortcut block's begin_staged on these rows: router logits, latent fc1, routing (perf-mode simulation
    or the logit-space chain, whichever the runner serves). Returns (latent, topk_weights, topk_ids)."""
    runner = layer.moe.experts
    logits = _gate_like_compiled(layer.moe.gate, routed)
    r = runner._route(routed, logits, dispatch=False, fc1_input_fp8=routed8)
    runner._sp_trunc = (r.pre_transform_trunc_size, r.post_transform_trunc_size)
    return r.hidden_states, r.topk_weights, r.topk_ids


def _indexer_rows(layer, b1: torch.Tensor, b2: torch.Tensor, full_m: tuple[int, int, int] | None = None):
    """The next SDSA block's indexer q / k projections on these rows (pre-quantized static-FP8 inputs).

    With ``full_m = (T, r0, r1)`` (sequence-parallel rows [r0, r1) of a T-row step) each GEMM runs at today's M = T
    with the rows at their own offsets of a [T, H] input, and returns rows [r0, r1). FlashInfer's FP8 GEMM picks its
    tactic by M, so a GEMM at M = r1 - r0 may sum in another order than today's. A GEMM's row depends only on
    its own input row and the tactic, so these rows equal today's bitwise; the other input rows are never read back."""
    from .resid_fast import _QuantizedActivation, _kFp8StaticTensorSym
    attn = layer.self_attn
    outs = []
    for lin, data in ((attn.indexer["q_proj"], b1), (attn.indexer["k_proj"], b2)):
        if full_m is not None:
            T, r0, r1 = full_m
            full = data.new_empty((T, data.shape[1]))
            full[r0:r1].copy_(data)
            data = full
        qa = _QuantizedActivation(data=data, scale=lin.input_scale, orig_dtype=torch.bfloat16,
                                  orig_shape=data.shape, quant_key=_kFp8StaticTensorSym)
        y = lin(qa)[0]
        outs.append(y[full_m[1]:full_m[2]] if full_m is not None else y)
    return outs[0], outs[1]


def _moe_tail(layer, shared_p, latent_p, reduce, rows=None):
    """Today's finish after the experts (reduce latent, reduce shared, routed scale, fc2 transform) with `reduce` =
    all-reduce or the rows' reduction; returns (shared, routed) as finish_staged_split does. `rows`: the reduction
    gave all rows of the latent, so fc2 runs at today's M (bit-identical: its FP8 GEMM tactic depends on M) and the
    routed output's rows are taken after the transform (the shared output comes back from `reduce` as rows)."""
    runner = layer.moe.experts
    assert not runner._fused_output_is_reduced, "nm4_sp_boundary expects an unreduced routed output"
    lat, sh = reduce(latent_p, shared_p)
    sh, lat = runner._maybe_apply_routed_scale_to_output(sh, lat)
    routed = runner.apply_routed_output_transform(lat)
    t = shared_p.shape[-1]
    if routed.shape[-1] != t:
        routed = routed[..., :t]
    if rows is not None:
        routed = routed[rows[0]:rows[1]]
    return sh, routed.contiguous()


# ----------------------------------------------------------------------------- the boundary op
NO_CONS, CONS_SHORTCUT, CONS_SHORTCUT_SDSA = 0, 1, 2


def _ids_dtype(runner) -> torch.dtype:
    return runner._quant_method.topk_indices_dtype or torch.int64


def _boundary_impl(
    streams: torch.Tensor, u1: torch.Tensor, u1_partial: bool,
    shared_p: torch.Tensor | None, latent_p: torch.Tensor | None, this_idx: int, next_idx: int, cons: int,
    ret1: torch.Tensor | None, gain1: torch.Tensor | None, ret2: torch.Tensor | None, gain2: torch.Tensor | None,
    la: torch.Tensor | None, na: torch.Tensor | None, lb: torch.Tensor | None, nb: torch.Tensor | None,
    sb0: torch.Tensor | None, sb1: torch.Tensor | None, sb2: torch.Tensor | None,
    qa_scale: torch.Tensor | None, qb_scale: torch.Tensor | None,
    store: bool, nread: int, a_mode: int, b_mode: int, eps_a: float, eps_b: float, forget: float, r0_block: int,
    b_pat: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """One block boundary: reduction + r3's boundary kernel + the next block's replicated consumers (+ gather).

    Returns resid_fused_q's 10 outputs (the reads a consumer takes inside the op come back empty), the reduced u1
    (the mixer output a MoE end needs), latent, topk weights, topk ids, indexer q, indexer k. In a sequence-parallel
    forward the streams and the reduced u1 are valid on this rank's rows [r0, r1) only; every other output is full."""
    from vllm.distributed import tensor_model_parallel_all_reduce as ar
    T = streams.shape[0]
    H = streams.shape[1] // 3
    rows = sp_rows(T)
    layers = _MODEL.layers
    nxt = layers[next_idx] if next_idx >= 0 else None
    r0, r1 = rows if rows is not None else (0, T)
    n = r1 - r0
    rs_ok = rows is not None and SP_RS and T * H * 2 <= _RS_MAX_BYTES
    bounds = tile_bounds(T) if rows is not None else None
    # 1. the reduction (full layout: rows [r0, r1) of [T, w] tensors)
    if u1_partial:
        if rs_ok:
            uo = u1.new_empty((T, H))
            _CH.reduce_scatter([u1], bounds, [uo[r0:r1]])
        else:
            uo = ar(u1)
    else:
        uo = u1
    u = uo[r0:r1]
    u2 = u2b = None
    if shared_p is not None:
        tail_rows = None
        if rows is None:
            def red(lat, sh):
                return ar(lat), ar(sh)
        elif SP_FC2_ROWS:   # accumulation reorder: fc2 on this rank's rows of the latent
            if rs_ok:
                def red(lat, sh):
                    s_r, l_r = _CH.reduce_scatter([sh, lat], bounds)
                    return l_r, s_r
            else:
                def red(lat, sh):
                    return ar(lat)[r0:r1], ar(sh)[r0:r1]
        else:               # exact: the latent all-reduced as today (fc2 at today's M), the shared output's rows
            tail_rows = (r0, r1)
            if rs_ok:
                def red(lat, sh):
                    return ar(lat), _CH.reduce_scatter([sh], bounds)[0]
            else:
                def red(lat, sh):
                    return ar(lat), ar(sh)[r0:r1]
        u2, u2b = _moe_tail(layers[this_idx], shared_p, latent_p, red, rows=tail_rows)
    # 2. r3's boundary kernel on the rows
    if rows is None and u2b is None and a_mode == _rq.A_BF16 and b_mode != _rq.B_NVFP4:
        # nothing folded at this boundary: r3 runs r2's op here (resid_quant._fused_q), and so does this path
        out, a_, b_, b1_, b2_ = _rf.resid_fused(
            streams, u, ret1, gain1, u2, ret2, gain2, store=store, la=la, na=na, eps_a=eps_a, lb=lb, nb=nb,
            eps_b=eps_b, sb0=sb0, sb1=sb1, sb2=sb2, nread=nread, b_mode=b_mode, r0_block=r0_block, forget=forget,
            b_pat=b_pat)
        u8 = torch.uint8
        o = [out, a_, a_.new_empty(0, dtype=torch.float8_e4m3fn), a_.new_empty(0, dtype=u8),
             a_.new_empty(0, dtype=u8), b_, b1_, b2_, a_.new_empty(0, dtype=u8), a_.new_empty(0, dtype=u8)]
    elif rows is None:
        o = list(_rq.resid_fused_q(streams, u, ret1, gain1, u2, u2b, ret2, gain2, la, na, lb, nb, sb0, sb1, sb2,
                                   qa_scale, qb_scale, store, nread, a_mode, b_mode, eps_a, eps_b, forget, r0_block,
                                   b_pat))
    else:
        full = streams.new_empty((T, 3 * H)) if store else None
        o = resid_into(streams[r0:r1], full[r0:r1] if store else None, u, ret1, gain1, u2, u2b, ret2, gain2, la,
                       na, lb, nb, sb0, sb1, sb2, qa_scale, qb_scale, store, nread, a_mode, b_mode, eps_a, eps_b,
                       forget, r0_block, b_pat)
        if store:
            o[0] = full
    # 3. the next block's replicated consumers on the rows
    bf16, fp8 = torch.bfloat16, torch.float8_e4m3fn
    lat, tw, tid, iq, ik = (streams.new_empty(0, dtype=bf16) for _ in range(5))
    if cons != NO_CONS:
        runner = nxt.moe.experts
        lat, tw, tid = _route_rows(nxt, o[1], o[2] if a_mode == _rq.A_BF16_FP8 else None)
        tw, tid = tw.to(torch.float32), tid.to(_ids_dtype(runner))
        if cons == CONS_SHORTCUT_SDSA:
            full_m = (T, r0, r1) if rows is not None and not SP_IDX_ROWS else None
            iq, ik = _indexer_rows(nxt, o[6], o[7], full_m)
            o[6], o[7] = streams.new_empty(0, dtype=fp8), streams.new_empty(0, dtype=fp8)
        o[1] = streams.new_empty(0, dtype=bf16)
        o[2] = streams.new_empty(0, dtype=fp8)
    if rows is None:
        return tuple(o) + (uo if u1_partial else u1.new_empty(0), lat, tw, tid, iq, ik)
    # 4. sequence-parallel: gather what the next ops read
    if SP_FLAGS:
        return _gather_flags(o, n, T, H, nread, a_mode, b_mode, cons, bounds, lat, tw, tid, iq, ik, qa_scale,
                             uo if u1_partial else u1.new_empty(0))
    if SP_FOLD:
        return _gather_fold(o, n, T, H, nread, a_mode, b_mode, cons, bounds, lat, tw, tid, iq, ik, qa_scale,
                            uo if u1_partial else u1.new_empty(0))
    # (packed, <= 4 tensors per call)
    send, slots = [], []
    if nread >= 1 and cons == NO_CONS:
        if a_mode == _rq.A_NVFP4:
            send += [o[3], o[4][:n]]
            slots += [(3, (T, H // 2), torch.uint8), (4, (T, H // 16), torch.uint8)]
        else:
            send += [o[1]]
            slots += [(1, (T, H), o[1].dtype)]
    if nread >= 2:
        if b_mode == _rq.B_NVFP4:
            send += [o[8], o[9][:n]]
            slots += [(8, (T, H // 2), torch.uint8), (9, (T, H // 16), torch.uint8)]
        else:
            send += [o[5]]
            slots += [(5, (T, H), o[5].dtype)]
    if cons != NO_CONS:
        send += [lat]
        slots += [("lat", (T, lat.shape[1]), lat.dtype)]
        if cons == CONS_SHORTCUT_SDSA:
            send += [torch.cat([iq, ik], dim=1)]
            slots += [("idx", (T, iq.shape[1] + ik.shape[1]), iq.dtype)]
        send += [torch.cat([tid.to(torch.int32), tw.view(torch.int32)], dim=1)]
        slots += [("rte", (T, 2 * tw.shape[1]), torch.int32)]
    got = []
    for i in range(0, len(send), 4):
        got += _CH.all_gather(send[i:i + 4], bounds)
    for (slot, shape, dt), g in zip(slots, got):
        v = g.view(dt).view(shape)
        if slot == "lat":
            lat = v
        elif slot == "idx":
            h = shape[1] // 2
            iq, ik = v[:, :h].contiguous(), v[:, h:].contiguous()
        elif slot == "rte":
            k = shape[1] // 2
            tid = v[:, :k].to(tid.dtype).contiguous()
            tw = v[:, k:].contiguous().view(torch.float32)
        else:
            o[slot] = v
    if nread >= 1 and cons == NO_CONS and a_mode == _rq.A_BF16_FP8:
        o[2] = fp8_of_bf16(o[1], qa_scale)
    return tuple(o) + (uo if u1_partial else u1.new_empty(0), lat, tw, tid, iq, ik)


def _gather_flags(o, n, T, H, nread, a_mode, b_mode, cons, bounds, lat, tw, tid, iq, ik, qa_scale, u_ret):
    """Step 4 on SpFlagChannel.gather: the same tensors as the packed path above, each gathered in its own launch slot
    with the output (shape, dtype) the packed path produces (no torch.cat before, no slicing copies after)."""
    items = []      # (slot, rows tensor, (output shape, output dtype))
    if nread >= 1 and cons == NO_CONS:
        if a_mode == _rq.A_NVFP4:
            items += [(3, o[3], ((T, H // 2), torch.uint8)), (4, o[4][:n], ((T, H // 16), torch.uint8))]
        else:
            items += [(1, o[1], ((T, H), o[1].dtype))]
    if nread >= 2:
        if b_mode == _rq.B_NVFP4:
            items += [(8, o[8], ((T, H // 2), torch.uint8)), (9, o[9][:n], ((T, H // 16), torch.uint8))]
        else:
            items += [(5, o[5], ((T, H), o[5].dtype))]
    if cons != NO_CONS:
        items += [("lat", lat, ((T, lat.shape[1]), lat.dtype))]
        if cons == CONS_SHORTCUT_SDSA:
            items += [("iq", iq, ((T, iq.shape[1]), iq.dtype)), ("ik", ik, ((T, ik.shape[1]), ik.dtype))]
        items += [("tid", tid, ((T, tid.shape[1]), tid.dtype)), ("tw", tw, ((T, tw.shape[1]), torch.float32))]
    got = []
    for i in range(0, len(items), 8):
        part = items[i:i + 8]
        got += _CH.gather([t.contiguous() for _, t, _ in part], bounds, [sp for _, _, sp in part])
    for (slot, _, _), g in zip(items, got):
        if slot == "lat":
            lat = g
        elif slot == "iq":
            iq = g
        elif slot == "ik":
            ik = g
        elif slot == "tid":
            tid = g
        elif slot == "tw":
            tw = g
        else:
            o[slot] = g
    if nread >= 1 and cons == NO_CONS and a_mode == _rq.A_BF16_FP8:
        o[2] = fp8_of_bf16(o[1], qa_scale)
    return tuple(o) + (u_ret, lat, tw, tid, iq, ik)


def _gather_fold(o, n, T, H, nread, a_mode, b_mode, cons, bounds, lat, tw, tid, iq, ik, qa_scale, u_ret):
    """Step 4 on SpFoldChannel.gather: the tensors of the packed path above, in one call, each with the output (shape,
    dtype) the packed path produces (no torch.cat before; no slicing / dtype copies after: the routing ids travel in
    their own dtype, whose values the packed path's int32 round trip keeps)."""
    items = []      # (slot, rows tensor, (output shape, output dtype))
    if nread >= 1 and cons == NO_CONS:
        if a_mode == _rq.A_NVFP4:
            items += [(3, o[3], ((T, H // 2), torch.uint8)), (4, o[4][:n], ((T, H // 16), torch.uint8))]
        else:
            items += [(1, o[1], ((T, H), o[1].dtype))]
    if nread >= 2:
        if b_mode == _rq.B_NVFP4:
            items += [(8, o[8], ((T, H // 2), torch.uint8)), (9, o[9][:n], ((T, H // 16), torch.uint8))]
        else:
            items += [(5, o[5], ((T, H), o[5].dtype))]
    if cons != NO_CONS:
        items += [("lat", lat, ((T, lat.shape[1]), lat.dtype))]
        if cons == CONS_SHORTCUT_SDSA:
            items += [("iq", iq, ((T, iq.shape[1]), iq.dtype)), ("ik", ik, ((T, ik.shape[1]), ik.dtype))]
        items += [("tid", tid, ((T, tid.shape[1]), tid.dtype)), ("tw", tw, ((T, tw.shape[1]), torch.float32))]
    got = _CH.gather([t.contiguous() for _, t, _ in items], bounds, [sp for _, _, sp in items])
    for (slot, _, _), g in zip(items, got):
        if slot == "lat":
            lat = g
        elif slot == "iq":
            iq = g
        elif slot == "ik":
            ik = g
        elif slot == "tid":
            tid = g
        elif slot == "tw":
            tw = g
        else:
            o[slot] = g
    if nread >= 1 and cons == NO_CONS and a_mode == _rq.A_BF16_FP8:
        o[2] = fp8_of_bf16(o[1], qa_scale)
    return tuple(o) + (u_ret, lat, tw, tid, iq, ik)


def _boundary_fake(streams, u1, u1_partial, shared_p, latent_p, this_idx, next_idx, cons, ret1, gain1, ret2, gain2,
                   la, na, lb, nb, sb0, sb1, sb2, qa_scale, qb_scale, store, nread, a_mode, b_mode, eps_a, eps_b,
                   forget, r0_block, b_pat):
    T, S = streams.shape
    H = S // 3
    o = list(_rq._q_outputs(streams, T, H, store, nread, a_mode, b_mode))
    bf16, fp8 = torch.bfloat16, torch.float8_e4m3fn
    lat, tw, tid, iq, ik = (streams.new_empty(0, dtype=bf16) for _ in range(5))
    if cons != NO_CONS:
        nxt = _MODEL.layers[next_idx]
        runner = nxt.moe.experts
        lat = streams.new_empty((T, runner.moe_config.hidden_dim), dtype=bf16)
        tw = streams.new_empty((T, nxt.moe.top_k), dtype=torch.float32)
        tid = streams.new_empty((T, nxt.moe.top_k), dtype=_ids_dtype(runner))
        o[1] = streams.new_empty(0, dtype=bf16)
        o[2] = streams.new_empty(0, dtype=fp8)
        if cons == CONS_SHORTCUT_SDSA:
            hq = nxt.self_attn.indexer["q_proj"].output_size
            iq = streams.new_empty((T, hq), dtype=bf16)
            ik = streams.new_empty((T, hq), dtype=bf16)
            o[6], o[7] = streams.new_empty(0, dtype=fp8), streams.new_empty(0, dtype=fp8)
    uo = u1.new_empty((T, H)) if u1_partial else u1.new_empty(0)
    return tuple(o) + (uo, lat, tw, tid, iq, ik)


_OPS_REGISTERED = False


def register_ops() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    from vllm.utils.torch_utils import direct_register_custom_op
    direct_register_custom_op(op_name="nm4_sp_boundary", op_func=_boundary_impl, mutates_args=[],
                              fake_impl=_boundary_fake)
    _OPS_REGISTERED = True


if SP_MIN > 0:
    register_ops()


# ----------------------------------------------------------------------------- model glue
def prepare(model, vllm_config) -> bool:
    """Model init (outside tracing): checks, the symmetric channel, and the boundary reductions handed to the op
    (reduce_results=False on the row-parallel outputs it reduces; below the threshold it all-reduces them itself)."""
    global _MODEL, _CH, _RS_MAX_BYTES
    if not enabled():
        return False
    pc = vllm_config.parallel_config
    why = None
    if pc.tensor_parallel_size != WORLD or pc.pipeline_parallel_size != 1 or pc.data_parallel_size != 1:
        why = "needs TP 4, PP 1, DP 1"
    elif not getattr(model, "resid_quant", False):
        why = "needs VLLM_NM4_RQ's backbone (resid_q / fc1_q8 / moe_add)"
    elif _rf._is_shortcut(model.layers[0]):
        why = "the first block must not be a shortcut block (its reads come from the streams)"
    else:
        for layer in model.layers:
            if not _rf._is_shortcut(layer):
                continue
            if getattr(layer, "self_attn", None) is not None and not getattr(layer, "_snv_resid_fp8_prequant",
                                                                               False):
                why = "an SDSA shortcut block without the FP8 prequant read"
            elif getattr(layer, "mixer", None) is not None and not getattr(layer, "_rq_in_nvfp4", False):
                why = "a GDP shortcut block without the NVFP4 mixer read (VLLM_NM4_RQ resid_q)"
            if why:
                break
    ch = None
    if why is None:
        from vllm.distributed import get_tp_group
        tp = get_tp_group()
        cfg = model.config
        try:
            # widest gather per row: the final BF16 read (2H bytes); a shortcut-SDSA consumer set is ~9.3 KB
            cls = SpChannel
            if SP_FLAGS:
                from .sp_flagch import SpFlagChannel as cls
            elif SP_FOLD:
                from .sp_fold import SpFoldChannel as cls
            ch = cls(tp.cpu_group, tp.rank_in_group, vllm_config.scheduler_config.max_num_batched_tokens,
                     cfg.hidden_size, cfg.moe_latent_size, ag_bytes_per_row=cfg.hidden_size * 2 + 8192)
        except Exception as e:  # noqa: BLE001
            why = f"channel: {e!r}"[:300]
        flag = torch.tensor([0 if why else 1], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=tp.cpu_group)
        if int(flag.item()) == 0:
            why = why or "channel failed on another rank"
        else:
            fi = getattr(getattr(tp, "device_communicator", None), "fi_ar_comm", None)
            if fi is not None and not fi.disabled:
                _RS_MAX_BYTES = int(fi.max_workspace_size)
    if why is not None:
        logger.warning("VLLM_NM4_SP ignored: %s", why)
        return False
    _MODEL, _CH = model, ch
    for layer in model.layers:
        if _rf._is_shortcut(layer):
            mixer = getattr(layer, "mixer", None)
            proj = mixer.out_proj if mixer is not None else layer.self_attn.o_proj
            proj.reduce_results = False
        elif hasattr(layer, "mixer"):
            layer.mixer.out_proj.reduce_results = False
        elif hasattr(layer, "mlp"):
            layer.mlp.down_proj.reduce_results = False
        else:
            layer.self_attn.o_proj.reduce_results = False
    logger.info("NM4 sequence-parallel boundaries: T >= %d rows, %s, symmetric channel %.0f MB per GPU%s", SP_MIN,
                (f"exact reduce-scatter up to {_RS_MAX_BYTES >> 20} MB partials" if SP_RS and _RS_MAX_BYTES
                 else "today's all-reduce kept"), ch.nbytes / 2**20,
                " (per-chunk flags, VLLM_NM4_SP_FLAGS)" if SP_FLAGS else
                " (barriers folded into the receivers, VLLM_NM4_SP_FOLD)" if SP_FOLD else "")
    return True


def _call(streams, u1, u1_partial, shared_p, latent_p, this_idx, next_idx, cons, conn1, conn2, store, spec):
    sc = spec.scales
    return torch.ops.vllm.nm4_sp_boundary(
        streams, u1, u1_partial, shared_p, latent_p, this_idx, next_idx, cons,
        conn1.retention_logit, conn1.write_logit,
        conn2.retention_logit if conn2 is not None else None, conn2.write_logit if conn2 is not None else None,
        spec.la, spec.na, spec.lb, spec.nb, sc[0], sc[1], sc[2], spec.a_q, spec.b_q,
        store, spec.nread, spec.a_mode, spec.b_mode, float(spec.eps_a), float(spec.eps_b),
        float(conn1.retention_max_forget), int(spec.r0), _rf.default_bpat(spec.nread, spec.b_mode))


def _cons_mode(nxt) -> int:
    if nxt is None or not _rf._is_shortcut(nxt):
        return NO_CONS
    return CONS_SHORTCUT_SDSA if getattr(nxt, "_snv_resid_fp8_prequant", False) else CONS_SHORTCUT


def _pre_from(spec, o, cons):
    if cons == NO_CONS:
        return _rq._pre_from_q(spec, o)
    routed = ("routed", o[11], o[12], o[13])
    if cons == CONS_SHORTCUT_SDSA:
        return (routed, ("sdsa", o[5], o[14], o[15]))
    return (routed, _rq.quantized(o[8], o[9]))


def _layer(i, layer, streams, pre, spec, nxt, store):
    cons = _cons_mode(nxt)
    nidx = i + 1 if nxt is not None else -1
    if _rf._is_shortcut(layer):
        (_, lat, tw, tid), mixer_in = pre
        dispatch = layer.moe.begin_staged_routed(lat, tw, tid)
        if isinstance(mixer_in, tuple) and len(mixer_in) == 4 and mixer_in[0] == "sdsa":
            from .resid_fast import _kFp8StaticTensorSym, _QuantizedActivation
            _, qkv8, iq, ik = mixer_in
            qkv_proj = layer.self_attn.qkv_proj
            qa = _QuantizedActivation(data=qkv8, scale=qkv_proj.input_scale, orig_dtype=torch.bfloat16,
                                      orig_shape=qkv8.shape, quant_key=_kFp8StaticTensorSym)
            projections = (qkv_proj(qa)[0], iq, ik)
        else:
            projections = layer.mixer_projections(mixer_in)
        dispatch = layer.moe.receive_staged(dispatch, projections)
        mixer_partial = layer.mix(*projections)
        mconn, econn = layer.mixer_residual_connection, layer.moe_residual_connection
        pre_moe = layer.pre_moe_layernorm
        shared_q = layer._rq_shared_nvfp4
        moe_spec = _rq._SpecQ("simple", 1, econn.read_logit, pre_moe.weight, pre_moe.variance_epsilon,
                              a_mode=_rq.A_NVFP4 if shared_q else _rq.A_BF16,
                              a_q=layer.moe.shared_experts.up_proj.input_global_scale_inv if shared_q else None)
        o = _call(streams, mixer_partial, True, None, None, i, -1, NO_CONS, mconn, None, False, moe_spec)
        shared_in = _rq._read_a(moe_spec, o)
        combine = layer.moe.run_staged_experts(dispatch, o[0])
        shared_p, latent_p = layer.moe.finish_staged_partials(combine, shared_in, lat)
        o = _call(streams, o[10], False, shared_p, latent_p, i, nidx, cons, mconn, econn, store, spec)
    else:
        x = pre[0]
        if x is None:   # the first block reads the full streams (the embedding is all-reduced as today)
            x = layer.residual_connection.read(streams, layer.input_layernorm)
        if hasattr(layer, "mixer"):
            u = layer.mixer(x)
        elif hasattr(layer, "mlp"):
            u = layer.mlp(x)
        else:
            u = layer.self_attn(x)
        o = _call(streams, u, True, None, None, i, nidx, cons, layer.residual_connection, None, store, spec)
    return o[0], _pre_from(spec, o, cons)


def forward_backbone(model, streams: torch.Tensor) -> torch.Tensor:
    """resid_quant.forward_backbone with every block boundary in nm4_sp_boundary."""
    layers = list(model.layers)
    pre = _rf._orig_pre(layers[0], streams)
    for i, layer in enumerate(layers):
        nxt = layers[i + 1] if i + 1 < len(layers) else None
        spec = _rq._next_spec_q(model, nxt)
        streams, pre = _layer(i, layer, streams, pre, spec, nxt, store=nxt is not None)
    return pre[0]
