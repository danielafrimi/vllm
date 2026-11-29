# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP4 prefill gathers over symmetric memory (``VLLM_NM4_DCP_AG``, off by default).

Every DCP mixed step gathers each prefill request's context into TP's paging:
``dcp.gather_prefill_pages`` packs this rank's cache pages (index_select),
all-gathers them with NCCL and interleaves them into the workspace (indexer and
core K/V pages, once per SDSA layer); ``prefill.py`` then exchanges the prefill
selections (unions, valid counts, mask rows) with an in-place NCCL gatherv. The
NCCL ring moves the core pages at about half the NVLink rate and the indexer
pages at a fifth of it.

``VLLM_NM4_DCP_AG=<MB>`` (0 / unset: off) gives this process one channel of torch
symmetric memory with two halves of <MB> each:

* pages: one kernel reads this rank's cache pages (the pack) and stores each
  page into slot ``rank * M + j`` of every rank's half (the all-gather, NVLink
  stores), a flag barrier, then a twin of ``_dcp_interleave_kernel`` reads the
  local half into the same workspace view. Same bytes in the same places.
* ``VLLM_NM4_DCP_AGV=1`` (needs the channel): the selections' rows. Each rank
  stores its block of rows into every rank's half at the block's offset, a
  barrier, then each rank copies the other ranks' blocks into its own rows:
  the rows ``mixed_fast.inplace_gatherv`` leaves.

The half a call uses is chosen on the device from the barrier epoch (one
barrier per call, the same count on every rank), so CUDA-graph replays of any
call sequence stay consistent; each rank consumes a half before it reaches its
next barrier, and a peer writes that half again only after passing that barrier.
Path choices depend only on shapes, strides and sizes, which are the same on
every rank. Anything this cannot serve (flag off, no channel, world size other
than 4, a call larger than a half, odd strides) keeps today's NCCL path.

Numerics: copies only (exact).
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

WORLD = 4
HALF_MB = int(os.environ.get("VLLM_NM4_DCP_AG", "0") or 0)
PAGES = HALF_MB > 0
ROWS = PAGES and os.environ.get("VLLM_NM4_DCP_AGV", "0") == "1"
# counters (tests and logs): calls served, calls left to NCCL
STATS = {"pages": 0, "pages_nccl": 0, "rows": 0, "rows_nccl": 0}
_STATE: dict[str, Any] = {"ch": None, "failed": False, "why": set()}


# ----------------------------------------------------------------------------- kernels
@triton.jit
def _dcp_ag_push_kernel(
    pages,
    pack,
    D0,
    D1,
    D2,
    D3,
    EP,
    row_words,
    num_local,
    half_words,
    RANK: tl.constexpr,
    PAGE_WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Chunk c of this rank's packed local page j (cache page pack[j]) -> slot
    # RANK * num_local + j of every rank's current half.
    j = tl.program_id(0)
    c = tl.program_id(1)
    row = tl.load(pack + j).to(tl.int64)
    w = c * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(pages + row * row_words + w)
    half = (tl.load(EP) % 2) * half_words
    dst = half + (RANK * num_local + j).to(tl.int64) * PAGE_WORDS + w
    tl.store(D0 + dst, v)
    tl.store(D1 + dst, v)
    tl.store(D2 + dst, v)
    tl.store(D3 + dst, v)


@triton.jit
def _dcp_ag_barrier_kernel(F0, F1, F2, F3, FL, EP, RANK: tl.constexpr, SPIN: tl.constexpr):
    # sp_resid's barrier: int64 epoch / flags; flag RANK of every rank's flag
    # row := this barrier's epoch (release), then wait for all four (acquire).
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
def _dcp_ag_interleave_kernel(
    L32,
    L8,
    EP,
    half_words,
    out,
    out_bytes,
    sources,
    num_local,
    PAGE_WORDS: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    W: tl.constexpr,
    A_WORD: tl.constexpr,
    A_WORDS: tl.constexpr,
    B_WORD: tl.constexpr,
    B_WORDS: tl.constexpr,
    C_WORD: tl.constexpr,
    C_WORDS: tl.constexpr,
    D_WORD: tl.constexpr,
    D_WORDS: tl.constexpr,
    S_BYTE: tl.constexpr,
    S_BYTES: tl.constexpr,
    SWIZZLE: tl.constexpr,
):
    """dcp._dcp_interleave_kernel over the received pages [W, M, page] in the
    half the last barrier closed (the local rank's symmetric buffer)."""
    base = ((tl.load(EP) - 1) % 2) * half_words
    received = L32 + base
    received_bytes = L8 + 4 * base
    g = tl.program_id(0).to(tl.int64)
    code = tl.load(sources + g)
    local = (code // W).to(tl.int64)
    quarter = code % W
    token = tl.arange(0, PAGE_TOKENS)
    slot = quarter * (PAGE_TOKENS // W) + token // W
    source = (token % W).to(tl.int64) * num_local + local
    src = received + source[:, None] * PAGE_WORDS
    dst = out + g * PAGE_WORDS
    if A_WORDS > 0:
        w = tl.arange(0, A_WORDS)[None, :]
        x = tl.load(src + A_WORD + slot[:, None] * A_WORDS + w)
        tl.store(dst + A_WORD + token[:, None] * A_WORDS + w, x)
    if B_WORDS > 0:
        w = tl.arange(0, B_WORDS)[None, :]
        x = tl.load(src + B_WORD + slot[:, None] * B_WORDS + w)
        tl.store(dst + B_WORD + token[:, None] * B_WORDS + w, x)
    if C_WORDS > 0:
        w = tl.arange(0, C_WORDS)[None, :]
        x = tl.load(src + C_WORD + slot[:, None] * C_WORDS + w)
        tl.store(dst + C_WORD + token[:, None] * C_WORDS + w, x)
    if D_WORDS > 0:
        w = tl.arange(0, D_WORDS)[None, :]
        x = tl.load(src + D_WORD + slot[:, None] * D_WORDS + w)
        tl.store(dst + D_WORD + token[:, None] * D_WORDS + w, x)
    if S_BYTES > 0:
        per_group: tl.constexpr = S_BYTES // SWIZZLE
        d = tl.arange(0, S_BYTES)[None, :]
        inner = (d // per_group) * S_BYTES + (d % per_group) * SWIZZLE
        s_slot = slot[:, None]
        s_token = token[:, None]
        src_off = (s_slot // SWIZZLE) * (SWIZZLE * S_BYTES) + inner + s_slot % SWIZZLE
        dst_off = (s_token // SWIZZLE) * (SWIZZLE * S_BYTES) + inner + s_token % SWIZZLE
        src_bytes = received_bytes + source[:, None] * (4 * PAGE_WORDS) + S_BYTE
        x = tl.load(src_bytes + src_off)
        tl.store(out_bytes + g * (4 * PAGE_WORDS) + S_BYTE + dst_off, x)


@triton.jit
def _dcp_agv_push_kernel(
    S0,
    S1,
    S2,
    D0,
    D1,
    D2,
    D3,
    EP,
    half_words,
    F0,
    F1,
    F2,
    N0,
    N1,
    N2,
    O1,
    O2,
    BLOCK: tl.constexpr,
):
    # This rank's block of tensor k (words [F_k, F_k + N_k) of its rows) -> the
    # same words of region k (at word O_k) of every rank's current half.
    c = tl.program_id(0)
    k = tl.program_id(1)
    w = c * BLOCK + tl.arange(0, BLOCK)
    if k == 0:
        m = w < N0
        v = tl.load(S0 + F0 + w, mask=m)
        dst = F0 + w
    elif k == 1:
        m = w < N1
        v = tl.load(S1 + F1 + w, mask=m)
        dst = O1 + F1 + w
    else:
        m = w < N2
        v = tl.load(S2 + F2 + w, mask=m)
        dst = O2 + F2 + w
    dst = (tl.load(EP) % 2) * half_words + dst
    tl.store(D0 + dst, v, mask=m)
    tl.store(D1 + dst, v, mask=m)
    tl.store(D2 + dst, v, mask=m)
    tl.store(D3 + dst, v, mask=m)


@triton.jit
def _dcp_agv_copyout_kernel(
    T0,
    T1,
    T2,
    L,
    EP,
    half_words,
    F0,
    F1,
    F2,
    E0,
    E1,
    E2,
    N0,
    N1,
    N2,
    O1,
    O2,
    BLOCK: tl.constexpr,
):
    # Every word of tensor k's rows outside this rank's block [F_k, E_k) from
    # region k of the local half the last barrier closed.
    c = tl.program_id(0)
    k = tl.program_id(1)
    w = c * BLOCK + tl.arange(0, BLOCK)
    base = ((tl.load(EP) - 1) % 2) * half_words
    if k == 0:
        m = (w < N0) & ((w < F0) | (w >= E0))
        v = tl.load(L + base + w, mask=m)
        tl.store(T0 + w, v, mask=m)
    elif k == 1:
        m = (w < N1) & ((w < F1) | (w >= E1))
        v = tl.load(L + base + O1 + w, mask=m)
        tl.store(T1 + w, v, mask=m)
    else:
        m = (w < N2) & ((w < F2) | (w >= E2))
        v = tl.load(L + base + O2 + w, mask=m)
        tl.store(T2 + w, v, mask=m)


# ----------------------------------------------------------------------------- channel
class PushChannel:
    """Two halves of symmetric memory over the TP group of 4 + barrier flags."""

    ROWS_BLOCK = 1024

    def __init__(self, group: Any, buf: torch.Tensor, half: int) -> None:
        import torch.distributed._symmetric_memory as symm

        self.rank, self.ranks = group.rank_in_group, list(group.ranks)
        self.dev = buf.device
        total = buf.numel()
        handle = symm.rendezvous(buf, group.cpu_group.group_name)
        peers = [
            handle.get_buffer(p, (total,), torch.uint8, storage_offset=0)
            for p in range(WORLD)
        ]
        buf.zero_()
        self.ep = torch.zeros(8, dtype=torch.int64, device=self.dev)
        torch.cuda.synchronize()
        dist.barrier(group=group.cpu_group)
        self.half_bytes, self.half_words = half, half // 4
        self.data = [p[: 2 * half].view(torch.int32) for p in peers]
        self.local8 = peers[self.rank][: 2 * half]
        self.flags = [p[2 * half : total].view(torch.int64) for p in peers]
        self._handle, self._buf = handle, buf
        # As sp_resid's channel: a barrier that gave up would read stale data,
        # so it waits as long as an NCCL collective would.
        self.spin = (1 << 31) - 1

    def errors(self) -> int:
        return int(self.ep[1].item())

    def barrier(self) -> None:
        f = self.flags
        _dcp_ag_barrier_kernel[(1,)](
            f[0], f[1], f[2], f[3], f[self.rank], self.ep,
            RANK=self.rank, SPIN=self.spin, num_warps=1,
        )


def _agree(ok: bool, group: Any) -> bool:
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.cpu_group)
    return int(flag.item()) == 1


def _channel(group: Any) -> PushChannel | None:
    """The process's channel, made at the first call (all ranks make the same
    calls, so they make it together); None if it cannot serve `group`."""
    ch = _STATE["ch"]
    if ch is not None:
        return ch if list(group.ranks) == ch.ranks else None
    if _STATE["failed"] or group.world_size != WORLD:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None  # not under capture; the next eager call makes it
    import torch.distributed._symmetric_memory as symm

    half = (HALF_MB << 20) // 64 * 64
    buf = why = None
    try:  # allocate everywhere first: a rank that fails must not leave
        # the others waiting in the rendezvous
        buf = symm.empty(2 * half + 256, dtype=torch.uint8, device=torch.device(
            "cuda", torch.cuda.current_device()))
    except Exception as e:  # noqa: BLE001
        why = f"allocation: {e!r}"[:300]
    ok = _agree(buf is not None, group)
    if ok:  # every rank gets here, and calls the second _agree
        try:
            ch = PushChannel(group, buf, half)
        except Exception as e:  # noqa: BLE001
            why = f"rendezvous: {e!r}"[:300]
        ok = _agree(ch is not None, group)
    if not ok:
        logger.warning(
            "VLLM_NM4_DCP_AG ignored (NCCL gathers kept): %s",
            why or "channel failed on another rank",
        )
        _STATE["failed"] = True
        return None
    _STATE["ch"] = ch
    logger.info(
        "DCP prefill gathers: symmetric-memory push (2 x %d MB)%s",
        HALF_MB,
        ", prefill selections too" if ROWS else "",
    )
    return ch


def _nccl(kind: str, why: str) -> None:
    STATS[kind + "_nccl"] += 1
    if why not in _STATE["why"]:
        _STATE["why"].add(why)
        logger.info("DCP push gather: %s call kept on NCCL (%s)", kind, why)


def _block(n: int) -> int:
    """The largest power of two dividing n, at most 1024."""
    return min(1024, n & -n)


def gather_pages(
    group: Any,
    pages: torch.Tensor,
    plan: Any,
    buffer: torch.Tensor,
    regions: dict,
) -> torch.Tensor | None:
    """dcp.gather_prefill_pages over the channel (same arguments, same `out`
    view of `buffer`, same bytes); None if the call keeps the NCCL path."""
    from vllm.models.nemotron_shortcut.nvidia.sdsa.dcp import _V_SCALE_SWIZZLE_TOKENS
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import PAGE

    ch = _channel(group)
    if ch is None:
        _nccl("pages", "no channel")
        return None
    world = group.world_size
    page_bytes = pages.shape[1]
    num_local, num_pages = plan.num_local, plan.num_pages
    if world * num_local * page_bytes > ch.half_bytes:
        _nccl("pages", f"{world * num_local * page_bytes >> 20} MB > half")
        return None
    if (
        pages.dtype != torch.uint8
        or pages.stride(1) != 1
        or pages.stride(0) % 4
        or page_bytes % 4
        or pages.storage_offset() % 4
        or pages.device != ch.dev
    ):
        _nccl("pages", "page layout")
        return None
    region = buffer.numel() // (2 * world + 1) * world
    assert world * num_local * page_bytes <= region
    out = buffer[: region // page_bytes * page_bytes].view(-1, page_bytes)
    page_words = page_bytes // 4
    block = _block(page_words)
    if block < 32:
        _nccl("pages", "page size")
        return None
    words = pages.view(torch.int32)
    if num_local > 0:
        d = ch.data
        _dcp_ag_push_kernel[(num_local, page_words // block)](
            words, plan.pack_pages, d[0], d[1], d[2], d[3], ch.ep,
            words.stride(0), num_local, ch.half_words,
            RANK=ch.rank, PAGE_WORDS=page_words, BLOCK=block,
            num_warps=max(1, min(4, block // 128)),
        )
    ch.barrier()
    kw = {}
    for name in "ABCD":
        offset, size = regions.get(name, (0, 0))
        assert offset % 4 == 0 and size % 4 == 0
        kw[f"{name}_WORD"], kw[f"{name}_WORDS"] = offset // 4, size // 4
    s_offset, s_size = regions.get("S", (0, 0))
    _dcp_ag_interleave_kernel[(num_pages,)](
        ch.data[ch.rank],
        ch.local8,
        ch.ep,
        ch.half_words,
        out.view(torch.int32),
        out,
        plan.sources,
        num_local,
        PAGE_WORDS=page_words,
        PAGE_TOKENS=PAGE,
        W=world,
        S_BYTE=s_offset,
        S_BYTES=s_size,
        SWIZZLE=_V_SCALE_SWIZZLE_TOKENS,
        num_warps=4,
        **kw,
    )
    STATS["pages"] += 1
    return out


def gatherv_rows(tp: Any, items: list) -> bool:
    """``mixed_fast.inplace_gatherv`` of up to three (tensor, sizes) pairs in one
    push: each tensor's first sum(sizes) rows hold every rank's block of
    sizes[r] rows in rank order, this rank's block filled; afterwards every
    block holds its rank's rows. False (nothing issued) if this call keeps the
    NCCL path; the conditions are the same on every rank."""
    ch = _channel(tp)
    if ch is None:
        _nccl("rows", "no channel")
        return False
    if not 1 <= len(items) <= 3:
        _nccl("rows", "item count")
        return False
    plans, offset = [], 0
    for t, sizes in items:
        total = sum(sizes)
        if len(sizes) != WORLD or total <= 0 or t.shape[0] < total:
            _nccl("rows", "sizes")
            return False
        rows = t[:total]
        row_bytes = rows[0].numel() * rows.element_size() if rows.dim() > 1 else rows.element_size()
        if not rows.is_contiguous() or row_bytes % 4 or rows.device != ch.dev:
            _nccl("rows", "row layout")
            return False
        row_words = row_bytes // 4
        first = sum(sizes[: ch.rank]) * row_words
        plans.append(
            (rows.view(-1).view(torch.int32), offset, first, sizes[ch.rank] * row_words, total * row_words)
        )
        offset += -(-total * row_words // 16) * 16  # regions on 64-byte boundaries
    if offset > ch.half_words:
        _nccl("rows", f"{offset >> 18} MB > half")
        return False
    while len(plans) < 3:
        plans.append((plans[0][0], 0, 0, 0, 0))
    src = [p[0] for p in plans]
    reg = [p[1] for p in plans]
    first = [p[2] for p in plans]
    mine = [p[3] for p in plans]
    total = [p[4] for p in plans]
    k = len(items)
    blk = ch.ROWS_BLOCK
    if max(mine) > 0:
        d = ch.data
        _dcp_agv_push_kernel[(triton.cdiv(max(mine), blk), k)](
            src[0], src[1], src[2], d[0], d[1], d[2], d[3], ch.ep, ch.half_words,
            first[0], first[1], first[2], mine[0], mine[1], mine[2], reg[1], reg[2],
            BLOCK=blk, num_warps=4,
        )
    ch.barrier()
    _dcp_agv_copyout_kernel[(triton.cdiv(max(total), blk), k)](
        src[0], src[1], src[2], ch.data[ch.rank], ch.ep, ch.half_words,
        first[0], first[1], first[2],
        first[0] + mine[0], first[1] + mine[1], first[2] + mine[2],
        total[0], total[1], total[2], reg[1], reg[2],
        BLOCK=blk, num_warps=4,
    )
    STATS["rows"] += 1
    return True
