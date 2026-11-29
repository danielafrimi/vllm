# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact, faster TP all-gathers.

Off by default (--enable-fast-tp-all-gather). Without it nothing here is
built, and every all-gather keeps its PyNccl path.

In an MTP decode cycle the TP group all-gathers three things:
  * the target logits;
  * the MTP head's ``eh_proj`` output (ColumnParallel, ``gather_output``), once
    per draft step;
  * the draft logits, once per draft step. These are only reduced to an argmax.
At TP8 over MNNVL and C=1 these are 15 NCCL ring calls of about 20 us each. At
TP4 and C=128 they are 9 calls, each followed by a movedim copy (dim -1), and the
draft logits by a full-vocab argmax.

Three paths:
  * ``FastAllGather.vocab_parallel_argmax`` replaces "gather the draft logits,
    then argmax". Each rank takes the argmax of its vocab shard. Only 16-byte
    (value, index) records are gathered, then reduced with ``torch.argmax``
    semantics: the first NaN wins; otherwise the lowest index of the maximum,
    with -0.0 == +0.0. The token ids are identical.
  * ``FastAllGather.all_gather`` serves a TP all-gather of up to 1-2 MB per rank
    with the Lamport one-shot kernel of ``_C_custom_ar``, which the SDSA top-k
    gather already uses. It moves 16-byte packets through NVLink multicast in a
    few us.
  * ``FastAllGather.nccl_all_gather`` serves larger gathers along a non-leading
    dim. It keeps NCCL but replaces the movedim + reshape copy with a row-block
    copy kernel.

Exactness. The Lamport protocol marks a 32-bit word that is not yet written
with 0x80000000, and rewrites any payload word holding that value to 0. In
bf16 that is a (+0.0, -0.0) pair; in fp32 it is -0.0. To stay bit-exact, the
Lamport gather sends each 16-bit unit of the payload in its own 32-bit word,
``(unit << 16) | 1``, which is never the sentinel. It unpacks after the gather,
and the unpack also lays out the gathered dimension (no movedim copy). The
argmax records cannot hold the sentinel either: the value's -0.0 becomes +0.0,
which compares equal, and the index and flag words are small non-negative
integers. Every path only moves bits; nothing is computed on the payload.

Channels. A Lamport call clears the previous call's stage of its buffer with
its own grid. A 1-block call after a multi-MB call on the same buffer would
stall, so each size class gets its own symmetric-memory buffer and epoch
counter: argmax records, small gathers and large gathers. Each is registered
with the CustomAllreduce object (the op needs its RankData) and is separate
from the buffer of ``CustomAllreduce.custom_all_gather``.

Every call is a fixed sequence of kernel launches on the current stream, with
no host sync and outputs from the caching allocator, so it can be captured in
a CUDA graph. All TP ranks make the same calls in the same order (SPMD); the
Lamport epochs depend on that. The path choice depends only on shape and dtype,
which are the same on every rank.
"""

from math import prod

import torch
import torch.distributed as dist

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

LABEL = "fast TP all-gather"

try:
    import torch.distributed._symmetric_memory as torch_symm_mem
except ImportError:  # pragma: no cover
    torch_symm_mem = None

# Encoded payload caps, in bytes per rank.
# eh_proj (hidden H) encodes to H/2 B/token at TP8 and H B/token at TP4;
# one row of target logits (vocab V, FP32) to V/2 B at TP8 and V B at TP4.
SMALL_CAP_BYTES = 1024 * 1024  # eh_proj decode steps (TP4 C=128: 128 x H B)
# The large cap follows CustomAllreduce's validated MNNVL all-gather sizes per
# world size (TP8: 2 MB -> target logits <= 15 rows; TP4: 4 MB -> <= 15 rows,
# eh_proj <= 744 tokens).
LARGE_CAP_BYTES_BY_WORLD = {2: 8 << 20, 4: 4 << 20, 6: 2 << 20, 8: 2 << 20, 16: 2 << 20}
ARGMAX_CAP_BYTES = 64 * 1024  # 16-byte records: up to 1024 rows x ARGMAX_SPLITS
ARGMAX_SPLITS = 4  # CTAs per row in the local argmax (each yields one record)

_ENC_BLOCK = 1024
_DEC_BLOCK = 1024
_ARGMAX_BLOCK = 2048
_LAMPORT_SENTINEL_I32 = -2147483648  # 0x80000000
_EPOCH_WORDS = 32
_GATHER_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_LAMPORT_WORLD_SIZES = (2, 4, 6, 8, 16)


# ----------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_units", "n_words"])
def _ag_encode_kernel(src_ptr, dst_ptr, n_units, n_words, BLOCK: tl.constexpr):
    """int16 units -> int32 words ``(unit << 16) | 1``; pad words up to n_words: 1."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    unit = tl.load(src_ptr + offs, mask=offs < n_units, other=0)
    word = (unit.to(tl.int32) << 16) | 1
    tl.store(dst_ptr + offs, word, mask=offs < n_words)


@triton.jit(do_not_specialize=["outer", "inner", "rank_stride", "world_size"])
def _ag_unpack_kernel(
    src_ptr,
    out_ptr,
    outer,
    inner,
    rank_stride,
    world_size,
    DECODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gathered [world, rank_stride] (rank r: [outer, inner] units, then
    padding) -> [outer, world, inner]. DECODE: src holds Lamport words
    ``(unit << 16) | 1`` and out int16 units; otherwise a plain copy."""
    row = tl.program_id(0)  # output row (o, r), r fastest
    o = row // world_size
    r = row - o * world_size
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < inner
    src = src_ptr + r.to(tl.int64) * rank_stride + o.to(tl.int64) * inner
    val = tl.load(src + offs, mask=m, other=0)
    if DECODE:
        val = (val >> 16).to(tl.int16)  # arithmetic shift: the exact 16-bit unit
    tl.store(out_ptr + row.to(tl.int64) * inner + offs, val, mask=m)


@triton.jit(do_not_specialize=["stride_row", "n_valid", "chunk", "vocab_start"])
def _local_argmax_kernel(
    logits_ptr,
    stride_row,
    n_valid,
    chunk,
    vocab_start,
    rec_ptr,
    NSPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One record per (row, split) of columns [split*chunk, min(+chunk, n_valid)):
    [value bits (-0.0 -> +0.0; NaN if any), global index, has-candidate, 1].
    Index = first NaN if any, else the first maximum (torch.argmax order)."""
    row = tl.program_id(0)
    split = tl.program_id(1)
    big: tl.constexpr = 2147483647
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_valid)
    base = logits_ptr + row.to(tl.int64) * stride_row
    best_val = tl.full((), float("-inf"), tl.float32)
    best_idx = tl.full((), big, tl.int32)
    nan_idx = tl.full((), big, tl.int32)
    for start in range(lo, hi, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < hi
        x = tl.load(base + offs, mask=m, other=0.0).to(tl.float32)
        num = m & (x == x)
        nan_idx = tl.minimum(nan_idx, tl.min(tl.where(m & (x != x), offs, big), 0))
        xv = tl.where(num, x, float("-inf"))
        cmax = tl.max(xv, 0)
        cidx = tl.min(tl.where(num & (xv == cmax), offs, big), 0)
        # Strictly greater replaces: on ties the earlier (lower) index stays.
        upd = (cidx < big) & ((cmax > best_val) | (best_idx == big))
        best_idx = tl.where(upd, cidx, best_idx)
        best_val = tl.where(upd, cmax, best_val)
    has_nan = nan_idx < big
    has_cand = has_nan | (best_idx < big)
    val = tl.where(has_nan, float("nan"), best_val)
    bits = val.to(tl.int32, bitcast=True)
    bits = tl.where(bits == -2147483648, 0, bits)
    idx = tl.where(has_nan, nan_idx, best_idx)
    gidx = tl.where(has_cand, vocab_start + idx, 0)
    rec = rec_ptr + (row * NSPLIT + split) * 4
    tl.store(rec + 0, bits)
    tl.store(rec + 1, gidx)
    tl.store(rec + 2, has_cand.to(tl.int32))
    tl.store(rec + 3, 1)


@triton.jit(do_not_specialize=["rows", "n_cand"])
def _argmax_combine_kernel(
    rec_ptr, out_ptr, rows, n_cand, NSPLIT: tl.constexpr, P: tl.constexpr
):
    """Gathered records [world, rows, NSPLIT, 4] -> int64 token per row. Candidate
    c = rank * NSPLIT + split is ascending in vocab index, so the first NaN /
    first maximum over c is torch.argmax over the full row."""
    row = tl.program_id(0)
    big: tl.constexpr = 2147483647
    c = tl.arange(0, P)
    cm = c < n_cand
    r = c // NSPLIT
    s = c - r * NSPLIT
    rec = rec_ptr + ((r * rows + row) * NSPLIT + s) * 4
    bits = tl.load(rec + 0, mask=cm, other=0)
    gidx = tl.load(rec + 1, mask=cm, other=0)
    ok = cm & (tl.load(rec + 2, mask=cm, other=0) == 1)
    v = bits.to(tl.float32, bitcast=True)
    num = ok & (v == v)
    first_nan = tl.min(tl.where(ok & (v != v), c, big), 0)
    vv = tl.where(num, v, float("-inf"))
    vmax = tl.max(vv, 0)
    first_max = tl.min(tl.where(num & (vv == vmax), c, big), 0)
    pick = tl.where(first_nan < big, first_nan, first_max)
    tok = tl.sum(tl.where(c == pick, gidx, 0), 0)
    tl.store(out_ptr + row, tok.to(tl.int64))


# ----------------------------------------------------------------------------
# Local helpers (no communication; also used by the CPU tests)
# ----------------------------------------------------------------------------


def encode_units(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Contiguous tensor -> (int32 words padded to a multiple of 4, number of units)."""
    units = x.reshape(-1).view(torch.int16)
    n_units = units.numel()
    n_words = (n_units + 3) // 4 * 4
    words = torch.empty(n_words, dtype=torch.int32, device=x.device)
    _ag_encode_kernel[(triton.cdiv(n_words, _ENC_BLOCK),)](
        units, words, n_units, n_words, BLOCK=_ENC_BLOCK
    )
    return words, n_units


def decode_gathered(
    gathered_words: torch.Tensor,
    shape: torch.Size | tuple[int, ...],
    dtype: torch.dtype,
    dim: int,
    world_size: int,
    rank_stride: int,
) -> torch.Tensor:
    """Gathered int32 words [world_size * rank_stride] -> concatenation along dim."""
    outer = prod(shape[:dim])
    out_shape = (
        tuple(shape[:dim]) + (world_size * shape[dim],) + tuple(shape[dim + 1 :])
    )
    out = torch.empty(out_shape, dtype=dtype, device=gathered_words.device)
    out_units = out.reshape(-1).view(torch.int16)
    inner = out_units.numel() // (outer * world_size)
    _ag_unpack_kernel[(outer * world_size, triton.cdiv(inner, _DEC_BLOCK))](
        gathered_words,
        out_units,
        outer,
        inner,
        rank_stride,
        world_size,
        DECODE=True,
        BLOCK=_DEC_BLOCK,
    )
    return out


def permute_gathered(
    flat: torch.Tensor,
    shape: torch.Size | tuple[int, ...],
    dim: int,
    world_size: int,
) -> torch.Tensor:
    """Rank-major gathered data [world_size * numel(shape)] (an NCCL all-gather
    output) -> its concatenation along dim, contiguous. A plain copy, in the
    widest integer unit that divides a rank's row."""
    outer = prod(shape[:dim])
    out_shape = (
        tuple(shape[:dim]) + (world_size * shape[dim],) + tuple(shape[dim + 1 :])
    )
    out = torch.empty(out_shape, dtype=flat.dtype, device=flat.device)
    inner_bytes = prod(shape[dim:]) * flat.element_size()
    unit = next(
        u
        for u in (torch.int64, torch.int32, torch.int16, torch.uint8)
        if inner_bytes % u.itemsize == 0
    )
    src = flat.view(torch.uint8).view(unit)
    dst = out.reshape(-1).view(torch.uint8).view(unit)
    inner = inner_bytes // unit.itemsize
    _ag_unpack_kernel[(outer * world_size, triton.cdiv(inner, _DEC_BLOCK))](
        src,
        dst,
        outer,
        inner,
        outer * inner,
        world_size,
        DECODE=False,
        BLOCK=_DEC_BLOCK,
    )
    return out


def local_argmax_records(
    logits: torch.Tensor, n_valid: int, vocab_start: int
) -> torch.Tensor:
    """[rows, >= n_valid] logits shard -> int32 records [rows * ARGMAX_SPLITS, 4]."""
    assert logits.dim() == 2 and logits.stride(-1) == 1
    rows = logits.shape[0]
    recs = torch.empty(
        (rows * ARGMAX_SPLITS, 4), dtype=torch.int32, device=logits.device
    )
    chunk = max(1, triton.cdiv(n_valid, ARGMAX_SPLITS))
    _local_argmax_kernel[(rows, ARGMAX_SPLITS)](
        logits,
        logits.stride(0),
        n_valid,
        chunk,
        vocab_start,
        recs,
        NSPLIT=ARGMAX_SPLITS,
        BLOCK=_ARGMAX_BLOCK,
    )
    return recs


def combine_argmax_records(
    gathered: torch.Tensor, rows: int, world_size: int
) -> torch.Tensor:
    """Gathered int32 records [world_size * rows * ARGMAX_SPLITS, 4] -> int64 [rows]."""
    out = torch.empty(rows, dtype=torch.int64, device=gathered.device)
    n_cand = world_size * ARGMAX_SPLITS
    _argmax_combine_kernel[(rows,)](
        gathered,
        out,
        rows,
        n_cand,
        NSPLIT=ARGMAX_SPLITS,
        P=triton.next_power_of_2(n_cand),
    )
    return out


# ----------------------------------------------------------------------------
# Lamport channels
# ----------------------------------------------------------------------------


def _all_ranks_true(group, value: bool) -> bool:
    t = torch.tensor(int(value), dtype=torch.int32, device="cpu")
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
    return bool(t.item())


class _LamportChannel:
    """A three-stage Lamport all-gather buffer (symmetric memory) and its epochs."""

    def __init__(self, ca, cap_bytes_per_rank: int, name: str):
        assert cap_bytes_per_rank % 16 == 0
        self.ca = ca
        self.name = name
        self.cap_bytes = cap_bytes_per_rank
        self.stage_bytes = cap_bytes_per_rank * ca.world_size
        size = 3 * self.stage_bytes
        buffer = torch_symm_mem.empty(size, dtype=torch.uint8, device=ca.device)
        handle = torch_symm_mem.rendezvous(buffer, ca.group.group_name)
        if handle.multicast_ptr == 0:
            raise RuntimeError("no multicast mapping")
        peers = [
            handle.get_buffer(peer, (size,), torch.uint8, storage_offset=0)
            for peer in range(ca.world_size)
        ]
        ptrs = [p.data_ptr() for p in peers]
        ops.register_buffer(ca._ptr, ptrs)
        buffer.view(torch.int32).fill_(_LAMPORT_SENTINEL_I32)
        self.epochs = torch.zeros(_EPOCH_WORDS, dtype=torch.int32, device=ca.device)
        self._buffer, self._handle, self._peers = buffer, handle, peers
        self.local_ptr = ptrs[ca.rank]
        self.multicast_ptr = handle.multicast_ptr

    def gather(self, words: torch.Tensor) -> torch.Tensor:
        """float32 view of contiguous words [n, ...] (16-byte multiple) ->
        [world * n, ...]."""
        assert words.dtype == torch.float32 and words.is_contiguous()
        assert words.numel() * 4 <= self.cap_bytes and words.numel() % 4 == 0
        out = torch.empty(
            (self.ca.world_size * words.shape[0],) + tuple(words.shape[1:]),
            dtype=torch.float32,
            device=words.device,
        )
        ops.mnnvl_lamport_all_gather(
            self.ca._ptr,
            words,
            out,
            self.local_ptr,
            self.multicast_ptr,
            self.epochs.data_ptr(),
            self.stage_bytes,
        )
        return out


class FastAllGather:
    def __init__(self, ca):
        self.ca = ca
        self.world_size = ca.world_size
        self.rank = ca.rank
        self.argmax_channel = _LamportChannel(ca, ARGMAX_CAP_BYTES, "argmax")
        self.small_channel = _LamportChannel(ca, SMALL_CAP_BYTES, "small")
        self.large_cap = LARGE_CAP_BYTES_BY_WORLD[ca.world_size]
        self.large_channel = _LamportChannel(ca, self.large_cap, "large")
        torch.accelerator.synchronize()
        dist.barrier(group=ca.group)
        self._warm_up_kernels()

    @classmethod
    def create(cls, ca, cpu_group) -> "FastAllGather | None":
        """Collective over cpu_group: every TP rank must call it."""
        why_not = ""
        if torch_symm_mem is None:
            why_not = "no torch symmetric memory"
        elif ca is None or ca.disabled:
            why_not = "custom collectives disabled"
        elif not ca.mnnvl_multicast_ptr:
            why_not = "no multicast (MNNVL Lamport) support"
        elif ca.world_size not in _LAMPORT_WORLD_SIZES or (
            ca.world_size == 16 and not ca.mnnvl_only
        ):
            why_not = f"world size {ca.world_size}"
        if not _all_ranks_true(cpu_group, not why_not):
            logger.warning(
                "%s ignored: %s", LABEL, why_not or "unsupported on another rank"
            )
            return None
        obj = None
        try:
            obj = cls(ca)
        except Exception as error:  # noqa: BLE001
            why_not = repr(error)
        if not _all_ranks_true(cpu_group, obj is not None):
            logger.warning(
                "%s ignored: channel setup failed: %s",
                LABEL,
                why_not or "on another rank",
            )
            return None
        logger.info(
            "%s: exact Lamport all-gathers enabled (world %d; per-rank caps: "
            "small %d KB, large %d KB, argmax %d KB)",
            LABEL,
            ca.world_size,
            SMALL_CAP_BYTES // 1024,
            obj.large_cap // 1024,  # type: ignore[union-attr]
            ARGMAX_CAP_BYTES // 1024,
        )
        return obj

    def _warm_up_kernels(self) -> None:
        """Compile the local kernels now (no communication), not under capture."""
        dev = self.ca.device
        for dtype in (torch.bfloat16, torch.float32):
            x = torch.zeros((2, 8), dtype=dtype, device=dev)
            words, n_units = encode_units(x)
            gathered = words.repeat(self.world_size)
            decode_gathered(gathered, x.shape, dtype, 1, self.world_size, words.numel())
            permute_gathered(
                x.reshape(-1).repeat(self.world_size), x.shape, 1, self.world_size
            )
            recs = local_argmax_records(x, 8, 0)
            combine_argmax_records(recs.repeat(self.world_size, 1), 2, self.world_size)
        torch.accelerator.synchronize()

    def gather(self, x: torch.Tensor, dim: int, pynccl_comm) -> torch.Tensor | None:
        """The Lamport one-shot gather, else the NCCL gather with the row-block
        copy (when PyNccl is up); None = neither applies."""
        out = self.all_gather(x, dim)
        if out is None and pynccl_comm is not None and not pynccl_comm.disabled:
            out = self.nccl_all_gather(pynccl_comm, x, dim)
        return out

    def all_gather(self, x: torch.Tensor, dim: int) -> torch.Tensor | None:
        """Bit-exact all-gather along dim, or None when it is not handled here."""
        if x.dtype not in _GATHER_DTYPES or x.dim() == 0 or x.numel() == 0:
            return None
        if dim < 0:
            dim += x.dim()
        n_units = x.numel() * x.element_size() // 2
        enc_bytes = (n_units + 3) // 4 * 16
        if enc_bytes <= SMALL_CAP_BYTES:
            channel = self.small_channel
        elif enc_bytes <= self.large_cap:
            channel = self.large_channel
        else:
            return None
        logger.info_once(
            "%s: Lamport path for TP all-gathers up to %d KB per rank "
            "(first: %s %s along dim %d)",
            LABEL,
            self.large_cap // 2048,
            tuple(x.shape),
            x.dtype,
            dim,
            scope="global",
        )
        x = x.contiguous()
        words, _ = encode_units(x)
        gathered = channel.gather(words.view(torch.float32))
        return decode_gathered(
            gathered.view(torch.int32),
            x.shape,
            x.dtype,
            dim,
            self.world_size,
            words.numel(),
        )

    def nccl_all_gather(
        self, pynccl_comm, x: torch.Tensor, dim: int
    ) -> torch.Tensor | None:
        """NCCL all-gather along a non-leading dim, laid out by a row-block copy
        instead of movedim + reshape. None when no copy is needed (all leading
        dims have size 1) or the dtype is not handled here."""
        if x.dtype not in _GATHER_DTYPES or x.dim() == 0 or x.numel() == 0:
            return None
        if dim < 0:
            dim += x.dim()
        if prod(x.shape[:dim]) == 1:
            return None
        logger.info_once(
            "%s: NCCL all-gather with a row-block layout copy (first: %s %s "
            "along dim %d)",
            LABEL,
            tuple(x.shape),
            x.dtype,
            dim,
            scope="global",
        )
        x = x.contiguous()
        flat = torch.empty(self.world_size * x.numel(), dtype=x.dtype, device=x.device)
        pynccl_comm.all_gather(flat, x)
        return permute_gathered(flat, x.shape, dim, self.world_size)

    def vocab_parallel_argmax(
        self, logits: torch.Tensor, n_valid: int, vocab_start: int
    ) -> torch.Tensor | None:
        """torch.argmax over the vocab-concatenated logits[:, :vocab] of all ranks.

        logits: this rank's [rows, shard] slice, whose first n_valid columns are
        global columns [vocab_start, vocab_start + n_valid)."""
        rows = logits.shape[0]
        if rows * ARGMAX_SPLITS * 16 > ARGMAX_CAP_BYTES:
            return None
        if rows == 0:
            return torch.empty(0, dtype=torch.int64, device=logits.device)
        logger.info_once(
            "%s: draft tokens by vocab-parallel argmax (first: %d rows)",
            LABEL,
            rows,
            scope="global",
        )
        if logits.stride(-1) != 1:
            logits = logits.contiguous()
        recs = local_argmax_records(logits, n_valid, vocab_start)
        gathered = self.argmax_channel.gather(recs.view(torch.float32))
        return combine_argmax_records(gathered.view(torch.int32), rows, self.world_size)


def make_draft_argmax(model, speculator) -> "object | None":
    """``hidden_states -> int64 draft tokens`` for a greedy draft head whose
    logits are ``LogitsProcessor(lm_head, h)`` with no scale or soft cap.
    Returns None (keep the full-logits path) unless the fast TP AG is on, the TP
    group has the fast gather, and the head qualifies."""
    from vllm.distributed.parallel_state import get_tp_group

    tp = get_tp_group()
    fast_ag = getattr(tp.device_communicator, "fast_ag", None)
    lm_head = getattr(model, "lm_head", None)
    lp = getattr(model, "logits_processor", None)
    if (
        tp.world_size == 1
        or fast_ag is None
        or not getattr(model, "vocab_parallel_draft_argmax", False)
    ):
        # Fast TP all-gather off (the default), TP = 1, or a draft model that
        # did not opt in: the full-logits path, nothing to report.
        return None
    why_not = ""
    if lm_head is None or lp is None:
        why_not = "no lm_head / logits_processor"
    elif getattr(lm_head, "tp_size", 1) != tp.world_size:
        why_not = "lm_head is not vocab-parallel over the TP group"
    elif lp.logits_as_input or lp.soft_cap is not None or lp.scale != 1.0:
        why_not = "logits scaling or soft cap"
    elif lm_head.shard_indices.num_added_elements_padded != 0:
        why_not = "added vocabulary"
    elif getattr(lm_head, "org_vocab_size", None) != lp.org_vocab_size:
        why_not = "logits processor and lm_head vocab sizes differ"
    elif getattr(lm_head, "bias", None) is not None:
        why_not = "lm_head bias"
    elif getattr(speculator, "acceptance_estimator", None) is not None:
        why_not = "the acceptance estimator needs the draft logits"
    if why_not:
        logger.warning(
            "%s: draft argmax keeps the full-logits path: %s", LABEL, why_not
        )
        return None
    shard = lm_head.shard_indices  # type: ignore[union-attr]
    n_valid = shard.num_org_elements
    vocab_start = shard.org_vocab_start_index

    def draft_argmax(hidden_states: torch.Tensor) -> torch.Tensor | None:
        # Same projection call as LogitsProcessor._get_logits, so this rank's
        # logits are bit-identical to its slice of the gathered logits.
        logits = lp._apply_head(lm_head, hidden_states, None)  # type: ignore[union-attr]
        return fast_ag.vocab_parallel_argmax(logits, n_valid, vocab_start)  # type: ignore[union-attr]

    logger.info(
        "%s: greedy draft tokens via vocab-parallel argmax (shard %d columns from %d)",
        LABEL,
        n_valid,
        vocab_start,
    )
    return draft_argmax
