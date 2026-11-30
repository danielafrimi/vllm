# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP16 GDP recurrent state (``--mamba-ssm-cache-dtype float16``, optionally
with ``--enable-mamba-cache-stochastic-rounding``); default off.

The recurrence keeps computing in FP32 everywhere (the CUDA verify chain in
gdp_recur.py, the FROST prefill, its checkpoint series); only the pool slots
are FP16. Every load from the pool widens FP16 -> FP32 (exact) and every store
of a state into the pool rounds FP32 -> FP16: to nearest even, or, with the
stochastic-rounding flag, stochastically with the hardware
``cvt.rs.f16x2.f32`` (SM100 family) and 13 Philox random bits per element.

Random bits follow FlashInfer CAKE's FP16-pool contract (our FlashInfer
branch, flashinfer/cake_gdp.py), so the CUDA verify, this module's stores and
CAKE round a value identically for the same seed and counter:

* key: the layer's 64-bit seed for the step (low word, high word);
* counter: ``(lo32(o), hi32(o), 0, 0)``, ``o`` the pool element offset of
  ``(slot, head, row, kc)`` with ``kc = (col % 64) & ~3``: one Philox-4x32-R
  draw (4 words) serves columns ``kc .. kc + 3`` (words 0, 1) and
  ``kc + 64 .. kc + 67`` (words 2, 3); each word rounds one column pair
  (``rbits & 0x1FFF1FFF``, the even column in the low half);
* the verify uses its read slot as ``slot`` (its snapshots of one call share
  bits: exactly one of them survives into the next step); the prefill stores
  use the destination slot.

Seeds: one int64 per GDP layer in a device buffer that the first GDP layer of
each forward refills (``random_``, torch's graph-safe Philox: new seeds at
every CUDA graph replay); layer ``i`` reads entry ``i``. vLLM's Mamba2 SSU path
draws ``torch.randint`` per call instead; one refill per step keeps the extra
launches at one.
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

logger = init_logger(__name__)

# FlashInfer CAKE's accepted Philox round counts (cake_gdp_backend).
PHILOX_ROUNDS_MIN = 5
PHILOX_ROUNDS_MAX = 16
PHILOX_ROUNDS_DEFAULT = 10
NOISE_MASK = 0x1FFF1FFF
STATE_COLS = 128

_SEED_CAP = 256
# (device index, owner) -> int64 seeds; owner = id(vllm_config): one buffer and
# one refreshing first layer per model instance.
_seeds: dict[tuple[int, int], torch.Tensor] = {}
_num_layers: dict[int, int] = {}
_ENGAGED: set[str] = set()
_KINDS = {
    "verify": "MTP verify / decode stores (CUDA recurrence)",
    "gather": "prefill initial states widened from the FP16 pool",
    "scatter": "prefill final states rounded into the FP16 pool",
    "export": "prefill checkpoints rounded into the FP16 pool",
}


def engaged(kind: str) -> None:
    """Log the first use of each FP16-state path (engagement checks read it)."""
    if kind not in _ENGAGED:
        _ENGAGED.add(kind)
        logger.info("FP16 GDP state engaged: %s", _KINDS[kind])


def philox_rounds(vllm_config) -> int:
    """Rounds of the stochastic rounding, 0 = round to nearest even."""
    mc = vllm_config.mamba_config
    if not mc.enable_stochastic_rounding:
        return 0
    rounds = mc.stochastic_rounding_philox_rounds or PHILOX_ROUNDS_DEFAULT
    if not PHILOX_ROUNDS_MIN <= rounds <= PHILOX_ROUNDS_MAX:
        raise ValueError(
            f"FP16 GDP state: --mamba-cache-philox-rounds must be "
            f"{PHILOX_ROUNDS_MIN} to {PHILOX_ROUNDS_MAX} (0 = "
            f"{PHILOX_ROUNDS_DEFAULT}), got {rounds}"
        )
    return rounds


def _buffer(device: torch.device, owner: int) -> torch.Tensor:
    buf = _seeds.get((device.index, owner))
    if buf is None:
        buf = _seeds[(device.index, owner)] = torch.zeros(
            _SEED_CAP, dtype=torch.int64, device=device
        )
    return buf


def register_layer(device: torch.device, owner: int) -> int:
    """A GDP layer's seed index within its model (``owner``: one id per model
    instance, e.g. ``id(vllm_config)``); index 0 refreshes the seeds. The
    buffer is allocated here, before any CUDA graph capture."""
    index = _num_layers.get(owner, 0)
    if index >= _SEED_CAP:
        raise ValueError(f"FP16 GDP state: more than {_SEED_CAP} GDP layers")
    _num_layers[owner] = index + 1
    _buffer(device, owner)
    return index


def seed(device: torch.device, owner: int, index: int) -> torch.Tensor:
    """Layer ``index``'s one-element int64 seed on ``device``."""
    return _buffer(device, owner)[index : index + 1]


def refresh(device: torch.device, owner: int) -> None:
    """New seeds for every layer of the model (its first GDP layer, once per
    forward; torch's graph-safe RNG gives new values at every graph replay)."""
    _buffer(device, owner).random_(0, 1 << 62)


@triton.jit
def _cvt_rs_lo(x, rbits):
    return tl.inline_asm_elementwise(
        asm="{\n.reg .b32 t;\n.reg .b16 u;\n.reg .f32 z;\nmov.f32 z, 0f00000000;\n"
        "cvt.rs.f16x2.f32 t, z, $1, $2;\nmov.b32 {$0, u}, t;\n}",
        constraints="=h,r,r",
        args=(x, rbits),
        dtype=tl.float16,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _cvt_rs_hi(x, rbits):
    return tl.inline_asm_elementwise(
        asm="{\n.reg .b32 t;\n.reg .b16 u;\n.reg .f32 z;\nmov.f32 z, 0f00000000;\n"
        "cvt.rs.f16x2.f32 t, $1, z, $2;\nmov.b32 {u, $0}, t;\n}",
        constraints="=h,r,r",
        args=(x, rbits),
        dtype=tl.float16,
        is_pure=True,
        pack=1,
    )


@triton.jit
def round_f16(x, row_off, col, seed_ptr, ROUNDS: tl.constexpr):
    """FP32 ``x`` -> FP16 under CAKE's FP16-pool contract.

    ``row_off``: pool element offset of the state row's column 0 (int64),
    ``col``: the element's column (0..127). ``ROUNDS`` 0: nearest even.
    """
    if ROUNDS == 0:
        y = x.to(tl.float16)
    else:
        seed_val = tl.load(seed_ptr)
        ctr = row_off + (col % 64) // 4 * 4
        c0 = (ctr & 0xFFFFFFFF).to(tl.uint32)
        c1 = (ctr >> 32).to(tl.uint32)
        zero = c0 * 0
        w0, w1, w2, w3 = tl.philox(seed_val, c0, c1, zero, zero, ROUNDS)
        upper_pair = (col % 4) >= 2
        word = tl.where(
            col >= 64, tl.where(upper_pair, w3, w2), tl.where(upper_pair, w1, w0)
        )
        rbits = word & 0x1FFF1FFF
        y = tl.where((col % 2) == 1, _cvt_rs_hi(x, rbits), _cvt_rs_lo(x, rbits))
    return y


@triton.jit
def _gather_widen_kernel(
    src,
    idx,
    keep,
    dst,
    s_src,
    n_src,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
    MASKED: tl.constexpr,
    PDL: tl.constexpr,
):
    # dst[i] = float32(src[idx[i]]); rows where keep[i] is False: zeros.
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    i = tl.program_id(1).to(tl.int64)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < ROW
    j = tl.load(idx + i).to(tl.int64)
    j = tl.where(j < 0, j + n_src, j)
    if MASKED:
        m_src = m & tl.load(keep + i).to(tl.int1)
    else:
        m_src = m
    v = tl.load(src + j * s_src + offs, mask=m_src, other=0.0)
    tl.store(dst + i * ROW + offs, v.to(tl.float32), mask=m)


@triton.jit
def _scatter_round_kernel(
    dst,
    idx,
    src,
    seed_ptr,
    s_dst,
    s_src,
    n_dst,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
    COLS: tl.constexpr,
    ROUNDS: tl.constexpr,
    PDL: tl.constexpr,
):
    # dst[idx[i]] = round_f16(src[i]).
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    i = tl.program_id(1).to(tl.int64)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < ROW
    j = tl.load(idx + i).to(tl.int64)
    j = tl.where(j < 0, j + n_dst, j)
    x = tl.load(src + i * s_src + offs, mask=m, other=0.0)
    col = offs % COLS
    y = round_f16(x, j * s_dst + (offs - col), col, seed_ptr, ROUNDS)
    tl.store(dst + j * s_dst + offs, y, mask=m)


@triton.jit
def _export_round_kernel(
    dst,
    state_idx_ptr,
    offsets_ptr,
    s_offsets,
    src,
    rows_ptr,
    seed_ptr,
    s_dst,
    s_src,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
    COLS: tl.constexpr,
    NULL_IDX: tl.constexpr,
    HAS_ROWS: tl.constexpr,
    ROUNDS: tl.constexpr,
    PDL: tl.constexpr,
):
    # The recurrent half of MambaPrefillCheckpointExporter.export (same
    # validity rule) with the store rounded to the FP16 pool.
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    seq = tl.program_id(1)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    sidx = tl.load(state_idx_ptr + seq).to(tl.int64)
    cpo = tl.load(offsets_ptr + seq * s_offsets)
    valid = (sidx != NULL_IDX) & (cpo > 0)
    if HAS_ROWS:
        row = tl.load(rows_ptr + seq).to(tl.int64)
    else:
        row = seq.to(tl.int64)
    m = (offs < ROW) & valid
    x = tl.load(src + row * s_src + offs, mask=m, other=0.0)
    col = offs % COLS
    y = round_f16(x, sidx * s_dst + (offs - col), col, seed_ptr, ROUNDS)
    tl.store(dst + sidx * s_dst + offs, y, mask=m)


def _block(row: int) -> tuple[int, int]:
    block = min(1024, triton.next_power_of_2(row))
    return block, triton.cdiv(row, block)


def _check_pool(pool: torch.Tensor) -> int:
    assert pool.dtype == torch.float16 and pool.dim() >= 2
    assert pool[0].is_contiguous() and pool.size(-1) == STATE_COLS
    return pool[0].numel()


def _rows(t: torch.Tensor, n: int, row: int) -> torch.Tensor:
    assert t.dtype == torch.float32 and t.size(0) == n and t[0].numel() == row
    if not (t.stride(-1) == 1 and t[0].is_contiguous()):
        t = t.contiguous()
    return t


def gather_rows(
    pool: torch.Tensor,
    idx: torch.Tensor,
    keep: torch.Tensor | None = None,
    pdl: bool = False,
) -> torch.Tensor:
    """``pool[idx]`` widened to a new dense FP32 tensor, rows where ``keep``
    is False zeroed (exact); one launch (a PDL launch with ``pdl``)."""
    row = _check_pool(pool)
    idx = idx.reshape(-1)
    n = idx.numel()
    out = torch.empty((n, *pool.shape[1:]), dtype=torch.float32, device=pool.device)
    if n == 0:
        return out
    if not idx.is_contiguous():
        idx = idx.contiguous()
    if keep is not None:
        assert keep.dtype == torch.bool and keep.numel() >= n
        keep = keep.reshape(-1)[:n].contiguous()
    block, nblk = _block(row)
    _gather_widen_kernel[(nblk, n)](
        pool,
        idx,
        idx if keep is None else keep,
        out,
        pool.stride(0),
        pool.size(0),
        ROW=row,
        BLOCK=block,
        MASKED=keep is not None,
        PDL=pdl,
        num_warps=4,
        **({"launch_pdl": True} if pdl else {}),
    )
    engaged("gather")
    return out


def scatter_rows(
    pool: torch.Tensor,
    idx: torch.Tensor,
    src: torch.Tensor,
    seed_t: torch.Tensor | None,
    rounds: int,
    pdl: bool = False,
) -> None:
    """``pool[idx] = src`` (FP32 rows) rounded to the FP16 pool; ``idx`` rows
    unique; ``rounds`` 0: nearest even, else stochastic with ``seed_t``."""
    row = _check_pool(pool)
    idx = idx.reshape(-1)
    n = idx.numel()
    if n == 0:
        return
    if not idx.is_contiguous():
        idx = idx.contiguous()
    src = _rows(src, n, row)
    if rounds:
        assert seed_t is not None and seed_t.dtype == torch.int64
    block, nblk = _block(row)
    _scatter_round_kernel[(nblk, n)](
        pool,
        idx,
        src,
        seed_t if rounds else idx,
        pool.stride(0),
        src.stride(0),
        pool.size(0),
        ROW=row,
        BLOCK=block,
        COLS=STATE_COLS,
        ROUNDS=rounds,
        PDL=pdl,
        num_warps=4,
        **({"launch_pdl": True} if pdl else {}),
    )
    engaged("scatter")


def export_rows(
    pool: torch.Tensor,
    state_indices: torch.Tensor,
    offsets: torch.Tensor,
    src: torch.Tensor,
    rows: torch.Tensor | None,
    seed_t: torch.Tensor | None,
    rounds: int,
    pdl: bool = False,
) -> None:
    """The recurrent checkpoint stores of a prefill export into the FP16 pool:
    checkpoint ``i`` (slot ``state_indices[i]``, skipped for the null block
    or offset 0) takes row ``rows[i]`` (default ``i``) of ``src``."""
    row = _check_pool(pool)
    n = offsets.numel()
    if n == 0:
        return
    assert state_indices.numel() == n and src.dtype == torch.float32
    assert src[0].numel() == row and src.stride(-1) == 1 and src[0].is_contiguous()
    if rows is not None:
        assert rows.numel() == n
        rows = rows.reshape(-1).contiguous()
    if rounds:
        assert seed_t is not None and seed_t.dtype == torch.int64
    block, nblk = _block(row)
    _export_round_kernel[(nblk, n)](
        pool,
        state_indices.reshape(-1).contiguous(),
        offsets,
        offsets.stride(0),
        src,
        state_indices if rows is None else rows,
        seed_t if rounds else offsets,
        pool.stride(0),
        src.stride(0),
        ROW=row,
        BLOCK=block,
        COLS=STATE_COLS,
        NULL_IDX=NULL_BLOCK_ID,
        HAS_ROWS=rows is not None,
        ROUNDS=rounds,
        PDL=pdl,
        num_warps=4,
        **({"launch_pdl": True} if pdl else {}),
    )
    engaged("export")
