# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP prefill launch overlap (VLLM_NM4_GDP_PDL=1, default off; in-run A/B
lever ``gdppdl``).

A served mixed step runs each GDP layer's prefill branch eagerly between two
piecewise CUDA graphs. An eager launch that is not a programmatic dependent
launch (PDL) leaves ~2 us of GPU idle before its kernel even when the host is
milliseconds ahead; the conv and FROST kernels, which launch with PDL, start
back to back ([internal]: ~1.07 ms of such gaps per mixed step in the GDP prefill
region). With the flag, the branch's other launches become PDL launches too:

* the split-norm, gates, checkpoint-export and split gather / scatter kernels
  launch with PDL (``griddepcontrol.wait`` first; the rest of each kernel is
  unchanged);
* the initial-state gather and zero fill (``ssm_state[idx]`` + ``masked_fill_``:
  an index conversion, a gather and a fill) is one PDL copy kernel;
* each final-state scatter (``ssm_state[idx] = s``: an index conversion and an
  ``index_put_``) and the split's phase-2 initial-state gather are one PDL copy
  kernel each;
* Route S's checkpoint export reads the states out of the series through the
  exporter's ``recurrent_rows`` instead of an ``index_select`` copy.

The copies move the same 4-byte words, and a PDL launch only lets a kernel
start while its predecessor drains: every kernel waits on
``griddepcontrol.wait`` before it touches memory. Bit-identical.
``VLLM_NM4_GDP_PDL_VERIFY=<n>``: each rank runs its first n prefill-branch
calls both ways from one snapshot of the cache rows they touch and compares
the outputs and those rows bit for bit (synchronizes: verify runs only).
"""

from __future__ import annotations

import collections
import os
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

GDP_PDL = os.environ.get("VLLM_NM4_GDP_PDL", "") not in ("", "0", "off")
LEVER = "gdppdl"
VERIFY = int(os.environ.get("VLLM_NM4_GDP_PDL_VERIFY", "0") or 0)

STATS: collections.Counter = collections.Counter()
_LOG_EVERY = 1 << 16

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _rows_gather_kernel(
        src,
        idx,
        keep,
        dst,
        s_src,
        n_src,
        ROW: tl.constexpr,
        BLOCK: tl.constexpr,
        MASKED: tl.constexpr,
    ):
        # dst[i] = src[idx[i]] (rows where keep[i] is False: zeros), as words.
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
        v = tl.load(src + j * s_src + offs, mask=m_src, other=0)
        tl.store(dst + i * ROW + offs, v, mask=m)

    @triton.jit
    def _rows_scatter_kernel(
        dst,
        idx,
        src,
        s_dst,
        s_src,
        n_dst,
        ROW: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # dst[idx[i]] = src[i], as words.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
        i = tl.program_id(1).to(tl.int64)
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < ROW
        j = tl.load(idx + i).to(tl.int64)
        j = tl.where(j < 0, j + n_dst, j)
        v = tl.load(src + i * s_src + offs, mask=m)
        tl.store(dst + j * s_dst + offs, v, mask=m)

    HAVE_KERNELS = True
except Exception:  # noqa: BLE001
    HAVE_KERNELS = False

_SUPPORTED: list = [None]


def supported() -> bool:
    """PDL launches are available (Hopper or newer) and the kernels import."""
    if _SUPPORTED[0] is None:
        ok = HAVE_KERNELS
        try:
            from vllm.platforms import current_platform

            ok = ok and bool(current_platform.is_arch_support_pdl())
        except Exception:  # noqa: BLE001
            ok = False
        _SUPPORTED[0] = ok
        logger.info(
            "GDP prefill PDL: %s (flag %s, A/B lever %s, verify %d)",
            "available" if ok else "unavailable",
            GDP_PDL,
            LEVER,
            VERIFY,
        )
    return _SUPPORTED[0]


_WANTED: list = [None]


def wanted() -> bool:
    """The lever can act in this process: the flag, the in-run A/B or verify."""
    if _WANTED[0] is None:
        from vllm.v1.worker.step_log import ab_levers

        _WANTED[0] = bool(GDP_PDL or VERIFY or LEVER in ab_levers())
    return _WANTED[0]


def on() -> bool:
    """The lever's state in the current step."""
    from vllm.v1.worker.step_log import ab_on

    return ab_on(LEVER, GDP_PDL) and supported()


def count(kind: str) -> None:
    STATS[kind] += 1
    n = STATS[kind]
    if n % _LOG_EVERY == 0 or (n < _LOG_EVERY and n & (n - 1) == 0):
        logger.info("GDP prefill PDL counters: %s", dict(STATS))


def _dense_rows(t: torch.Tensor) -> bool:
    return (
        t.dim() >= 2
        and t.element_size() == 4
        and t.size(0) > 0
        and t.stride(-1) == 1
        and t[0].is_contiguous()
    )


def _index_ok(idx: torch.Tensor, n: int) -> bool:
    return (
        idx.dim() == 1
        and idx.numel() == n
        and idx.dtype in (torch.int32, torch.int64)
        and idx.is_contiguous()
    )


def _block(row: int) -> tuple[int, int]:
    block = min(1024, triton.next_power_of_2(row))
    return block, triton.cdiv(row, block)


def _words(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int32)


def gather_rows(
    src: torch.Tensor, idx: torch.Tensor, keep: torch.Tensor | None = None
) -> torch.Tensor | None:
    """``src[idx]`` as a new contiguous tensor, with the rows where ``keep`` is
    False zeroed (``keep`` None: none), in one PDL launch; None (nothing
    launched) when the operands do not qualify."""
    n = idx.numel() if idx.dim() == 1 else 0
    if not (
        HAVE_KERNELS
        and n > 0
        and _dense_rows(src)
        and _index_ok(idx, n)
        and idx.device == src.device
        and (
            keep is None
            or (
                keep.dtype == torch.bool
                and keep.dim() == 1
                and keep.numel() == n
                and keep.is_contiguous()
            )
        )
    ):
        count("gather_declined")
        return None
    out = torch.empty((n, *src.shape[1:]), dtype=src.dtype, device=src.device)
    row = out[0].numel()
    block, nblk = _block(row)
    _rows_gather_kernel[(nblk, n)](
        _words(src),
        idx,
        idx if keep is None else keep,
        _words(out),
        src.stride(0),
        src.size(0),
        ROW=row,
        BLOCK=block,
        MASKED=keep is not None,
        num_warps=4,
        launch_pdl=True,
    )
    return out


def scatter_rows(dst: torch.Tensor, idx: torch.Tensor, src: torch.Tensor) -> bool:
    """``dst[idx] = src`` (same dtype and row shape; ``idx`` rows unique) in one
    PDL launch; False (nothing launched) when the operands do not qualify."""
    n = src.size(0) if src.dim() >= 2 else 0
    if not (
        HAVE_KERNELS
        and n > 0
        and src.dtype == dst.dtype
        and src.shape[1:] == dst.shape[1:]
        and _dense_rows(src)
        and _dense_rows(dst)
        and _index_ok(idx, n)
        and idx.device == dst.device == src.device
    ):
        count("scatter_declined")
        return False
    row = src[0].numel()
    block, nblk = _block(row)
    _rows_scatter_kernel[(nblk, n)](
        _words(dst),
        idx,
        _words(src),
        dst.stride(0),
        src.stride(0),
        dst.size(0),
        ROW=row,
        BLOCK=block,
        num_warps=4,
        launch_pdl=True,
    )
    return True


# ---------------------------------------------------------------------------
# The prefill branch with the lever, and its served verify.
# ---------------------------------------------------------------------------
_V: dict[str, Any] = {"calls": 0, "ok": 0, "bad": 0, "kinds": collections.Counter()}


def run_branch(mixer, attn_metadata, args: tuple, out: torch.Tensor | None):
    """``mixer._non_spec_branch(attn_metadata, *args, out=out)`` for a step with
    prefills, with the lever in this step's state (or both ways under verify)."""
    if (
        VERIFY
        and _V["calls"] < VERIFY
        and supported()
        and not torch.cuda.is_current_stream_capturing()
    ):
        return _verify(mixer, attn_metadata, args, out)
    pdl = on()
    count("calls_pdl" if pdl else "calls_off")
    return mixer._non_spec_branch(attn_metadata, *args, out=out, pdl=pdl)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().view(torch.uint8)


def _verify(mixer, attn_metadata, args: tuple, out: torch.Tensor | None):
    from vllm.models.nemotron_shortcut.nvidia import gdp as _gdp
    from vllm.models.nemotron_shortcut.nvidia import gdp_series as _series

    _vkq, _b, _a, _w, conv_state, ssm_state = args
    idx = attn_metadata.non_spec_state_indices_tensor
    ck = (
        attn_metadata.checkpoint
        if mixer._exports_checkpoints or _gdp.GDP_FORCE_SPLIT
        else None
    )
    rows = idx.to(torch.int64)
    if ck is not None:
        rows = torch.cat([rows, ck.state_indices.to(torch.int64)])
    rows = torch.where(rows < 0, rows + ssm_state.size(0), rows)
    rows = torch.unique(rows)
    split = (
        _gdp._gdp_checkpoint_split(ck, idx.device) if ck is not None else None
    )
    nrows = idx.numel()
    snap_ssm = ssm_state.index_select(0, rows)
    snap_conv = conv_state.index_select(0, rows)
    s0 = _series._COUNTS.get("series", 0)
    core_on = mixer._non_spec_branch(attn_metadata, *args, out=out, pdl=True)
    res_on = core_on.clone()
    ssm_on = ssm_state.index_select(0, rows)
    conv_on = conv_state.index_select(0, rows)
    if split is None:
        kind = "plain"
    elif _series._COUNTS.get("series", 0) > s0:
        kind = "series"
    elif split.tokens is not None and _gdp._GDP_SPLIT_GATHER:
        kind = "split2g"
    else:
        kind = "split2"
    kind = f"{kind}/N{min(nrows, 3)}"
    ssm_state.index_put_((rows,), snap_ssm)
    conv_state.index_put_((rows,), snap_conv)
    core_off = mixer._non_spec_branch(attn_metadata, *args, out=out, pdl=False)
    bad = [
        name
        for name, x, y in (
            ("core", res_on, core_off),
            ("ssm", ssm_on, ssm_state.index_select(0, rows)),
            ("conv", conv_on, conv_state.index_select(0, rows)),
        )
        if x.shape != y.shape or not torch.equal(_bits(x), _bits(y))
    ]
    _V["calls"] += 1
    _V["kinds"][kind] += 1
    if bad:
        _V["bad"] += 1
        logger.warning(
            "NM4 GDP PDL verify MISMATCH: layer %s kind %s tensors %s (call %d)",
            mixer.prefix,
            kind,
            bad,
            _V["calls"],
        )
    else:
        _V["ok"] += 1
    if _V["calls"] == VERIFY:
        logger.info(
            "NM4 GDP PDL verify DONE: calls %d, ok %d, mismatches %d, kinds %s",
            _V["calls"],
            _V["ok"],
            _V["bad"],
            dict(_V["kinds"]),
        )
    return core_off
