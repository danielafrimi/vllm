# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed-step branch fork for the GDP mixer (VLLM_NM4_MIXFORK, default off).

Between the in_proj split and the gated-norm join, a mixed step's GDP mixer has two
independent branches: the speculative-decode verify (conv update + MTP recurrence on the
decode rows) and the prefill chunk scan (conv + FROST on the prefill rows). They read and
write disjoint rows of the inputs and of the output, and disjoint state slots. Today they
run one after the other. With ``VLLM_NM4_MIXFORK=gdp`` they run concurrently: one branch
on a side stream that first waits for the compute stream (fork), and the compute stream
waits for the side before anything reads the output (join). The kernels, their arguments
and their arithmetic are unchanged; only the issue order across two streams changes. The
MoE and every merged GEMM and collective stay one call over all rows, so the prefill rows
keep sharing the decode rows' expert-weight pass.

Environment:
  VLLM_NM4_MIXFORK        "" (off) or "gdp".
  VLLM_NM4_MIXFORK_SIDE   "prefill" (default): the prefill branch, the longer chain, runs on
                          a high-priority side stream so its blocks dispatch first and the
                          verify fills the idle SMs; "decode": the verify on the side stream.
  VLLM_NM4_MIXFORK_PRIO   side stream priority (default -1 for "prefill", 0 for "decode";
                          lower is higher; the compute stream is at the lowest, 0).
  VLLM_NM4_MIXFORK_LATE   "1": late fork. The decode branch's conv update runs on the
                          compute stream before the fork (run_pair's head_fn), so it no
                          longer shares the GPU with the prefill branch's front end; the
                          rest of the verify and the prefill branch then run concurrently
                          as before. Same kernels, arguments, rows and state slots; only the
                          issue order changes. Read once at import, which logs one
                          startup line; it acts inside the GDP op only (no traced code
                          changes).
  VLLM_NM4_MIXFORK_CHECK  "1": check every forked call bitwise against today's serial order
                          on the same inputs and state slots (test only: about 3x the GDP
                          time); counts print as ``[mixfork-check]`` lines per rank, at exit
                          and after eager checked calls 1, 2, 4, ... and every 1,024th (served
                          workers may not run atexit); each process's last line is its total.
  VLLM_NM4_MIXFORK_FUZZ   with CHECK: a random GPU sleep of up to this many cycles on one
                          randomly chosen branch before its work (race fuzz).
  VLLM_NM4_MIXFORK_CHECK_AA  with CHECK: every n-th checked call (default 4; 0 = none) is an
                          A/A control: the serial order twice under the same protocol, so the
                          bitwise bar is also run on today's path (counted as aa_calls / aa_bad).
  VLLM_AB_ALT=mixfork     in-run A/B (vllm/v1/worker/step_log.py): in served steps the fork
                          is on in every other alternated (mixed) step and off in the others;
                          elsewhere (graph capture, warmup, the forward bench) it follows
                          VLLM_NM4_MIXFORK. The GDP op runs eagerly in served mixed steps, so
                          the step's arm decides there.
"""

import atexit
import functools
import os
import random
from collections.abc import Callable

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

GDP = "gdp" in os.environ.get("VLLM_NM4_MIXFORK", "").split(",")
SIDE = os.environ.get("VLLM_NM4_MIXFORK_SIDE", "prefill")
if SIDE not in ("prefill", "decode"):
    raise ValueError(f"VLLM_NM4_MIXFORK_SIDE must be prefill or decode, not {SIDE!r}")
PRIO = int(os.environ.get("VLLM_NM4_MIXFORK_PRIO", "-1" if SIDE == "prefill" else "0"))
LATE = os.environ.get("VLLM_NM4_MIXFORK_LATE", "0") == "1"
if LATE:
    logger.info(
        "Late GDP fork on (VLLM_NM4_MIXFORK_LATE=1): a mixed step that forks the GDP "
        "mixer runs the decode rows' conv update before the fork"
    )
CHECK = GDP and os.environ.get("VLLM_NM4_MIXFORK_CHECK", "0") == "1"
FUZZ = int(os.environ.get("VLLM_NM4_MIXFORK_FUZZ", "0")) if CHECK else 0
AA = int(os.environ.get("VLLM_NM4_MIXFORK_CHECK_AA", "4") or "0") if CHECK else 0
LEVER = "mixfork"
_AB: list = [None]  # step_log.ab_on when VLLM_AB_ALT lists LEVER, else False


def on() -> bool:
    """The fork's state in the current step: VLLM_NM4_MIXFORK=gdp, or the step's arm
    when the in-run A/B alternates the lever (VLLM_AB_ALT=mixfork)."""
    ab = _AB[0]
    if ab is None:
        from vllm.v1.worker import step_log

        ab = _AB[0] = step_log.ab_on if LEVER in step_log.ab_levers() else False
    return ab(LEVER, GDP) if ab else GDP


_streams: dict[torch.device, torch.cuda.Stream] = {}
# device -> (fork, join) events, reused by every call: each record precedes its wait
# within one call, and a wait binds the record made before it (CUDA semantics, eager
# and in stream capture), so reuse only saves the host two event creations per call.
_events: dict[torch.device, tuple[torch.cuda.Event, torch.cuda.Event]] = {}
# Whether the last run_pair call ran a head before its fork (read by checked()).
_late_last = [False]


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    stream = _streams.get(device)
    if stream is None:
        stream = _streams[device] = torch.cuda.Stream(device=device, priority=PRIO)
        logger.info_once(
            "GDP mixed-step fork (VLLM_NM4_MIXFORK=gdp): the %s branch on a side stream "
            "(priority %d)",
            SIDE,
            stream.priority,
        )
    return stream


def run_pair(
    decode_fn: Callable[[], object],
    prefill_fn: Callable[[], object],
    device: torch.device,
    fuzz: tuple[str, int] | None = None,
    timing: list | None = None,
    head_fn: Callable[[], object] | None = None,
) -> tuple[object, object]:
    """Run the decode and the prefill branch concurrently; return (decode, prefill).

    Every tensor either branch reads was made before the fork and stays referenced by
    the caller until after the join, and the side stream does nothing that is not
    behind a fork, so no allocator block changes hands between the streams while in use.
    Works eagerly and inside a CUDA graph capture (fork and join become graph edges).

    head_fn (late fork): the head of the decode branch, run on the compute stream
    before the fork; its result is passed to decode_fn as its argument (decode_fn
    takes none without a head). The head's outputs are made before the fork and stay
    referenced through decode_fn until after the join.
    """
    main = torch.cuda.current_stream(device)
    _late_last[0] = head_fn is not None
    if head_fn is not None:
        logger.info_once(
            "GDP mixed-step fork, late (VLLM_NM4_MIXFORK_LATE=1): the decode branch's "
            "conv update runs before the fork"
        )
        head_out = head_fn()
        decode_fn = functools.partial(decode_fn, head_out)
    side = _side_stream(device)
    events = _events.get(device)
    if events is None:
        events = _events[device] = (torch.cuda.Event(), torch.cuda.Event())
    fork, join = events
    # timing (the CHECK stage's completion order, eager only): extra timing events
    # beside the same fork / join events, so checked calls sync exactly as served ones.
    marks = (
        [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        if timing is not None
        else None
    )
    fork.record(main)
    if marks is not None:
        marks[0].record(main)
    side.wait_event(fork)
    side_fn, main_fn = (prefill_fn, decode_fn) if SIDE == "prefill" else (decode_fn, prefill_fn)
    with torch.cuda.stream(side):
        if fuzz is not None and fuzz[0] == "side":
            torch.cuda._sleep(fuzz[1])
        side_out = side_fn()
        join.record(side)
        if marks is not None:
            marks[1].record(side)
    if fuzz is not None and fuzz[0] == "main":
        torch.cuda._sleep(fuzz[1])
    main_out = main_fn()
    if marks is not None:
        marks[2].record(main)
        timing.extend(marks)
    main.wait_event(join)
    return (main_out, side_out) if SIDE == "prefill" else (side_out, main_out)


# ---------------------------------------------------------------- U-stage check (test only)
_counts: dict[torch.device, torch.Tensor] = {}
_host = {"side_last": 0, "main_last": 0, "eager": 0, "fuzz_side": 0, "fuzz_main": 0, "calls": 0}
_NAMES = (
    "eager_calls",
    "graph_calls",
    "bad_core",
    "bad_conv",
    "bad_ssm",
    "slots",
    "aa_calls",
    "aa_bad",
    "late_calls",
)


def _report() -> None:
    for device, c in _counts.items():
        try:
            torch.cuda.synchronize(device)
            v = dict(zip(_NAMES, c.tolist()))
        except Exception as e:  # noqa: BLE001
            v = {"error": repr(e)[:200]}
        print(
            f"[mixfork-check] rank_device {device} pid {os.getpid()} side {SIDE} "
            f"prio {PRIO} fuzz {FUZZ} late {int(LATE)} {v} "
            f"order {dict(_host)}",
            flush=True,
        )


def _count(device: torch.device) -> torch.Tensor:
    c = _counts.get(device)
    if c is None:
        c = _counts[device] = torch.zeros(len(_NAMES), dtype=torch.int64, device=device)
        if len(_counts) == 1:
            atexit.register(_report)
    return c


def clone_views(tensors: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
    """Copies with the same sizes, strides and storage offsets on fresh copies of their
    storages; tensors that share a storage share the copy, so their relative layout (and
    alignment) is kept and every code path sees the same views."""
    copies: dict[int, torch.UntypedStorage] = {}
    out = []
    for t in tensors:
        storage = t.untyped_storage()
        key = storage.data_ptr()
        copy = copies.get(key)
        if copy is None:
            src = torch.empty(0, dtype=torch.uint8, device=t.device).set_(storage)
            copy = copies[key] = src.clone().untyped_storage()
        view = torch.empty(0, dtype=t.dtype, device=t.device)
        view.set_(copy, t.storage_offset(), t.size(), t.stride())
        out.append(view)
    return out


def state_slots(metadata) -> torch.Tensor:
    """Every state slot the two branches may read or write: the spec windows, the
    prefill rows' slots and the checkpoint slots (-1 / padding clamp to the null slot)."""
    parts = []
    for t in (
        metadata.spec_state_indices_tensor,
        metadata.non_spec_state_indices_tensor,
        getattr(getattr(metadata, "checkpoint", None), "state_indices", None),
    ):
        if t is not None:
            parts.append(t.reshape(-1).long())
    return torch.cat(parts).clamp_(min=0)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view({1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def _ne(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.ne(_bits(x), _bits(y)).sum()


def checked(
    forward: Callable[..., None],
    metadata,
    mixed_vkq: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_out: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
) -> None:
    """Today's serial order on copies of the inputs, then the state slots restored, then
    the fork on the real tensors; output rows and state slots compared bit for bit on
    the GPU (graph-safe: no host sync while capturing). Every AA-th call runs the serial
    order in place of the fork (A/A control: the bar on today's path). late_calls counts
    the forked calls that ran the late fork's head (VLLM_NM4_MIXFORK_LATE)."""
    device = core_out.device
    count = _count(device)
    capturing = torch.cuda.is_current_stream_capturing()
    _host["calls"] += 1
    aa = AA > 0 and _host["calls"] % AA == 0
    idx = state_slots(metadata)
    saved_conv, saved_ssm = conv_state[idx], ssm_state[idx]
    ref_vkq, ref_b, ref_a = clone_views((mixed_vkq, b, a))
    (ref_out,) = clone_views((core_out,))
    forward(ref_vkq, ref_b, ref_a, ref_out, _fork=False)
    ref_conv, ref_ssm = conv_state[idx], ssm_state[idx]
    conv_state[idx] = saved_conv
    ssm_state[idx] = saved_ssm
    if aa:
        forward(mixed_vkq, b, a, core_out, _fork=False)
        n = metadata.num_actual_tokens
        count[6] += 1
        count[7] += (
            _ne(core_out[:n], ref_out[:n])
            + _ne(conv_state[idx], ref_conv)
            + _ne(ssm_state[idx], ref_ssm)
        )
        return
    fuzz = None
    if FUZZ > 0:
        fuzz = (random.choice(("side", "main")), random.randint(0, FUZZ))
        _host["fuzz_" + fuzz[0]] += 1
    timing: list | None = None if capturing else []
    _late_last[0] = False
    forward(mixed_vkq, b, a, core_out, _fork=True, _fuzz=fuzz, _timing=timing)
    n = metadata.num_actual_tokens
    count[0 if not capturing else 1] += 1
    if _late_last[0]:
        count[8] += 1
    count[2] += _ne(core_out[:n], ref_out[:n])
    count[3] += _ne(conv_state[idx], ref_conv)
    count[4] += _ne(ssm_state[idx], ref_ssm)
    count[5] += idx.numel()
    if timing:
        fork, side_end, main_end = timing
        torch.cuda.synchronize(device)
        side_ms, main_ms = fork.elapsed_time(side_end), fork.elapsed_time(main_end)
        _host["side_last" if side_ms > main_ms else "main_last"] += 1
        _host["eager"] += 1
        n = _host["eager"]
        if n & (n - 1) == 0 or n % 1024 == 0:
            _report()
