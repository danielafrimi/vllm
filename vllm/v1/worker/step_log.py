# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step log and in-run A/B alternation of engine steps (env-gated, off by default).

With VLLM_STEP_LOG_DIR and VLLM_AB_ALT unset, the worker hooks below return the
wrapped methods unchanged and `ab_on()` returns its default.

VLLM_STEP_LOG_DIR=<dir>
    The TP-rank-0 worker of each engine (VLLM_STEP_LOG_RANKS=all: every worker)
    appends one CSV row per executed step to
    <dir>/steplog-<host>-<pid>-dp<d>-pp<p>-tp<t>.csv (+ .meta.json). Rows are
    buffered and written about every 2 s. Columns:
      step            index of the executed (non-empty) step on this worker
      ts              wall clock at execute_model entry (s since the epoch)
      t_ms            monotonic ms since the log started (use it for intervals:
                      the step period is the next row's t_ms minus this one's)
      kind            decode | mixed (prefill and decode requests) | prefill
      reqs, tokens    scheduled requests and tokens
      prefill_reqs, prefill_tokens, decode_reqs, decode_tokens
                      the scheduler's split (IterationDetails)
      spec_tokens     scheduled draft tokens (speculative decoding)
      mix_idx         index of the step among prefill-carrying steps, else -1
      ab              A/B arm: 1 levers on, 0 off, empty if not alternated
      host_exec_ms    host wall time of Worker.execute_model
      host_sample_ms  host wall time of Worker.sample_tokens (empty if none)
      gap_ms          host time from the previous step's end to this start
      gpu_ms          CUDA-event interval on the worker's stream from
                      execute_model entry to sample_tokens exit (the GPU
                      timeline: includes idle gaps while the host launches)

VLLM_AB_ALT=<lever>[+<lever>...]
    In-run A/B. Code gated by `ab_on("<lever>", default)` runs with the lever
    on in every other alternated step and off in the others. Alternated steps:
    VLLM_AB_ALT_STEPS = mixed (prefill-carrying steps, the default) | decode |
    all. VLLM_AB_ALT_PHASE=1 swaps the arms (0: on in odd-numbered alternated
    steps). Outside alternated steps (other step kinds, warmup, CUDA graph
    capture, dummy batches) `ab_on` returns `default`. Every worker derives the
    arm from the same sequence of scheduler outputs, so TP ranks agree.
    Only for levers evaluated on the host at run time (eager code, custom ops,
    per-call kernel choices): a check inside a torch.compile'd region or a
    captured CUDA graph is fixed at warmup with `default`.
    Built-in positive controls, applied at the start of execute_model in the
    "on" steps:
      gpudelay<us>  (e.g. gpudelay2000) keeps the worker's CUDA stream busy for
                    that many microseconds (torch.cuda._sleep, calibrated once
                    per process; the calibration is logged). A known GPU cost:
                    gpu_ms and, where the step is GPU-bound, host_exec and the
                    step period grow by it. Checks the arm labels and that the
                    analysis recovers a known step-time cost.
      delay<us>     (e.g. delay2000) sleeps that long on the host. A host cost,
                    not necessarily a step-time cost: under async scheduling the
                    GPU can still be running the previous step when
                    execute_model starts, and host_exec is wall time, including
                    the waits on the GPU (syncs, a full launch queue) inside
                    execute_model, which shrink by the time slept. On the mixed
                    steps of NM4 TP4 C=128 the GPU had 30-90 ms of work queued
                    at entry, so a 2 ms sleep left host_exec, gpu_ms and the
                    step period unchanged. It measures host slack.
"""

from __future__ import annotations

import atexit
import json
import os
import socket
import time
from collections import deque
from collections.abc import Callable
from functools import wraps
from typing import Any

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_LOG_DIR: str | None = envs.VLLM_STEP_LOG_DIR
_LOG_ALL_RANKS: bool = envs.VLLM_STEP_LOG_RANKS == "all"
# Host time by call site per step (vllm/v1/worker/host_phases.py), written to
# <steplog csv>.phases.jsonl by the logging workers.
_PHASES: bool = bool(_LOG_DIR) and envs.VLLM_STEP_LOG_PHASES
_AB_LEVERS: frozenset[str] = frozenset(
    x.strip() for x in envs.VLLM_AB_ALT.replace(",", "+").split("+") if x.strip()
)
_AB_STEPS: str = envs.VLLM_AB_ALT_STEPS
_AB_PHASE: int = envs.VLLM_AB_ALT_PHASE
_AB_DELAY_S: float = max(
    (int(x[5:]) / 1e6 for x in _AB_LEVERS if x.startswith("delay") and x[5:].isdigit()),
    default=0.0,
)
_AB_GPU_DELAY_US: int = max(
    (int(x[8:]) for x in _AB_LEVERS if x.startswith("gpudelay") and x[8:].isdigit()),
    default=0,
)
# torch.cuda._sleep cycles per microsecond, measured at the first gpudelay.
_spin_cycles_per_us: float | None = None
# Callables run on the host at the end of every executed step, outside any CUDA graph capture (e.g. the periodic report of
# a debug check: ep_oneshot.py with VLLM_NM4_EPONE_CHECK_DIR). Only while the step hooks are installed (ENABLED).
_STEP_END: list[Callable[[], None]] = []

# True when either feature is on: only then are the worker hooks installed and
# does the scheduler fill SchedulerOutput.iteration_details for them.
ENABLED: bool = bool(_LOG_DIR or _AB_LEVERS)


def on_step_end(fn: Callable[[], None]) -> bool:
    """Run `fn` at the end of every executed step; False when the step hooks are off."""
    if ENABLED:
        _STEP_END.append(fn)
    return ENABLED

# NM4: with VLLM_NM4_MEM_STATS_S > 0, every logging rank logs its torch
# allocator stats (reserved vs allocated, alloc retries, OOMs) and device free
# memory at most that often, at the end of a step.
_MEM_STATS_S: float = float(os.environ.get("VLLM_NM4_MEM_STATS_S", "0") or 0)
_mem_next: float = 0.0


def _mem_stats() -> None:
    global _mem_next
    now = time.monotonic()
    if now < _mem_next:
        return
    _mem_next = now + _MEM_STATS_S
    try:
        import torch

        s = torch.cuda.memory_stats()
        free, total = torch.cuda.mem_get_info()
        mib = 1 << 20
        logger.info(
            "NM4 mem stats: reserved %d MiB (peak %d), allocated %d MiB (peak %d), "
            "inactive split %d MiB, segments %d, alloc retries %d, ooms %d, "
            "device free %d of %d MiB",
            s.get("reserved_bytes.all.current", 0) // mib,
            s.get("reserved_bytes.all.peak", 0) // mib,
            s.get("allocated_bytes.all.current", 0) // mib,
            s.get("allocated_bytes.all.peak", 0) // mib,
            s.get("inactive_split_bytes.all.current", 0) // mib,
            s.get("segment.all.current", 0),
            s.get("num_alloc_retries", 0),
            s.get("num_ooms", 0),
            free // mib,
            total // mib,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("NM4 mem stats failed: %s", e)

# A/B arm of the step being executed: True (on), False (off), None (the step
# is not alternated, or no step is running).
_ab_arm: bool | None = None

_COLUMNS = (
    "step,ts,t_ms,kind,reqs,tokens,prefill_reqs,prefill_tokens,decode_reqs,"
    "decode_tokens,spec_tokens,mix_idx,ab,host_exec_ms,host_sample_ms,gap_ms,gpu_ms"
)


def ab_on(lever: str, default: bool) -> bool:
    """State of an A/B lever in the current step.

    The step's arm if `lever` is listed in VLLM_AB_ALT and the step alternates,
    else `default` (also outside executed steps).
    """
    arm = _ab_arm
    if arm is None or lever not in _AB_LEVERS:
        return default
    return arm


def ab_levers() -> frozenset[str]:
    return _AB_LEVERS


def _split(scheduler_output: Any) -> tuple[int, int, int, int]:
    """(prefill_reqs, prefill_tokens, decode_reqs, decode_tokens) of a step."""
    details = getattr(scheduler_output, "iteration_details", None)
    if details is not None:
        return (
            details.num_prefill_requests,
            details.num_prefill_tokens,
            details.num_decode_requests,
            details.num_decode_tokens,
        )
    # Fallback without the scheduler's details: a request scheduling more than
    # 1 + its draft tokens is prefilling (misses 1-token prefill chunks).
    spec = scheduler_output.scheduled_spec_decode_tokens
    pr = pt = dr = dt = 0
    for req_id, n in scheduler_output.num_scheduled_tokens.items():
        if n > 1 + len(spec.get(req_id, ())):
            pr, pt = pr + 1, pt + n
        else:
            dr, dt = dr + 1, dt + n
    return pr, pt, dr, dt


class _StepLog:
    """CSV writer of one worker. Never waits for the GPU while serving."""

    def __init__(self, path: str, meta: dict[str, Any]) -> None:
        import torch

        self._torch = torch
        self._cuda = torch.cuda.is_available()
        self._path = path
        self._file = open(path, "a", buffering=1 << 16)  # noqa: SIM115
        self._file.write(_COLUMNS + "\n")
        self._lines: list[str] = []
        self._phase_file = (
            open(path[: -len(".csv")] + ".phases.jsonl", "a", buffering=1 << 16)  # noqa: SIM115
            if _PHASES
            else None
        )
        self._phase_lines: list[str] = []
        self._pending: deque[tuple[list[Any], Any, Any]] = deque()
        self._t0 = time.perf_counter()
        self._last_flush = self._t0
        with open(path[: -len(".csv")] + ".meta.json", "w") as f:
            json.dump({**meta, "start_ts": time.time(), "columns": _COLUMNS}, f)
        atexit.register(self.close)

    def event(self) -> Any:
        if not self._cuda:
            return None
        try:
            ev = self._torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        except RuntimeError:
            return None

    def add(self, row: list[Any], start: Any, end: Any) -> None:
        self._pending.append((row, start, end))
        self.drain(wait=False)

    def add_phases(self, step: Any, phases: dict[str, list[float]]) -> None:
        if self._phase_file is not None:
            self._phase_lines.append(
                json.dumps({"step": step, "ph": phases}, separators=(",", ":")) + "\n"
            )

    def drain(self, wait: bool) -> None:
        while self._pending:
            row, start, end = self._pending[0]
            gpu = ""
            if start is not None and end is not None:
                try:
                    if wait:
                        end.synchronize()
                    elif not end.query():
                        break
                    gpu = f"{start.elapsed_time(end):.3f}"
                except RuntimeError:
                    gpu = ""
            self._pending.popleft()
            row.append(gpu)
            self._lines.append(",".join(str(x) for x in row) + "\n")
        now = time.perf_counter()
        due = len(self._lines) >= 512 or now - self._last_flush > 2.0
        if self._lines and (wait or due):
            self._file.write("".join(self._lines))
            self._file.flush()
            self._lines.clear()
            self._last_flush = now
            if self._phase_file is not None and self._phase_lines:
                self._phase_file.write("".join(self._phase_lines))
                self._phase_file.flush()
                self._phase_lines.clear()

    def close(self) -> None:
        try:
            self.drain(wait=True)
            self._file.close()
            if self._phase_file is not None:
                self._phase_file.write("".join(self._phase_lines))
                self._phase_file.close()
        except Exception:  # noqa: BLE001 - never fail the shutdown
            pass


class _State:
    def __init__(self) -> None:
        self.steps = 0  # executed (non-empty) steps
        self.mixed = 0  # prefill-carrying steps
        self.alt = 0  # alternated steps
        self.log: _StepLog | None = None
        self.log_checked = False
        self.row: list[Any] | None = None  # the open step
        self.gap = ""
        self.start_ev: Any = None
        self.t_begin = 0.0
        self.t_exec_end = 0.0
        self.t_last_end: float | None = None
        self.phases_installed = False


_state = _State()


def _open_log(worker: Any) -> None:
    _state.log_checked = True
    if not _LOG_DIR:
        return
    dp = tp = pp = 0
    try:
        from vllm.distributed.parallel_state import get_pp_group, get_tp_group

        tp = get_tp_group().rank_in_group
        pp = get_pp_group().rank_in_group
        dp = worker.vllm_config.parallel_config.data_parallel_rank
    except Exception:  # noqa: BLE001 - outside a distributed run: rank 0
        pass
    if tp != 0 and not _LOG_ALL_RANKS:
        return
    os.makedirs(_LOG_DIR, exist_ok=True)
    host = socket.gethostname()
    name = f"steplog-{host}-{os.getpid()}-dp{dp}-pp{pp}-tp{tp}.csv"
    path = os.path.join(_LOG_DIR, name)
    meta = {
        "host": host,
        "pid": os.getpid(),
        "dp": dp,
        "pp": pp,
        "tp": tp,
        "ab_levers": sorted(_AB_LEVERS),
        "ab_steps": _AB_STEPS,
        "ab_phase": _AB_PHASE,
        "vllm_file": __file__,
    }
    _state.log = _StepLog(path, meta)
    logger.info("Step log: %s (A/B levers: %s)", path, sorted(_AB_LEVERS) or "none")


def _calibrate_spin(torch: Any) -> float:
    """Cycles per microsecond of torch.cuda._sleep (syncs the stream once)."""
    n = 1 << 22
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(n >> 4)  # first launch outside the timed interval
    start.record()
    torch.cuda._sleep(n)
    end.record()
    end.synchronize()
    rate = n / (start.elapsed_time(end) * 1e3)
    logger.info(
        "A/B gpudelay%d: torch.cuda._sleep runs %.1f cycles/us (%d cycles)",
        _AB_GPU_DELAY_US,
        rate,
        int(_AB_GPU_DELAY_US * rate),
    )
    return rate


def _gpu_spin(us: int) -> None:
    """Keep the current CUDA stream busy for about `us` microseconds."""
    global _spin_cycles_per_us
    import torch

    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return
    if _spin_cycles_per_us is None:
        _spin_cycles_per_us = _calibrate_spin(torch)
    torch.cuda._sleep(max(1, int(us * _spin_cycles_per_us)))


def _finish() -> None:
    """Close the open step: queue its row, reset the A/B arm."""
    global _ab_arm
    _ab_arm = None
    st = _state
    if st.row is None:
        return
    row, st.row = st.row, None
    now = time.perf_counter()
    st.t_last_end = now
    for fn in _STEP_END:
        fn()
    log = st.log
    if log is None:
        return
    exec_ms = (st.t_exec_end or now) - st.t_begin
    sample_ms = now - st.t_exec_end if st.t_exec_end else None
    row += [
        f"{exec_ms * 1e3:.3f}",
        "" if sample_ms is None else f"{sample_ms * 1e3:.3f}",
        st.gap,
    ]
    # gpu_ms is appended once the end event has completed
    log.add(row, st.start_ev, log.event())
    if _PHASES and row:
        from vllm.v1.worker import host_phases

        log.add_phases(row[0], host_phases.end())
    if _MEM_STATS_S > 0:
        _mem_stats()


def _begin(worker: Any, scheduler_output: Any) -> None:
    global _ab_arm
    st = _state
    if st.row is not None:  # the previous step had no sample_tokens call
        _finish()
    if scheduler_output.total_num_scheduled_tokens <= 0:
        _ab_arm = None
        return
    if not st.log_checked:
        _open_log(worker)
    pr, pt, dr, dt = _split(scheduler_output)
    has_prefill = pt > 0
    kind = ("mixed" if dr > 0 else "prefill") if has_prefill else "decode"
    mix_idx = st.mixed if has_prefill else -1
    st.mixed += has_prefill
    arm: bool | None = None
    if _AB_LEVERS and (
        _AB_STEPS == "all" or (_AB_STEPS == "mixed") == has_prefill
    ):
        arm = (st.alt + _AB_PHASE) % 2 == 1
        st.alt += 1
    _ab_arm = arm
    step = st.steps
    st.steps += 1
    now = time.perf_counter()
    if st.log is not None:
        drafts = scheduler_output.scheduled_spec_decode_tokens.values()
        spec = sum(len(v) for v in drafts)
        st.gap = "" if st.t_last_end is None else f"{(now - st.t_last_end) * 1e3:.3f}"
        st.row = [
            step,
            f"{time.time():.6f}",
            f"{(now - st.log._t0) * 1e3:.3f}",
            kind,
            len(scheduler_output.num_scheduled_tokens),
            scheduler_output.total_num_scheduled_tokens,
            pr,
            pt,
            dr,
            dt,
            spec,
            mix_idx,
            "" if arm is None else int(arm),
        ]
        st.start_ev = st.log.event()
    else:
        st.row = []  # A/B only: still track the step to reset the arm
    if _PHASES and st.log is not None:
        from vllm.v1.worker import host_phases

        runner = getattr(worker, "model_runner", None)
        if runner is not None:
            if not st.phases_installed:
                st.phases_installed = True
                logger.info("Step log phases: %s", host_phases.install(runner))
                st.log.add_phases(-1, {"meta": host_phases.host_meta()})  # type: ignore[dict-item]
            host_phases.begin()
    st.t_begin = now
    st.t_exec_end = 0.0
    if arm:
        # Positive controls, inside this step's host_exec and gpu_ms windows.
        if _AB_GPU_DELAY_US:
            _gpu_spin(_AB_GPU_DELAY_US)
        if _AB_DELAY_S:
            time.sleep(_AB_DELAY_S)


def _end_exec(output: Any) -> None:
    st = _state
    if st.row is None:
        return
    st.t_exec_end = time.perf_counter()
    if output is not None:  # finished without a sample_tokens call
        _finish()


def wrap_execute_model(fn: Callable) -> Callable:
    """Decorates Worker.execute_model (identity when the module is off)."""
    if not ENABLED:
        return fn

    @wraps(fn)
    def wrapper(self, scheduler_output, *args, **kwargs):
        _begin(self, scheduler_output)
        output = None
        try:
            output = fn(self, scheduler_output, *args, **kwargs)
            return output
        finally:
            _end_exec(output)

    return wrapper


def wrap_sample_tokens(fn: Callable) -> Callable:
    """Decorates Worker.sample_tokens (identity when the module is off)."""
    if not ENABLED:
        return fn

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        try:
            return fn(self, *args, **kwargs)
        finally:
            _finish()

    return wrapper
