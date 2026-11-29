# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests of vllm/v1/worker/step_log.py (step log + in-run A/B).

Runs under pytest or as a script: python tests/v1/worker/test_step_log.py
"""

import csv
import importlib
import os
import sys
import tempfile
import time
from types import SimpleNamespace

from vllm.v1.core.sched.output import IterationDetails

_VARS = (
    "VLLM_STEP_LOG_DIR",
    "VLLM_STEP_LOG_RANKS",
    "VLLM_AB_ALT",
    "VLLM_AB_ALT_STEPS",
    "VLLM_AB_ALT_PHASE",
)


def _load(**env):
    """step_log reloaded under the given environment (read at import)."""
    for k in _VARS:
        os.environ.pop(k, None)
    os.environ.update({k: str(v) for k, v in env.items()})
    import vllm.v1.worker.step_log as step_log

    return importlib.reload(step_log)


def _so(pr=0, pt=0, dr=0, dt=0, spec=0, details=True):
    """A scheduler output with the fields step_log reads."""
    reqs = {f"p{i}": pt // pr for i in range(pr)}
    reqs.update({f"d{i}": dt // dr for i in range(dr)})
    drafts = {f"d{i}": [0] * spec for i in range(dr)} if spec else {}
    d = None
    if details:
        d = IterationDetails(
            num_prefill_requests=pr,
            num_prefill_tokens=pt,
            num_decode_requests=dr,
            num_decode_tokens=dt,
        )
    return SimpleNamespace(
        total_num_scheduled_tokens=sum(reqs.values()),
        num_scheduled_tokens=reqs,
        scheduled_spec_decode_tokens=drafts,
        iteration_details=d,
    )


def _worker(step_log, seen):
    """A Worker stand-in whose methods are wrapped like Worker's."""
    parallel_config = SimpleNamespace(data_parallel_rank=0)

    class W:
        vllm_config = SimpleNamespace(parallel_config=parallel_config)

        @step_log.wrap_execute_model
        def execute_model(self, so, return_output=False):
            seen.append((step_log.ab_on("foo", None), step_log.ab_on("bar", "d")))
            return "output" if return_output else None

        @step_log.wrap_sample_tokens
        def sample_tokens(self, grammar=None):
            seen[-1] += (step_log.ab_on("foo", None),)
            return "sampled"

    return W()


def _run(w, so, return_output=False):
    w.execute_model(so, return_output=return_output)
    if not return_output and so.total_num_scheduled_tokens > 0:
        w.sample_tokens(None)


def _rows(step_log):
    step_log._state.log.close()
    with open(step_log._state.log._path) as f:
        return list(csv.DictReader(f))


def _spy_sleep(step_log):
    """Record (step index, seconds) of every host sleep step_log makes."""
    slept = []

    def sleep(s):
        slept.append((step_log._state.steps - 1, s))
        time.sleep(s)

    step_log.time = SimpleNamespace(
        perf_counter=time.perf_counter, time=time.time, sleep=sleep
    )
    return slept


class _Gpu:
    """A CUDA stream simulated in wall-clock time: work runs in issue order."""

    def __init__(self):
        self.free_at = time.perf_counter()  # when the queued work is done

    def enqueue(self, ms):
        self.free_at = max(self.free_at, time.perf_counter()) + ms / 1e3

    def wait_until(self, t):
        time.sleep(max(0.0, t - time.perf_counter()))


def _paced_worker(step_log, gpu, forward_ms=40, sample_ms=5, queue_ms=25):
    """Worker of a GPU-bound engine under async scheduling, like the NM4 mixed
    steps at TP4 C=128: execute_model enqueues the forward, then blocks
    until the GPU is within queue_ms of the end of its work (launches into a
    full launch queue, or a sync), so at the next execute_model the GPU still
    has queue_ms + sample_ms of work queued."""
    parallel_config = SimpleNamespace(data_parallel_rank=0)

    class W:
        vllm_config = SimpleNamespace(parallel_config=parallel_config)

        @step_log.wrap_execute_model
        def execute_model(self, so, **kwargs):
            gpu.enqueue(forward_ms)
            gpu.wait_until(gpu.free_at - queue_ms / 1e3)

        @step_log.wrap_sample_tokens
        def sample_tokens(self, grammar=None):
            gpu.enqueue(sample_ms)
            return "sampled"

    return W()


# 2 decode steps (the GPU lead builds up), then 10 alternated mixed steps
_PACED_STEPS = [_so(dr=4, dt=24)] * 2 + [_so(pr=1, pt=500, dr=4, dt=24)] * 10


def _on_off(rows, col):
    """Mean of `col` over the on and the off rows (steady state)."""
    on = [float(r[col]) for r in rows if r["ab"] == "1"]
    off = [float(r[col]) for r in rows if r["ab"] == "0"]
    return sum(on) / len(on), sum(off) / len(off)


def _with_period(rows):
    """Rows but the last, each with its step period dt (ms)."""
    for a, b in zip(rows, rows[1:]):
        a["dt"] = float(b["t_ms"]) - float(a["t_ms"])
    return rows[:-1]


def test_off_is_identity():
    step_log = _load()
    assert not step_log.ENABLED

    def f(self, so):
        return 1

    assert step_log.wrap_execute_model(f) is f
    assert step_log.wrap_sample_tokens(f) is f
    assert step_log.ab_on("foo", True) is True
    assert step_log.ab_on("foo", False) is False


def test_alternation_and_log(tmp_path=None):
    d = tmp_path or tempfile.mkdtemp()
    step_log = _load(VLLM_STEP_LOG_DIR=d, VLLM_AB_ALT="foo+delay0")
    assert step_log.ENABLED and step_log.ab_levers() == {"foo", "delay0"}
    seen = []
    w = _worker(step_log, seen)
    steps = [
        _so(dr=4, dt=24, spec=5),  # decode
        _so(pr=1, pt=2000, dr=4, dt=24, spec=5),  # mixed: alternated 0 -> off
        _so(dr=4, dt=24, spec=5),  # decode
        _so(pr=2, pt=4000, dr=3, dt=18, spec=5),  # mixed: 1 -> on
        _so(pr=1, pt=100, dr=4, dt=24, spec=5),  # mixed: 2 -> off
        _so(pr=1, pt=8192),  # prefill only: 3 -> on
        _so(),  # empty step: no row, no arm
        _so(dr=1, dt=6, spec=5),  # decode
        _so(pr=1, pt=512, dr=4, dt=24, spec=5),  # mixed: 4 -> off
    ]
    for so in steps:
        _run(w, so)
    assert step_log.ab_on("foo", "outside") == "outside"  # no step running
    # per step: foo and bar in execute_model, foo in sample_tokens
    assert seen == [
        (None, "d", None),
        (False, "d", False),
        (None, "d", None),
        (True, "d", True),
        (False, "d", False),
        (True, "d", True),
        (None, "d"),  # empty step: the engine never samples it
        (None, "d", None),
        (False, "d", False),
    ]
    rows = _rows(step_log)
    kinds = ["decode", "mixed", "decode", "mixed", "mixed", "prefill", "decode"]
    assert [r["kind"] for r in rows] == kinds + ["mixed"]
    assert [r["mix_idx"] for r in rows] == ["-1", "0", "-1", "1", "2", "3", "-1", "4"]
    assert [r["ab"] for r in rows] == ["", "0", "", "1", "0", "1", "", "0"]
    assert [r["step"] for r in rows] == [str(i) for i in range(8)]
    keys = ("reqs", "tokens", "prefill_reqs", "prefill_tokens", "decode_reqs")
    assert [rows[3][k] for k in keys + ("decode_tokens", "spec_tokens")] == [
        "5", "4018", "2", "4000", "3", "18", "15"
    ]
    assert all(float(r["host_exec_ms"]) >= 0 for r in rows)
    assert all(float(r["host_sample_ms"]) >= 0 for r in rows)
    assert rows[0]["gap_ms"] == ""
    assert all(float(r["gap_ms"]) >= 0 for r in rows[1:])
    assert all(float(b["t_ms"]) >= float(a["t_ms"]) for a, b in zip(rows, rows[1:]))
    meta = step_log._state.log._path[: -len(".csv")] + ".meta.json"
    assert os.path.exists(meta)


def test_phase_steps_and_fallback(tmp_path=None):
    # decode steps alternate, arms swapped, no scheduler details (fallback split)
    d = tmp_path or tempfile.mkdtemp()
    step_log = _load(
        VLLM_STEP_LOG_DIR=d,
        VLLM_AB_ALT="foo",
        VLLM_AB_ALT_STEPS="decode",
        VLLM_AB_ALT_PHASE=1,
    )
    seen = []
    w = _worker(step_log, seen)
    decode = _so(dr=2, dt=12, spec=5, details=False)
    mixed = _so(pr=1, pt=300, dr=2, dt=12, spec=5, details=False)
    for so in (decode, mixed, decode, decode):
        _run(w, so)
    assert [s[0] for s in seen] == [True, None, False, True]
    rows = _rows(step_log)
    assert [r["kind"] for r in rows] == ["decode", "mixed", "decode", "decode"]
    assert (rows[1]["prefill_tokens"], rows[1]["decode_tokens"]) == ("300", "12")
    assert [r["ab"] for r in rows] == ["1", "", "0", "1"]


def test_output_without_sample_and_ab_only():
    # A/B without a log; a step whose execute_model returns its output
    # (no sample_tokens call) closes at once
    step_log = _load(VLLM_AB_ALT="foo")
    seen = []
    w = _worker(step_log, seen)
    _run(w, _so(pr=1, pt=64, dr=1, dt=6), return_output=True)
    assert step_log.ab_on("foo", "x") == "x"  # arm reset after the step
    _run(w, _so(pr=1, pt=64, dr=1, dt=6))
    assert [s[0] for s in seen] == [False, True]
    assert step_log._state.log is None


def test_delay_lands_in_host_exec_of_labeled_step(tmp_path=None):
    # Host-bound worker: the sleep runs in exactly the steps labeled ab=1 and
    # inside their host_exec.
    d = tmp_path or tempfile.mkdtemp()
    step_log = _load(VLLM_STEP_LOG_DIR=d, VLLM_AB_ALT="delay20000")
    slept = _spy_sleep(step_log)
    w = _worker(step_log, [])
    for so in [_so(dr=4, dt=24)] + [_so(pr=1, pt=500, dr=4, dt=24)] * 6:
        _run(w, so)
    rows = _rows(step_log)
    on = [r["step"] for r in rows if r["ab"] == "1"]
    assert on == ["2", "4", "6"]
    assert [(str(i), s) for i, s in slept] == [(s, 0.02) for s in on]
    for r in rows:
        if r["ab"] == "1":
            assert float(r["host_exec_ms"]) >= 19.5, r
        else:
            assert float(r["host_exec_ms"]) < 10.0, r


def test_host_delay_hidden_when_gpu_bound(tmp_path=None):
    # [internal]: with the GPU still busy with the previous step at execute_model
    # entry, the sleep shortens the wait on the GPU inside execute_model by as
    # much: it runs in every on step, yet host_exec and the period don't move.
    d = tmp_path or tempfile.mkdtemp()
    step_log = _load(VLLM_STEP_LOG_DIR=d, VLLM_AB_ALT="delay15000")
    slept = _spy_sleep(step_log)
    w = _paced_worker(step_log, _Gpu())
    for so in _PACED_STEPS:
        _run(w, so)
    all_rows = _rows(step_log)
    assert [str(i) for i, _ in slept] == [r["step"] for r in all_rows if r["ab"] == "1"]
    rows = _with_period(all_rows)
    on, off = _on_off(rows, "host_exec_ms")
    assert abs(on - off) < 5.0, (on, off)
    on, off = _on_off(rows, "dt")
    assert abs(on - off) < 5.0, (on, off)


def test_gpu_delay_visible_when_gpu_bound(tmp_path=None):
    # The GPU-side control lands on the bottleneck: host_exec (which waits on
    # the GPU) and the step period of the on steps grow by it.
    d = tmp_path or tempfile.mkdtemp()
    step_log = _load(VLLM_STEP_LOG_DIR=d, VLLM_AB_ALT="gpudelay15000")
    assert step_log._AB_GPU_DELAY_US == 15000 and step_log._AB_DELAY_S == 0
    gpu, spun = _Gpu(), []

    def spin(us):
        spun.append((step_log._state.steps - 1, us))
        gpu.enqueue(us / 1e3)

    step_log._gpu_spin = spin
    w = _paced_worker(step_log, gpu)
    for so in _PACED_STEPS:
        _run(w, so)
    all_rows = _rows(step_log)
    on_steps = [r["step"] for r in all_rows if r["ab"] == "1"]
    assert [(str(i), us) for i, us in spun] == [(s, 15000) for s in on_steps]
    rows = _with_period(all_rows)
    on, off = _on_off(rows, "host_exec_ms")
    assert 10.0 < on - off < 20.0, (on, off)
    on, off = _on_off(rows, "dt")
    assert 10.0 < on - off < 20.0, (on, off)


def test_gpu_spin_calibration():
    # _gpu_spin: calibrated once, then cycles = us x rate; nothing while a CUDA
    # graph is being captured or without CUDA.
    step_log = _load(VLLM_AB_ALT="gpudelay2000")
    calls, capturing = [], [False]

    class Event:
        def __init__(self, enable_timing=False):
            pass

        def record(self):
            calls.append("record")

        def synchronize(self):
            calls.append("sync")

        def elapsed_time(self, end):
            return 2.0  # ms for the timed _sleep(1 << 22)

    cuda = SimpleNamespace(
        is_available=lambda: True,
        is_current_stream_capturing=lambda: capturing[0],
        Event=Event,
        _sleep=lambda n: calls.append(n),
    )
    real = sys.modules.get("torch")
    sys.modules["torch"] = SimpleNamespace(cuda=cuda)
    try:
        step_log._gpu_spin(2000)
        rate = (1 << 22) / 2000.0  # cycles per us
        assert calls == [1 << 18, "record", 1 << 22, "record", "sync", int(2000 * rate)]
        calls.clear()
        step_log._gpu_spin(2000)  # no second calibration
        assert calls == [int(2000 * rate)]
        calls.clear()
        capturing[0] = True
        step_log._gpu_spin(2000)
        cuda.is_available = lambda: False
        capturing[0] = False
        step_log._gpu_spin(2000)
        assert calls == []
    finally:
        if real is None:
            del sys.modules["torch"]
        else:
            sys.modules["torch"] = real


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    for k in _VARS:
        os.environ.pop(k, None)
    sys.exit(0)
