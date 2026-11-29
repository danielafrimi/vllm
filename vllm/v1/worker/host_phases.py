# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host time of a step by call site (opt-in instrumentation, env-gated).

With VLLM_STEP_LOG_PHASES=1 (and the step log on, vllm/v1/worker/step_log.py)
each logging worker wraps, at its first executed step, the model runner's step
phases, the attention metadata builders, the piecewise CUDA graph replays and
the NM4 eager mixer ops (GDP, SDSA indexer select, SDSA attention) with
perf_counter timers, and times Python's garbage collections (gc.callbacks).
The step log then writes one JSON line per step to
<steplog csv>.phases.jsonl: {"step": n, "ph": {label: [ms, calls, max_ms]}}.
Times are inclusive wall times (a label's time contains its children's, e.g.
"fwd/piecewise" contains "op/gdp"); "sync/*" labels are host waits on the GPU
through torch.cuda's synchronize calls.

The wrappers are class-level and installed after compilation and CUDA graph
capture (at the first executed step), so no traced graph contains them; they
time only while a step is open (begin() .. end()). Off by default: nothing is
wrapped. instrumentation, not for upstream.
"""

from __future__ import annotations

import ctypes
import functools
import gc
import os
import resource
import time
from typing import Any

_ACC: dict[str, list[float]] = {}  # label -> [seconds, calls, max seconds]
_ON = [False]
_INSTALLED: list[str] = []
_GC_T0 = [0.0]
# Thread CPU time and context switches at begin(), and the CPU the step began on.
_RU0: list[Any] = [None, -1]
try:
    _sched_getcpu = ctypes.CDLL(None).sched_getcpu
except Exception:  # noqa: BLE001
    _sched_getcpu = None


def _getcpu() -> int:
    return int(_sched_getcpu()) if _sched_getcpu is not None else -1


def host_meta() -> dict[str, Any]:
    """Where this worker runs: its CPU affinity, the NUMA node of its GPU's PCI
    device and every NUMA node's CPU list (sysfs; no GPU work)."""
    meta: dict[str, Any] = {"pid": os.getpid()}
    try:
        aff = sorted(os.sched_getaffinity(0))
        meta["affinity_n"] = len(aff)
        meta["affinity_lo_hi"] = [aff[0], aff[-1]] if aff else []
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        dev = torch.cuda.current_device()
        bus = torch.cuda.get_device_properties(dev).pci_bus_id.lower()
        meta["gpu_pci"] = bus
        with open(f"/sys/bus/pci/devices/{bus}/numa_node") as f:
            meta["gpu_numa"] = int(f.read().strip())
    except Exception as e:  # noqa: BLE001
        meta["gpu_numa_err"] = repr(e)[:200]
    nodes = {}
    for n in range(64):
        try:
            with open(f"/sys/devices/system/node/node{n}/cpulist") as f:
                cpus = f.read().strip()
        except OSError:
            continue
        if cpus:
            nodes[n] = cpus
    meta["node_cpus"] = nodes
    meta["cpu_now"] = _getcpu()
    return meta


def _add(label: str, dt: float) -> None:
    e = _ACC.get(label)
    if e is None:
        _ACC[label] = [dt, 1.0, dt]
    else:
        e[0] += dt
        e[1] += 1.0
        if dt > e[2]:
            e[2] = dt


def _timed(label: str, fn: Any) -> Any:
    if getattr(fn, "_mh_timed", False):
        return fn

    @functools.wraps(fn)
    def w(*a, **k):
        if not _ON[0]:
            return fn(*a, **k)
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            _add(label, time.perf_counter() - t0)

    w._mh_timed = True  # type: ignore[attr-defined]
    return w


def _wrap(owner: Any, name: str, label: str) -> None:
    fn = getattr(owner, name, None)
    if fn is None or getattr(fn, "_mh_timed", False):
        return
    setattr(owner, name, _timed(label, fn))
    _INSTALLED.append(f"{getattr(owner, '__name__', owner)}.{name}")


def _gc_callback(phase: str, info: dict) -> None:
    if not _ON[0]:
        return
    if phase == "start":
        _GC_T0[0] = time.perf_counter()
    elif _GC_T0[0]:
        _add(f"gc/gen{info.get('generation', '?')}", time.perf_counter() - _GC_T0[0])
        _GC_T0[0] = 0.0


def install(runner: Any) -> list[str]:
    """Wrap the step's call sites (idempotent). Returns what was wrapped."""
    if _INSTALLED:
        return _INSTALLED
    rc = type(runner)
    for name, label in [
        ("finish_requests", "update/finish"),
        ("add_requests", "update/add"),
        ("update_requests", "update/cached"),
        ("gather_batch_req_state", "prep/gather"),
        ("prepare_inputs", "prep/inputs"),
        ("prepare_attn", "prep/attn"),
        ("sample", "sample/sample"),
        ("postprocess_sampled", "sample/post"),
    ]:
        _wrap(rc, name, label)
    ms = getattr(runner, "model_state", None)
    if ms is not None:
        for name, label in [
            ("prepare_attn", "plan/all"),
            ("preprocess_state", "prep/state"),
            ("prepare_inputs", "prep/model_inputs"),
        ]:
            _wrap(type(ms), name, label)
    cm = getattr(runner, "cudagraph_manager", None)
    if cm is not None:
        _wrap(type(cm), "run_pw_graph", "fwd/piecewise")
        _wrap(type(cm), "run_fullgraph", "fwd/full")
    spec = getattr(runner, "speculator", None)
    if spec is not None:
        _wrap(type(spec), "propose", "draft/propose")
    zeroer = getattr(runner, "kv_block_zeroer", None)
    if zeroer is not None:
        _wrap(type(zeroer), "zero_block_ids", "update/zero_blocks")
    seen = set()
    for groups in getattr(runner, "attn_groups", None) or []:
        for g in groups:
            for b in getattr(g, "metadata_builders", None) or []:
                c = type(b)
                if c not in seen:
                    seen.add(c)
                    _wrap(c, "build", f"plan/{c.__name__}")
    try:
        import vllm.v1.worker.gpu.model_runner as mr

        _wrap(mr, "copy_kv_cache_blocks_inplace", "update/block_copies")
    except Exception:  # noqa: BLE001
        pass
    try:
        from vllm.compilation.cuda_graph import CUDAGraphWrapper

        _wrap(CUDAGraphWrapper, "__call__", "fwd/pw_piece")
    except Exception:  # noqa: BLE001
        pass
    try:
        from vllm.models.nemotron_shortcut.nvidia.gdp import (
            NemotronShortcutGDPMixer as G,
        )

        _wrap(G, "_forward", "op/gdp")
        _wrap(G, "_spec_branch", "op/gdp/spec")
        _wrap(G, "_non_spec_branch", "op/gdp/nonspec")
        _wrap(G, "_split_prefill", "op/gdp/split")
    except Exception:  # noqa: BLE001
        pass
    try:
        from vllm.models.nemotron_shortcut.nvidia.sdsa.attention import SdsaAttention
        from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import SdsaPrefillPlan

        _wrap(SdsaAttention, "select", "op/sel")
        _wrap(SdsaPrefillPlan, "run", "op/sel/prefill")
    except Exception:  # noqa: BLE001
        pass
    try:
        from vllm.models.nemotron_shortcut.nvidia.sdsa.backend import SdsaAttentionImpl

        _wrap(SdsaAttentionImpl, "forward", "op/attn")
    except Exception:  # noqa: BLE001
        pass
    try:
        from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import SdsaPrefillPlan

        # Built per step and gather round by the indexer builder (TP and DCP).
        _wrap(SdsaPrefillPlan, "__init__", "plan/prefill_plan")
    except Exception:  # noqa: BLE001
        pass
    try:
        # DCP (sdsa/dcp.py) call sites, nested in the labels above: the builder's
        # DCP metadata and gather plans (plan/*), the indexer's prefill gather,
        # decode-row selection and its radix exchange (op/sel/*), the core's
        # prefill gather and decode rows (op/attn/*), and the collectives
        # (op/dcp/*: inside op/sel/dcp_keep or op/attn/dcp_decode). The
        # module-level functions are wrapped in the namespace that calls them.
        from vllm.models.nemotron_shortcut.nvidia.sdsa import attention as _sa
        from vllm.models.nemotron_shortcut.nvidia.sdsa import backend as _sb
        from vllm.models.nemotron_shortcut.nvidia.sdsa import dcp as _sd

        if hasattr(_sd, "SdsaDcpComm"):
            _wrap(_sb.SdsaIndexerMetadataBuilder, "_build_dcp", "plan/dcp/build")
            _wrap(_sb, "build_prefill_gather", "plan/dcp/gather_plan")
            _wrap(_sa, "gather_prefill_pages", "op/sel/dcp_gather")
            _wrap(_sa, "select_dcp", "op/sel/dcp_select")
            _wrap(_sd, "keep_global_top_k", "op/sel/dcp_keep")
            _wrap(_sb, "gather_prefill_pages", "op/attn/dcp_gather")
            _wrap(_sb.SdsaAttentionImpl, "_forward_dcp", "op/attn/dcp_decode")
            _wrap(_sd.SdsaDcpComm, "gather_query", "op/dcp/gather_query")
            _wrap(_sd.SdsaDcpComm, "combine", "op/dcp/combine")
            _wrap(_sd.SdsaDcpComm, "all_gather_rows", "op/dcp/ag_rows")
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        _wrap(torch.cuda.Event, "synchronize", "sync/event")
        _wrap(torch.cuda.Stream, "synchronize", "sync/stream")
        _wrap(torch.cuda, "synchronize", "sync/device")
    except Exception:  # noqa: BLE001
        pass
    gc.callbacks.append(_gc_callback)
    _INSTALLED.append("gc.callbacks")
    return _INSTALLED


def begin() -> None:
    _ACC.clear()
    _GC_T0[0] = 0.0
    _RU0[0] = resource.getrusage(resource.RUSAGE_THREAD)
    _RU0[1] = _getcpu()
    _ON[0] = True


def end() -> dict[str, list[float]]:
    """Close the step: {label: [ms, calls, max_ms]}."""
    _ON[0] = False
    out = {k: [round(v[0] * 1e3, 3), int(v[1]), round(v[2] * 1e3, 3)] for k, v in _ACC.items()}
    _ACC.clear()
    r0 = _RU0[0]
    if r0 is not None:
        r1 = resource.getrusage(resource.RUSAGE_THREAD)
        # [thread CPU ms (user + sys), voluntary / involuntary context switches,
        #  CPU at begin / end]
        out["_thr"] = [
            round((r1.ru_utime + r1.ru_stime - r0.ru_utime - r0.ru_stime) * 1e3, 3),
            r1.ru_nvcsw - r0.ru_nvcsw,
            r1.ru_nivcsw - r0.ru_nivcsw,
            _RU0[1],
            _getcpu(),
        ]
        _RU0[0] = None
    return out
