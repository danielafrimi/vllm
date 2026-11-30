# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MoE side chain under the eager mixer (VLLM_NM4_SIDECHAIN_EAGER, default off).

A shortcut-MoE block routes its input on a side stream while the mixer runs: the
latent down-projection, the routing kernels and the expert-parallel dispatch (the
staged runner's "side chain"). Inside one full CUDA graph (decode-only steps) that
chain overlaps the whole mixer. In piecewise graphs (mixed steps) the mixer's GDP or
indexer op runs eagerly between two graph pieces, and a piece must join every stream
it forks before it ends, so the chain is joined before that op and runs alone.

With the flag on, a piecewise capture leaves the chain out of the piece. The mixer's
first eager op captures it once per batch size as a graph of its own on the runner's
side stream (the same graph pool), and replays it there at every later step: the side
stream first waits for the compute stream (the piece that wrote the routing inputs is
done) and the compute stream waits for the side stream when the op ends (before the
next piece, whose experts read the dispatch). The same kernels on the same inputs
write the same bytes; only the stream order changes. Eager forwards and full graphs
keep today's path, and a chain that no eager op takes runs in the next piece.

Environment:
  VLLM_NM4_SIDECHAIN_EAGER    "1": on.
  VLLM_NM4_SIDECHAIN_FUZZ_US  test only: before every replay, random GPU sleeps of 0 to
                              this many microseconds on the side stream, the compute
                              stream, or both (ordering and deadlock fuzz).
  VLLM_NM4_SIDECHAIN_STATS_S  test only: log the counters at most every this many
                              seconds from the eager op (0 = never).
"""

from __future__ import annotations

import os
import random
import re
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ON: bool = os.environ.get("VLLM_NM4_SIDECHAIN_EAGER", "0") == "1"
FUZZ_US: float = float(os.environ.get("VLLM_NM4_SIDECHAIN_FUZZ_US", "0") or 0) if ON else 0.0
STATS_S: float = float(os.environ.get("VLLM_NM4_SIDECHAIN_STATS_S", "0") or 0) if ON else 0.0

if ON:
    import vllm.envs as _envs

    if getattr(_envs, "VLLM_USE_BREAKABLE_CUDAGRAPH", False):
        logger.warning(
            "VLLM_NM4_SIDECHAIN_EAGER ignored: the breakable CUDA graph capture "
            "has its own eager breaks"
        )
        ON = False
        FUZZ_US = STATS_S = 0.0

# Counters (host side; the unit test reads them in process).
STATS: dict[str, float] = {
    "armed": 0,  # chains a piece capture left for the eager op
    "captured": 0,  # side graphs captured (one per block and batch size)
    "replayed": 0,  # side graph replays under an eager op
    "inline": 0,  # armed chains no eager op took (run in the next piece)
    "fuzz_side": 0,
    "fuzz_main": 0,
    "fuzz_us": 0.0,  # total requested sleep
}

_BLOCK = re.compile(r"^(.*?(?:^|\.)layers\.\d+\.)")


def block_prefix(name: str) -> str | None:
    """The block part of a layer name ("model.layers.7."), None if there is none."""
    m = _BLOCK.match(name)
    return m.group(1) if m else None


class _Armed:
    __slots__ = ("prefix", "rows", "capture", "abandon")

    def __init__(
        self,
        prefix: str,
        rows: int,
        capture: Callable[[], tuple[torch.cuda.CUDAGraph, torch.cuda.Stream]],
        abandon: Callable[[], None],
    ) -> None:
        self.prefix, self.rows, self.capture, self.abandon = prefix, rows, capture, abandon


# device index -> the chain a piece capture left for the next eager op
_armed: dict[int, _Armed] = {}
# (eager op's layer name, rows) -> the side graph its block's chain replays, and its stream
_graphs: dict[tuple[str, int], tuple[torch.cuda.CUDAGraph, torch.cuda.Stream]] = {}
# device index -> (fork, done) events, reused: each record precedes its wait
_events: dict[int, tuple[torch.cuda.Event, torch.cuda.Event]] = {}
_cycles_per_us: dict[int, float] = {}
_last_stats = [0.0]


def arm(
    device: torch.device,
    prefix: str,
    rows: int,
    capture: Callable[[], tuple[torch.cuda.CUDAGraph, torch.cuda.Stream]],
    abandon: Callable[[], None],
) -> None:
    """Leave a block's chain for the next eager op of the same block (piece capture)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _armed:
        raise RuntimeError(f"side chain of {_armed[idx].prefix} was never taken")
    _armed[idx] = _Armed(prefix, rows, capture, abandon)
    STATS["armed"] += 1


def disarm(device: torch.device, prefix: str) -> bool:
    """Drop the block's armed chain (its experts run it inline); True if it was armed."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    armed = _armed.get(idx)
    if armed is None or armed.prefix != prefix:
        return False
    del _armed[idx]
    STATS["inline"] += 1
    return True


def capture_graph(stream: torch.cuda.Stream, fn: Callable[[], object]):
    """Capture `fn` as a CUDA graph on `stream` in vLLM's graph pool, as the
    piecewise backend captures its pieces (no gc / cache flush per capture).
    Returns (graph, fn's result)."""
    from vllm.compilation.cudagraph_pool import capture_pool
    from vllm.config import get_current_vllm_config
    from vllm.platforms import current_platform

    graph = torch.cuda.CUDAGraph()
    with ExitStack() as stack:
        stack.enter_context(patch("gc.collect", lambda *a, **k: None))
        stack.enter_context(patch("torch.cuda.empty_cache", lambda *a, **k: None))
        if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "empty_cache"):
            stack.enter_context(
                patch("torch.accelerator.empty_cache", lambda *a, **k: None)
            )
        pool = stack.enter_context(
            capture_pool(
                current_platform.get_global_graph_pool(), get_current_vllm_config()
            )
        )
        with torch.cuda.graph(graph, pool=pool, stream=stream):
            result = fn()
    return graph, result


def _sleep(us: float, device: int) -> None:
    cpu = _cycles_per_us.get(device)
    if cpu is None:
        # one calibration per device (eager, outside any capture): cycles per microsecond
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        torch.cuda._sleep(2_000_000)
        end.record()
        end.synchronize()
        cpu = _cycles_per_us[device] = 2_000_000 / max(start.elapsed_time(end) * 1e3, 1e-3)
        logger.info("side chain fuzz: %.0f GPU sleep cycles per microsecond", cpu)
    torch.cuda._sleep(max(int(us * cpu), 1))


def _start(site: str, rows: int):
    from vllm.forward_context import in_piecewise_cudagraph

    if not in_piecewise_cudagraph():
        return None
    idx = torch.cuda.current_device()
    armed = _armed.pop(idx, None)
    if armed is not None:
        # a capture run: this block's piece left its chain here
        if not site.startswith(armed.prefix) or armed.rows != rows:
            armed.abandon()
            raise RuntimeError(
                f"side chain of {armed.prefix} ({armed.rows} rows) reached the eager "
                f"op {site} ({rows} rows)"
            )
        if (site, rows) in _graphs:
            raise RuntimeError(f"side chain of {site} captured twice at {rows} rows")
        _graphs[(site, rows)] = armed.capture()
        STATS["captured"] += 1
        if STATS["captured"] == 1:
            logger.info(
                "Nemotron Shortcut MoE: the side chain (latent down-projection, "
                "routing, dispatch) runs under the eager mixer in piecewise graphs "
                "(VLLM_NM4_SIDECHAIN_EAGER)"
            )
        return None  # a capture run executes nothing
    entry = _graphs.get((site, rows))
    if entry is None:
        return None
    graph, side = entry
    main = torch.cuda.current_stream()
    events = _events.get(idx)
    if events is None:
        events = _events[idx] = (torch.cuda.Event(), torch.cuda.Event())
    fork, done = events
    fuzz_side = fuzz_main = 0.0
    if FUZZ_US > 0:
        which = random.randrange(3)  # 0 side, 1 main, 2 both
        if which != 1:
            fuzz_side = random.uniform(0.0, FUZZ_US)
        if which != 0:
            fuzz_main = random.uniform(0.0, FUZZ_US)
    fork.record(main)
    side.wait_event(fork)
    with torch.cuda.stream(side):
        if fuzz_side > 0:
            _sleep(fuzz_side, idx)
            STATS["fuzz_side"] += 1
            STATS["fuzz_us"] += fuzz_side
        graph.replay()
        done.record(side)
    if fuzz_main > 0:
        _sleep(fuzz_main, idx)
        STATS["fuzz_main"] += 1
        STATS["fuzz_us"] += fuzz_main
    STATS["replayed"] += 1
    if STATS_S > 0:
        now = time.monotonic()
        if now - _last_stats[0] >= STATS_S:
            _last_stats[0] = now
            logger.info("[sidechain] pid %d %s", os.getpid(), dict(STATS))
    return done


@contextmanager
def region(site: str, rows: int) -> Iterator[None]:
    """Wrap a mixer's eager op: a captured side chain of this block runs on the
    side stream beside the op and is joined when the op ends."""
    done = _start(site, rows)
    try:
        yield
    finally:
        if done is not None:
            torch.cuda.current_stream().wait_event(done)
