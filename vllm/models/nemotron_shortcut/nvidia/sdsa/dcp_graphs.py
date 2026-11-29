# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP mixed-step decode-row graphs (VLLM_SDSA_DCP_MIXED_GRAPHS=1, off by default).

A decode step under DCP runs every SDSA layer inside the step's FULL CUDA graph.
A mixed step runs the SDSA ops eagerly between the piecewise graphs, so each
layer's decode rows pay the host time of DCP's decode path: the indexer's
selection (sdsa/dcp.py select_dcp: local scores, local Top-K, four radix rounds
of a histogram kernel and a Lamport all-gather, the keep kernel) and the core's
attention (SdsaAttentionImpl._forward_dcp: query gather, per conversion launch a
compaction and an FMHA, the LSE fill, the combine, the output copy).

With the flag, in a mixed step each (layer, kind, decode groups, rows per
group) runs as a CUDA graph of exactly that call: the first time a key is seen
the call runs eagerly (serving the step) and is then captured (not executed) on
a side stream; later steps replay it. The graphs hold the same kernels as the
eager call on the same buffers: the query rows are copied into a static buffer
first (attention: and the output copied out of one), the block table is cut to
the decode requests' rows (the only rows the decode path reads), and every other
input is a persistent buffer. A guard compares the address, shape and stride of
every tensor the call touches with the capture's; any difference runs the call
eagerly (counted). The decode path is the one the FULL decode graphs already
capture, so it is capture-safe (device-side Lamport epochs, no host syncs).

Numerics: the same kernels on the same bytes in the same order, so bitwise equal
to the eager call; VLLM_SDSA_DCP_MIXED_GRAPHS_VERIFY=1 re-runs every replayed
call eagerly and compares the outputs bit for bit (tests only: it doubles the
decode-row work of mixed steps). VLLM_AB_ALT=dcpmg (step log) alternates the
flag per mixed step for an in-run A/B.

VLLM_SDSA_DCP_MIXED_GRAPHS_PAD=1 keys the graphs on padded decode counts
(padded_count: 1, 2, 4, 8, then every VLLM_SDSA_DCP_MIXED_GRAPHS_BUCKET = 8),
so the key space is fixed by --max-num-seqs (35 counts at 256), not by the
load history. Padding groups are a FULL decode graph's padding requests:
length 0 (no scores, no kept keys, no KV read) on their own block-table rows.
The graphs read and write static buffers; only real rows are copied out. The
selection is per row as unpadded; the attention's FMHA launches cover the
padded rows and trtllm-gen picks its KV split by a launch's rows, so real rows
equal the padded batch's (as a FULL decode graph's), not necessarily the
unpadded call's bits. With VERIFY, every padded call is also run unpadded and
eagerly: pad_* counters compare the real rows (selection tie-invariant,
attention bitwise, max abs / rel).

VLLM_SDSA_DCP_MIXED_GRAPHS_PRECAPTURE=N (with PAD; N = --max-num-seqs, the
largest decode count) captures the whole padded key space up front instead of
lazily: at each (layer, kind)'s second padded call after the workspace lock
(the first runs as without the flag; calls before the lock may hold buffers
that move), that call first captures its graphs for the padded counts of every
decode count 1..N, with both attention union variants of the count that
straddles _NVFP4_UNION_MIN_DECODES. Each capture follows one eager warm-up call
whose rows are all padding (length 0), as the lazy path's first eager call.
So the key space is captured in the first mixed steps and serving captures
nothing later (late_captured counts any capture outside it). Same kernels,
keys and buffers as the lazy graphs: numerics unchanged.
"""

from __future__ import annotations

import collections
import copy
import functools
import os
import time
from collections.abc import Callable
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MIXED_GRAPHS = os.environ.get("VLLM_SDSA_DCP_MIXED_GRAPHS", "0") == "1"
VERIFY = os.environ.get("VLLM_SDSA_DCP_MIXED_GRAPHS_VERIFY", "0") == "1"
# At most this many graphs per process (then new keys run eagerly), and per key at
# most this many buffer sets (address / shape / stride / dtype tuples: a buffer
# that alternates between two addresses gets a graph per address).
MAX_GRAPHS = int(os.environ.get("VLLM_SDSA_DCP_MIXED_GRAPHS_MAX", "2048"))
MAX_GUARDS_PER_KEY = 4
# Rows of the first allocation of each static buffer (query copy, output). A call with more rows reallocates the
# buffer, and every graph captured on the old one then misses its guard and is captured again, so set this to
# --max-num-seqs x decode rows when that exceeds 1,536 (e.g. 1,920 at 320 requests x 6 rows). Default 1,536.
MIN_ROWS = int(os.environ.get("VLLM_SDSA_DCP_MIXED_GRAPHS_ROWS", "1536"))
PAD = os.environ.get("VLLM_SDSA_DCP_MIXED_GRAPHS_PAD", "0") == "1"
BUCKET = int(os.environ.get("VLLM_SDSA_DCP_MIXED_GRAPHS_BUCKET", "8"))
PAD_CHECK = VERIFY and PAD and os.environ.get("VLLM_SDSA_DCP_MIXED_GRAPHS_PAD_CHECK", "1") == "1"
PRECAPTURE = int(os.environ.get("VLLM_SDSA_DCP_MIXED_GRAPHS_PRECAPTURE", "0") or 0) if PAD else 0


def padded_count(n: int) -> int:
    """The graph key's decode count for n decode groups: 1, 2, 4, 8, then
    every BUCKET (n itself without VLLM_SDSA_DCP_MIXED_GRAPHS_PAD)."""
    if not PAD or n <= 0:
        return n
    if n <= BUCKET:
        return 1 << (n - 1).bit_length()
    return -(-n // BUCKET) * BUCKET


def enabled() -> bool:
    """The flag, or its in-run A/B arm (VLLM_AB_ALT=dcpmg) in alternated steps."""
    if not MIXED_GRAPHS:
        return False
    try:
        from vllm.v1.worker import step_log

        return step_log.ab_on("dcpmg", True)
    except Exception:  # noqa: BLE001
        return True


def _bitwise(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(a, b))


def _same_selection(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    """[Top-K rows, counts]: equal counts and, per row, the same kept local
    positions as a set (gvr_2's local Top-K picks among exact ties at random,
    and the keep kernel's slot order is free)."""
    (top_a, cnt_a), (top_b, cnt_b) = a, b
    if not torch.equal(cnt_a, cnt_b):
        return False
    cols = torch.arange(top_a.shape[1], device=top_a.device)[None, :]
    live = cols < cnt_a[:, None]
    big = torch.iinfo(top_a.dtype).max
    sa = torch.sort(torch.where(live, top_a, big), dim=1).values
    sb = torch.sort(torch.where(live, top_b, big), dim=1).values
    return bool(torch.equal(sa, sb))


def _same_kept_scores(scores: torch.Tensor) -> Callable[[list, list], bool]:
    """[Top-K rows, counts] compared tie-invariantly: equal counts and, per row,
    the same multiset of kept scores (`scores`: the call's local scores, row r
    at local key position p; the scoring kernel is deterministic, the local
    Top-K picks among exact ties at random, so tied positions may differ but
    their scores may not)."""

    def compare(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
        (top_a, cnt_a), (top_b, cnt_b) = a, b
        if not torch.equal(cnt_a, cnt_b):
            return False
        rows = top_a.shape[0]
        cols = torch.arange(top_a.shape[1], device=top_a.device)[None, :]
        live = cols < cnt_a[:, None]
        panel = scores[:rows]

        def kept(top: torch.Tensor) -> torch.Tensor:
            pos = torch.where(live, top, 0).long().clamp_(0, panel.shape[1] - 1)
            vals = torch.gather(panel, 1, pos)
            return torch.sort(torch.where(live, vals, float("inf")), dim=1).values

        return bool(torch.equal(kept(top_a), kept(top_b)))

    return compare


def _guard(tensors: list[torch.Tensor]) -> tuple:
    return tuple((t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype) for t in tensors)


class _Graphs:
    def __init__(self) -> None:
        self.atexit = False
        # (key, guard) -> graph (None: its capture failed); key -> guards seen
        self.entries: dict[tuple, torch.cuda.CUDAGraph | None] = {}
        self.guards: dict[tuple, int] = {}
        self.pool: Any = None
        self.stream: torch.cuda.Stream | None = None
        self.static: dict[tuple, torch.Tensor] = {}
        self.counts: collections.Counter = collections.Counter()
        self.capture_s = 0.0
        self.next_log = 1000
        # kind -> (the step's source tensors, their padded static copies)
        self.prep: dict[str, tuple[tuple, Any]] = {}
        self.patterns: dict[tuple, torch.Tensor] = {}
        # PRECAPTURE: (kind, layer, rows) -> padded calls after the workspace
        # lock, and the (kind, layer, rows) whose key space is captured
        self.pre_calls: collections.Counter = collections.Counter()
        self.pre_done: set[tuple] = set()

    def pattern(self, rows: int, like: torch.Tensor, size: int) -> torch.Tensor:
        """arange(size) // rows in like's dtype: padding rows' group / request
        numbers (a FULL decode graph's padding requests own their rows)."""
        key = (rows, like.dtype)
        t = self.patterns.get(key)
        if t is None or t.shape[0] < size:
            t = (torch.arange(max(size, MIN_ROWS), device=like.device) // rows).to(like.dtype)
            self.patterns[key] = t
        return t

    def padded(self, name: str, src: torch.Tensor, real: int, size: int,
               pad: torch.Tensor | None) -> torch.Tensor:
        """Static rows: src's first `real`, then pad's rows up to `size` (zeros
        without pad)."""
        buf = self.buffer(name, src, size)
        buf[:real].copy_(src[:real])
        if size > real:
            if pad is None:
                buf[real:size].zero_()
            else:
                buf[real:size].copy_(pad[real:size])
        return buf[:size]

    def step(self, kind: str, srcs: tuple, build: Callable[[], Any]) -> Any:
        """build() once per step and kind: the step's metadata tensors are the
        same objects in every layer (held here, so a new step's are new)."""
        cached = self.prep.get(kind)
        if cached is not None and len(cached[0]) == len(srcs) and all(
                a is b for a, b in zip(cached[0], srcs)):
            return cached[1]
        value = build()
        self.prep[kind] = (srcs, value)
        return value

    def pad_stats(self, ref: torch.Tensor, got: torch.Tensor) -> None:
        """Real attention rows: the padded call's (got) vs the unpadded eager
        call's (ref)."""
        rows = ref.shape[0]
        a = ref.contiguous().view(torch.uint8).reshape(rows, -1)
        b = got.contiguous().view(torch.uint8).reshape(rows, -1)
        self.counts["pad_rows"] += rows
        self.counts["pad_rows_equal"] += int((a == b).all(dim=1).sum())
        fa, fb = ref.float(), got.float()
        self.counts["pad_nonfinite"] += int((~torch.isfinite(fb)).reshape(rows, -1).any(dim=1).sum())
        diff = float((fa - fb).abs().nan_to_num(float("inf")).max()) if rows else 0.0
        scale = float(fa.abs().max()) if rows else 0.0
        self.counts["pad_max_abs"] = max(self.counts["pad_max_abs"], diff)
        self.counts["pad_max_rel"] = max(self.counts["pad_max_rel"], diff / scale if scale else diff)

    def buffer(self, name: str, like: torch.Tensor, rows: int) -> torch.Tensor:
        """A static buffer of at least `rows` rows shaped like `like`'s rows
        (allocated once per name / row shape / dtype at its largest size so far;
        a larger request reallocates it, which the guard then catches)."""
        key = (name, tuple(like.shape[1:]), like.dtype)
        buf = self.static.get(key)
        if buf is None or buf.shape[0] < rows:
            size = max(rows, MIN_ROWS if buf is None else 2 * buf.shape[0])
            buf = torch.empty((size, *like.shape[1:]), dtype=like.dtype, device=like.device)
            self.static[key] = buf
        return buf

    def run(self, key: tuple, fn: Callable[[], None], tensors: list[torch.Tensor],
            outputs: list[torch.Tensor], compare: Callable[[list, list], bool] | None = None) -> None:
        """This step's call: key's graph if every tensor matches its capture,
        else eagerly (and the first time, captured after the eager run)."""
        if not self.atexit:
            import atexit

            self.atexit = True
            atexit.register(self._log, True)
        guard = _guard(tensors)
        ek = (key, guard)
        if ek in self.entries:
            graph = self.entries[ek]
            if graph is not None:
                graph.replay()
                self.counts["replay"] += 1
                if VERIFY:
                    self._verify(key, fn, outputs, compare or _bitwise)
                self._log()
                return
            fn()  # its capture failed once: eager from then on
            self.counts["eager_failed_key"] += 1
            return
        fn()
        seen = self.guards.get(key, 0)
        if seen:
            self.counts["new_guard"] += 1
        if seen >= MAX_GUARDS_PER_KEY or len(self.entries) >= MAX_GRAPHS:
            self.counts["guard_miss" if seen >= MAX_GUARDS_PER_KEY else "full"] += 1
            self._log()
            return
        self.guards[key] = seen + 1
        if PRECAPTURE and (key[0], key[1], key[3]) in self.pre_done:
            self.counts["late_captured"] += 1
        self._capture(ek, fn)

    def precapture(self, key: tuple, fn: Callable[[], None], tensors: list[torch.Tensor]) -> None:
        """One eager call (padding rows only), then key's graph for these
        tensors unless it exists, as run()'s first call. The eager call runs
        whatever this rank's graphs are, so every rank runs the same
        collectives."""
        self.counts["precapture_keys"] += 1
        fn()
        ek = (key, _guard(tensors))
        if ek in self.entries:
            return
        seen = self.guards.get(key, 0)
        if seen >= MAX_GUARDS_PER_KEY or len(self.entries) >= MAX_GRAPHS:
            self.counts["precapture_skipped"] += 1
            return
        if seen:
            self.counts["precapture_new_guard"] += 1
        self.guards[key] = seen + 1
        self.counts["precaptured"] += 1
        self._capture(ek, fn)

    def _capture(self, ek: tuple, fn: Callable[[], None]) -> None:
        """Capture fn (not run) as ek's graph on the side stream; if the
        capture fails, ek runs eagerly from then on."""
        t0 = time.perf_counter()
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
            self.stream = torch.cuda.Stream()
        current = torch.cuda.current_stream()
        assert self.stream is not None
        self.stream.wait_stream(current)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(self.stream):
                graph.capture_begin(pool=self.pool, capture_error_mode="thread_local")
                try:
                    fn()
                finally:
                    graph.capture_end()
        except Exception as e:  # noqa: BLE001
            self.counts["capture_failed"] += 1
            logger.warning_once("SDSA DCP mixed-step graph capture failed (%s): eager", e)
            self.entries[ek] = None
            current.wait_stream(self.stream)
            return
        current.wait_stream(self.stream)
        self.entries[ek] = graph
        self.counts["captured"] += 1
        self.capture_s += time.perf_counter() - t0

    def _verify(self, key: tuple, fn: Callable[[], None], outputs: list[torch.Tensor],
                compare: Callable[[list, list], bool]) -> None:
        """Re-run the replayed call eagerly on the same inputs and compare its
        outputs with the replay's (`compare`); a mismatch gets a second eager
        run: if the two eager runs also differ, the call is not reproducible
        (verify_nondet), else the graph differs (verify_bad)."""
        replayed = [o.clone() for o in outputs]
        fn()
        eager = [o.clone() for o in outputs]
        if compare(replayed, eager):
            self.counts["verify_ok"] += 1
            return
        fn()
        if not compare(eager, [o.clone() for o in outputs]):
            self.counts["verify_nondet"] += 1
            return
        self.counts["verify_bad"] += 1
        logger.warning("SDSA DCP mixed-step graph verify: %s differs from the eager call", key)

    def _log(self, final: bool = False) -> None:
        n = self.counts["replay"] + self.counts["guard_miss"] + self.counts["new_guard"]
        if final or n >= self.next_log:
            self.next_log *= 2
            logger.info(
                "SDSA DCP mixed-step graphs: %d graphs over %d keys, %s, capture %.1f s",
                len(self.entries), len(self.guards), dict(self.counts), self.capture_s,
            )


_GRAPHS = _Graphs()


def _table_rows(table: torch.Tensor, rows: int) -> torch.Tensor | None:
    """The first `rows` rows of the persistent block table that `table` (its
    first rows) is a view of; None if its storage ends earlier."""
    if table.shape[0] >= rows:
        return table[:rows]
    if table.dim() != 2:
        return None
    end = table.storage_offset() + (rows - 1) * table.stride(0) + (table.shape[1] - 1) * table.stride(1) + 1
    if end * table.element_size() > table.untyped_storage().nbytes():
        return None
    return table.as_strided((rows, table.shape[1]), table.stride())


def _precapture_due(kind: str, layer: str, rows: int) -> bool:
    """PRECAPTURE: true once per (kind, layer, rows), at its second padded call
    after the workspace lock."""
    tag = (kind, layer, rows)
    if tag in _GRAPHS.pre_done:
        return False
    try:
        from vllm.v1.worker.workspace import current_workspace_manager

        locked = current_workspace_manager().is_locked()
    except Exception:  # noqa: BLE001
        locked = False
    if not locked:
        return False
    _GRAPHS.pre_calls[tag] += 1
    if _GRAPHS.pre_calls[tag] < 2:
        return False
    _GRAPHS.pre_done.add(tag)
    return True


def _key_ladder(rows: int) -> list[tuple[int, tuple[bool, ...]]]:
    """The padded counts of decode counts 1..PRECAPTURE, ascending, each with
    the attention's union variants among its decode counts."""
    from vllm.models.nemotron_shortcut.nvidia.sdsa.backend import _NVFP4_UNION_MIN_DECODES

    unions: dict[int, set[bool]] = {}
    for g in range(1, PRECAPTURE + 1):
        unions.setdefault(padded_count(g), set()).add(rows > 1 and g >= _NVFP4_UNION_MIN_DECODES)
    return [(p, tuple(sorted(u))) for p, u in sorted(unions.items())]


def _precapture(kind: str, layer: str, rows: int, body: Callable[[list], None]) -> None:
    """body(ladder) captures (kind, layer, rows)'s key space; it writes padding
    rows into the static step copies, so the step's are rebuilt after it."""
    ladder = _key_ladder(rows)
    if not ladder:
        return
    t0 = time.perf_counter()
    try:
        body(ladder)
    finally:
        _GRAPHS.prep.clear()
    took = time.perf_counter() - t0
    _GRAPHS.counts["precapture_s"] += took
    if len(_GRAPHS.pre_done) == 1:
        logger.info(
            "SDSA DCP mixed-step graphs: pre-captured %s %s's padded key space (decode counts 1..%d: %d padded "
            "counts, union variants %s, rows %d) in %.2f s; every layer and kind does the same once",
            kind, layer, PRECAPTURE, len(ladder), {p: u for p, u in ladder if len(u) > 1}, rows, took,
        )


def _precapture_select(select_dcp: Callable[..., None], layer: str, kw: dict, rows: int, ladder: list) -> None:
    """_select_padded's graphs for every padded count, on padding rows only
    (length 0, a request each), in the static buffers its calls use."""
    top = ladder[-1][0]
    lengths = _GRAPHS.padded("pad_gl", kw["group_lengths"], 0, top, None)
    requests = _GRAPHS.padded("pad_gr", kw["group_requests"], 0, top, _GRAPHS.pattern(1, kw["group_requests"], top))
    row_lengths = _GRAPHS.padded("pad_rl", kw["row_lengths"], 0, top * rows, None)
    q = _GRAPHS.buffer("sel_q", kw["packed_query"], top * rows)
    q[:top * rows].view(torch.uint8).zero_()
    out = _GRAPHS.buffer("sel_out", kw["out"], top * rows)
    counts = _GRAPHS.buffer("sel_cnt", kw["counts"], top * rows)
    scales = kw["query_scales"]
    s = None
    if scales is not None:
        s = _GRAPHS.buffer("sel_qs", scales, top * rows)
        s[:top * rows].view(torch.uint8).zero_()
    for p, _ in ladder:
        table = _table_rows(kw["block_table"], p)
        if table is None:
            _GRAPHS.counts["precapture_unavailable"] += 1
            continue
        size = p * rows
        call = dict(kw, packed_query=q, block_table=table, group_lengths=lengths[:p], group_requests=requests[:p],
                    row_lengths=row_lengths[:size], out=out[:size], counts=counts[:size])
        if s is not None:
            call["query_scales"] = s
        tensors = [v for v in call.values() if isinstance(v, torch.Tensor)]
        _GRAPHS.precapture(("sel", layer, p, rows), functools.partial(select_dcp, **call), tensors)


def _attend_with(impl: Any, kept: torch.Tensor, call: dict) -> Callable[[], None]:
    """impl._forward_dcp(**call) reading its valid counts from `kept`."""

    def fn() -> None:
        valid = impl.valid_counts_buffer
        impl.valid_counts_buffer = kept
        try:
            impl._forward_dcp(**call)
        finally:
            impl.valid_counts_buffer = valid

    return fn


def _precapture_attend(impl: Any, layer: str, kw: dict, rows: int, ladder: list) -> None:
    """_attend_padded's graphs for every padded count and union variant, on
    padding rows only (no kept keys), in the static buffers its calls use."""
    top = ladder[-1][0]
    indexer = kw["indexer"]
    src = indexer.token_requests
    tokens = _GRAPHS.padded("pad_tr", src, 0, top * rows, _GRAPHS.pattern(rows, src, top * rows))
    q = _GRAPHS.buffer("attn_q", kw["query"], top * rows)
    q[:top * rows].view(torch.uint8).zero_()
    out = _GRAPHS.buffer("attn_out", kw["output"], top * rows)
    valid = impl.valid_counts_buffer
    kept = _GRAPHS.buffer("attn_kept", valid, valid.shape[0])
    kept[:top * rows].zero_()
    for p, unions in ladder:
        table = _table_rows(indexer.block_table, p)
        if table is None:
            _GRAPHS.counts["precapture_unavailable"] += len(unions)
            continue
        size = p * rows
        small = copy.copy(indexer)
        small.num_decodes, small.block_table, small.token_requests = p, table, tokens[:size]
        for union in unions:
            call = dict(kw, query=q, output=out, indexer=small, union=union)
            tensors = [v for v in call.values() if isinstance(v, torch.Tensor)]
            for v in call.values():
                if isinstance(v, tuple):
                    tensors += [t for t in v if isinstance(t, torch.Tensor)]
            tensors += [tokens[:size], table, impl.topk_indices_buffer, kept]
            key = ("attn", layer, p, rows, union, kw["scales"], kw["decode_groups"], kw["decode_region"],
                   kw["zero_row"])
            _GRAPHS.precapture(key, _attend_with(impl, kept, call), tensors)


def select_decode_rows(select_dcp: Callable[..., None], layer: str, kw: dict) -> None:
    """sdsa/attention.py SdsaAttention.select's decode rows (select_dcp(**kw)) in
    a mixed step, as a graph of (layer, groups, rows per group)."""
    groups = len(kw["group_lengths"])
    rows = kw["rows_per_group"]
    n = groups * rows
    padded = padded_count(groups)
    table = _table_rows(kw["block_table"], padded) if PAD else None
    if table is not None:
        _select_padded(select_dcp, layer, kw, groups, rows, padded, table)
        return
    if PAD:
        _GRAPHS.counts["pad_unavailable"] += 1
    q = _GRAPHS.buffer("sel_q", kw["packed_query"], n)
    q[:n].copy_(kw["packed_query"][:n])
    call = dict(kw, packed_query=q, block_table=kw["block_table"][:groups])
    scales = kw["query_scales"]
    if scales is not None:
        s = _GRAPHS.buffer("sel_qs", scales, n)
        s[:n].copy_(scales[:n])
        call["query_scales"] = s
    tensors = [v for v in call.values() if isinstance(v, torch.Tensor)]
    key = ("sel", layer, groups, rows)
    _GRAPHS.run(key, lambda: select_dcp(**call), tensors, [call["out"], call["counts"]],
                _same_kept_scores(call["scores"]))


def _select_padded(select_dcp: Callable[..., None], layer: str, kw: dict, groups: int, rows: int,
                   padded: int, table: torch.Tensor) -> None:
    """select_decode_rows at the padded decode count: padding groups have
    length 0; the kept rows are copied out for the real rows only."""
    if PRECAPTURE and _precapture_due("sel", layer, rows):
        _precapture("sel", layer, rows, functools.partial(_precapture_select, select_dcp, layer, kw, rows))
    n, size = groups * rows, padded * rows
    lengths, requests, row_lengths = kw["group_lengths"], kw["group_requests"], kw["row_lengths"]
    lengths, requests, row_lengths = _GRAPHS.step("sel", (lengths, requests, row_lengths), lambda: (
        _GRAPHS.padded("pad_gl", lengths, groups, padded, None),
        _GRAPHS.padded("pad_gr", requests, groups, padded, _GRAPHS.pattern(1, requests, padded)),
        _GRAPHS.padded("pad_rl", row_lengths, n, size, None),
    ))
    q = _GRAPHS.buffer("sel_q", kw["packed_query"], size)
    q[:n].copy_(kw["packed_query"][:n])
    out = _GRAPHS.buffer("sel_out", kw["out"], size)[:size]
    counts = _GRAPHS.buffer("sel_cnt", kw["counts"], size)[:size]
    call = dict(kw, packed_query=q, block_table=table, group_lengths=lengths, group_requests=requests,
                row_lengths=row_lengths, out=out, counts=counts)
    scales = kw["query_scales"]
    if scales is not None:
        s = _GRAPHS.buffer("sel_qs", scales, size)
        s[:n].copy_(scales[:n])
        call["query_scales"] = s
    tensors = [v for v in call.values() if isinstance(v, torch.Tensor)]
    compare = _same_kept_scores(call["scores"])
    _GRAPHS.run(("sel", layer, padded, rows), lambda: select_dcp(**call), tensors, [out[:n], counts[:n]], compare)
    if PAD_CHECK:
        if size > n and bool(counts[n:].any()):
            _GRAPHS.counts["pad_sel_live"] += 1
        select_dcp(**kw)
        same = compare([out[:n], counts[:n]], [kw["out"], kw["counts"]])
        _GRAPHS.counts["pad_sel_ok" if same else "pad_sel_diff"] += 1
    kw["out"].copy_(out[:n])
    kw["counts"].copy_(counts[:n])


def _attend_padded(impl: Any, layer: str, kw: dict, groups: int, rows: int, padded: int,
                   table: torch.Tensor) -> None:
    """attend_decode_rows at the padded decode count: padding rows keep no
    keys (their valid counts are 0); the output is copied out for the real
    rows only. The union / per-row conversion stays the unpadded batch's."""
    from vllm.models.nemotron_shortcut.nvidia.sdsa.backend import _NVFP4_UNION_MIN_DECODES

    if PRECAPTURE and _precapture_due("attn", layer, rows):
        _precapture("attn", layer, rows, functools.partial(_precapture_attend, impl, layer, kw, rows))
    indexer = kw["indexer"]
    n, size = groups * rows, padded * rows
    tokens = indexer.token_requests
    tokens = _GRAPHS.step("attn", (tokens,), lambda: _GRAPHS.padded(
        "pad_tr", tokens, n, size, _GRAPHS.pattern(rows, tokens, size)))
    query, output = kw["query"], kw["output"]
    q = _GRAPHS.buffer("attn_q", query, size)
    q[:n].copy_(query[:n])
    out = _GRAPHS.buffer("attn_out", output, size)
    valid = impl.valid_counts_buffer
    kept = _GRAPHS.buffer("attn_kept", valid, valid.shape[0])
    kept[:n].copy_(valid[:n])
    kept[n:size].zero_()
    small = copy.copy(indexer)
    small.num_decodes, small.block_table, small.token_requests = padded, table, tokens
    union = rows > 1 and groups >= _NVFP4_UNION_MIN_DECODES
    call = dict(kw, query=q, output=out, indexer=small, union=union)

    def fn() -> None:
        impl.valid_counts_buffer = kept
        try:
            impl._forward_dcp(**call)
        finally:
            impl.valid_counts_buffer = valid

    tensors = [v for v in call.values() if isinstance(v, torch.Tensor)]
    for v in call.values():
        if isinstance(v, tuple):
            tensors += [t for t in v if isinstance(t, torch.Tensor)]
    tensors += [tokens, table, impl.topk_indices_buffer, kept]
    key = ("attn", layer, padded, rows, union, kw["scales"], kw["decode_groups"], kw["decode_region"], kw["zero_row"])
    _GRAPHS.run(key, fn, tensors, [out[:n]])
    if PAD_CHECK:
        impl._forward_dcp(**kw)
        _GRAPHS.pad_stats(output[:n], out[:n])
    output[:n].copy_(out[:n])


def attend_decode_rows(impl: Any, layer: str, kw: dict) -> None:
    """SdsaAttentionImpl._forward_dcp(**kw) (the decode rows of the core) in a
    mixed step, as a graph of (layer, decode groups, rows per group)."""
    indexer = kw["indexer"]
    groups, rows = indexer.num_decodes, indexer.decode_rows
    n = groups * rows
    if n == 0:
        return
    padded = padded_count(groups)
    table = _table_rows(indexer.block_table, padded) if PAD else None
    if table is not None:
        _attend_padded(impl, layer, kw, groups, rows, padded, table)
        return
    if PAD:
        _GRAPHS.counts["pad_unavailable"] += 1
    query, output = kw["query"], kw["output"]
    q = _GRAPHS.buffer("attn_q", query, n)
    q[:n].copy_(query[:n])
    out = _GRAPHS.buffer("attn_out", output, n)
    small = copy.copy(indexer)  # the decode requests' block-table rows only
    small.block_table = indexer.block_table[:groups]
    call = dict(kw, query=q, output=out, indexer=small)
    tensors = [v for v in call.values() if isinstance(v, torch.Tensor)]
    for v in call.values():
        if isinstance(v, tuple):
            tensors += [t for t in v if isinstance(t, torch.Tensor)]
    tensors += [small.token_requests, small.block_table, impl.topk_indices_buffer, impl.valid_counts_buffer]
    key = ("attn", layer, groups, rows, kw["scales"], kw["decode_groups"], kw["decode_region"], kw["zero_row"])
    _GRAPHS.run(key, lambda: impl._forward_dcp(**call), tensors, [out[:n]])
    output[:n].copy_(out[:n])
