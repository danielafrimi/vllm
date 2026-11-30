# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_NM4_MOE_MASK_PAD_CHECK=1 (test only, needs VLLM_NM4_MOE_MASK_PAD=1 and
real routing): every MoE call on the overlapped DP path is checked on device
(eager calls and CUDA-graph replays counted apart, no host sync):

- routing: the layer routes again without the mask; the real rows' ids and
  weights must equal the masked call's bit for bit, every padding row must
  carry id -1;
- experts: the unmasked ids / weights are all-gathered (one NCCL all-gather on
  the dispatch's stream, right after it, on every rank) and the experts run
  twice more with FlashInfer's deterministic two-stage finalize, once on the
  masked and once on the unmasked ids: the real rows must be bitwise equal and
  the masked run's padding rows zero. The first MoE layer also runs the
  unmasked one twice (determinism control). The served output (atomic BF16
  finalize) must hold zeros in the padding rows; its real rows' differences
  from the deterministic run are counted for information (summation order);
- perturbation: (padding row, k) entries the mask took off this rank's experts,
  grouped-GEMM tiles (128 rows) removed, and experts whose last tile moved
  across the 64-row compact epilogue bound.

The counters are printed at exit as one `[mpad-check] {json}` line per rank.
With VLLM_NM4_MOE_MASK_PAD_CHECK_DIR=<dir> each rank also writes them as JSON
(`mpad_check_r<rank>_<pid>.json`) at most every VLLM_NM4_MOE_MASK_PAD_REPORT_S
seconds (default 5) at the end of a step (step_log's end-of-step hook,
VLLM_STEP_LOG_DIR set): served workers are killed at shutdown, so an exit
report alone is not reliable there (as VLLM_NM4_EPONE_CHECK_DIR).
"""

import atexit
import json
import os
import time

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

CHECK = os.environ.get("VLLM_NM4_MOE_MASK_PAD_CHECK", "0") == "1"
CHECK_DIR = os.environ.get("VLLM_NM4_MOE_MASK_PAD_CHECK_DIR", "")
REPORT_S = float(os.environ.get("VLLM_NM4_MOE_MASK_PAD_REPORT_S", "5") or 5)

FIELDS = (
    "calls",
    "local_real_rows",
    "local_pad_rows",
    "route_id_mism",
    "route_w_mism",
    "pad_not_masked",
    "gathered_real_rows",
    "gathered_pad_rows",
    "det_mism",
    "det_aa_calls",
    "det_aa_mism",
    "det_pad_nonzero",
    "srv_pad_nonzero",
    "srv_vs_det_diff",
    "removed_local_entries",
    "tiles_removed",
    "compact_switches",
)
_F = {k: i for i, k in enumerate(FIELDS)}


class _State:
    def __init__(self) -> None:
        self.cnt: torch.Tensor | None = None  # [2 (eager, graph), len(FIELDS)]
        self.host = {"skipped_uneven": 0, "skipped_sim": 0, "skipped_sync": 0}
        self.rank = -1
        self.first_layer: str | None = None
        self._next_report = 0.0
        self._report_err = False
        atexit.register(self.report)

    def counters(self, device: torch.device) -> torch.Tensor:
        if self.cnt is None:
            self.cnt = torch.zeros(2, len(FIELDS), dtype=torch.int64, device=device)
            from vllm.distributed import get_dp_group

            self.rank = get_dp_group().rank_in_group
            logger.info(
                "VLLM_NM4_MOE_MASK_PAD_CHECK: checking every masked MoE call "
                "on DP rank %d", self.rank)
            if CHECK_DIR:
                from vllm.v1.worker import step_log

                if not step_log.on_step_end(self.maybe_report):
                    logger.warning(
                        "VLLM_NM4_MOE_MASK_PAD_CHECK_DIR: the step hooks are off "
                        "(VLLM_STEP_LOG_DIR unset): counters at exit only")
        return self.cnt

    def add(self, device: torch.device, values: dict[str, torch.Tensor]) -> None:
        row = 1 if torch.cuda.is_current_stream_capturing() else 0
        cnt = self.counters(device)
        for k, v in values.items():
            i = _F[k]
            cnt[row, i:i + 1].add_(v.reshape(1).to(torch.int64))

    def report(self, final: bool = True) -> None:
        if self.cnt is None:
            return
        try:
            torch.cuda.synchronize(self.cnt.device)
            c = self.cnt.tolist()
        except Exception as ex:  # noqa: BLE001
            if final:
                print(f"[mpad-check] rank {self.rank} report failed: {ex}",
                      flush=True)
                return
            raise
        rec = {"rank": self.rank, "pid": os.getpid(), **self.host,
               "eager": dict(zip(FIELDS, c[0])), "graph": dict(zip(FIELDS, c[1]))}
        if final:
            print("[mpad-check] " + json.dumps(rec, sort_keys=True), flush=True)
        if CHECK_DIR:
            rec.update(time=time.time(), final=final)
            os.makedirs(CHECK_DIR, exist_ok=True)
            p = os.path.join(CHECK_DIR, f"mpad_check_r{self.rank}_{os.getpid()}.json")
            with open(p + ".tmp", "w") as f:
                json.dump(rec, f, sort_keys=True)
            os.replace(p + ".tmp", p)

    def maybe_report(self) -> None:
        """End-of-step hook (host, outside graph capture): the counters as
        JSON at most every REPORT_S seconds; a failed write never stops
        serving."""
        now = time.monotonic()
        if now < self._next_report:
            return
        self._next_report = now + REPORT_S
        try:
            self.report(final=False)
        except Exception as ex:  # noqa: BLE001
            if not self._report_err:
                self._report_err = True
                logger.warning("VLLM_NM4_MOE_MASK_PAD_CHECK: report failed (%s)", ex)


STATE = _State() if CHECK else None


class RouteCheck:
    """The unmasked routing, all-gathered, for the experts stage's check."""

    def __init__(self, ids: torch.Tensor, weights: torch.Tensor, first: bool):
        self.ids = ids
        self.weights = weights
        self.first = first


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.view(torch.int16) if x.element_size() == 2 else x.view(torch.int32)


def on_route(runner, hidden_states, router_logits, topk_weights, topk_ids, pad):
    """After the served routing and dispatch, on their stream. Returns the
    RouteCheck for the experts stage, or None (the same answer on every DP rank:
    it depends on agreed sizes and the config only)."""
    from vllm.distributed import get_ep_group
    from vllm.forward_context import get_forward_context
    from vllm.models.nemotron_shortcut.nvidia.moe import fused_topk as f
    from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (  # noqa: E501
        RoutingSimulatorRouter,
    )

    assert STATE is not None
    if isinstance(runner.router, RoutingSimulatorRouter):
        STATE.host["skipped_sim"] += 1  # a second call would draw new ids
        return None
    sizes = get_forward_context().dp_metadata.get_chunk_sizes_across_dp_rank()
    if not sizes or any(s != sizes[0] for s in sizes):
        STATE.host["skipped_uneven"] += 1
        return None
    f._NM4_PAD_OFF[0] = True
    try:
        ref_w, ref_ids = runner.router.select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            topk_indices_dtype=runner._quant_method.topk_indices_dtype,
        )
    finally:
        f._NM4_PAD_OFF[0] = False
    ref_ids = ref_ids.to(torch.int32)
    ref_w = ref_w.float()
    real = ~pad
    ids32 = topk_ids.to(torch.int32)
    STATE.add(topk_ids.device, {
        "local_real_rows": real.sum(),
        "local_pad_rows": pad.sum(),
        "route_id_mism": ((ids32 != ref_ids) & real[:, None]).sum(),
        "route_w_mism": ((topk_weights.float().view(torch.int32)
                          != ref_w.view(torch.int32)) & real[:, None]).sum(),
        "pad_not_masked": ((ids32 != -1) & pad[:, None]).sum(),
    })
    packed = torch.cat([ref_ids, ref_w.view(torch.int32)], dim=1).contiguous()
    gathered = get_ep_group().all_gather(packed, dim=0)
    k = ref_ids.shape[1]
    if STATE.first_layer is None:
        STATE.first_layer = runner.layer_name
    return RouteCheck(gathered[:, :k].contiguous(),
                      gathered[:, k:].contiguous().view(torch.float32),
                      runner.layer_name == STATE.first_layer)


def on_experts(experts, layer, tokens, served_out: torch.Tensor, chk: RouteCheck):
    """After the served experts, before the combine, on the compute stream."""
    assert STATE is not None
    if not hasattr(experts, "apply_deterministic"):
        STATE.host["skipped_sync"] += 1
        return
    dev = served_out.device

    def det(weights, ids):
        out = torch.zeros_like(served_out)
        experts.apply_deterministic(
            out, tokens.hidden_states, layer.w13_weight, layer.w2_weight,
            weights, ids, tokens.scale)
        return out

    ids_m = tokens.topk_ids.to(torch.int32)
    det_m = det(tokens.topk_weights, ids_m)
    det_u = det(chk.weights, chk.ids)
    real = (ids_m[:, 0] != -1)[:, None]
    bm, bu, bs = _bits(det_m), _bits(det_u), _bits(served_out)
    vals = {
        "calls": torch.ones((), dtype=torch.int64, device=dev),
        "gathered_real_rows": real.sum(),
        "gathered_pad_rows": (~real).sum(),
        "det_mism": ((bm != bu) & real).sum(),
        "det_pad_nonzero": ((bm != 0) & ~real).sum(),
        "srv_pad_nonzero": ((bs != 0) & ~real).sum(),
        "srv_vs_det_diff": ((bs != bm) & real).sum(),
    }
    if chk.first:
        det_u2 = det(chk.weights, chk.ids)
        vals["det_aa_calls"] = torch.ones((), dtype=torch.int64, device=dev)
        vals["det_aa_mism"] = (bu != _bits(det_u2)).sum()
    off, n = experts.local_expert_offset, experts.local_num_experts

    def per_expert(ids):
        loc = (ids >= off) & (ids < off + n)
        idx = torch.where(loc, ids - off, n).reshape(-1).to(torch.int64)
        c = torch.zeros(n + 1, dtype=torch.int64, device=dev)
        c.scatter_add_(0, idx, torch.ones_like(idx))
        return c[:n], loc

    cu, loc_u = per_expert(chk.ids)
    cm, _ = per_expert(ids_m)
    vals["removed_local_entries"] = (loc_u & ~real).sum()
    vals["tiles_removed"] = ((cu + 127) // 128).sum() - ((cm + 127) // 128).sum()
    rem_u, rem_m = cu % 128, cm % 128
    vals["compact_switches"] = (((rem_u > 0) & (rem_u <= 64))
                                != ((rem_m > 0) & (rem_m <= 64))).sum()
    STATE.add(dev, vals)
