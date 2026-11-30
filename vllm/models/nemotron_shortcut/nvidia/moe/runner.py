# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A MoE runner whose routing and expert compute are separate graph nodes.

A Nemotron Shortcut shortcut block routes on its input, then runs its mixer, and
only then needs the routed contribution. `begin_staged`, `run_staged_experts`
and `finish_staged` are three opaque custom ops linked by dependency tensors,
so torch.compile keeps routing before the mixer and the experts after it.

With data parallelism on the all-gather/reduce-scatter transport, the stages
also take that transport off the compute stream. A side stream runs the
routing and the all-gather while the mixer runs, and the reduce-scatter while
the caller's shared experts run; the experts stage and the finish wait for
it. The collectives, kernels and results are those of the synchronous path.
"""

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple, TypeVar

import torch

from vllm.forward_context import in_piecewise_cudagraph
from vllm.logger import init_logger
from vllm.models.nemotron_shortcut.nvidia.moe.fused_topk import (
    NM4_MOE_MASK_PAD,
    nm4_moe_pad_rows,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
    MoERunner,
    _resolve_layer_name,
    get_layer_from_name,
)
from vllm.models.nemotron_shortcut.nvidia import sidechain as _sidechain
from vllm.models.nemotron_shortcut.nvidia.moe import mask_check
from vllm.models.nemotron_shortcut.nvidia.moe.experts import (
    DispatchedTokens,
    combine_tokens,
    dispatch_tokens,
    run_experts,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    _USE_LAYERNAME,
    LayerName,
    current_stream,
    direct_register_custom_op,
)
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

if TYPE_CHECKING:
    from typing import TypeAlias

    _LayerNameType: TypeAlias = str | LayerName
else:
    _LayerNameType = LayerName if _USE_LAYERNAME else str

logger = init_logger(__name__)

_T = TypeVar("_T")

# VLLM_NM4_FC1Q8_DP (a vLLM env var: part of the compile key): with DP's
# side-stream route, the prequantized routed read (VLLM_NM4_RQ=fc1_q8) is
# consumed there and passed on to the experts op, which keeps it alive until
# the compute stream has waited for the route (as the routing inputs).
_FC1Q8_DP = os.environ.get("VLLM_NM4_FC1Q8_DP", "0").lower() in ("1", "true")
# Test only (not a vLLM env var; inside the opaque begin op): every route that
# takes the prequantized read also runs the latent fc1 on the bf16 read (its
# own quant + GEMM) and counts differing output elements on the device, eager
# (row 0) and in captured CUDA graphs (row 1, every replay); one
# "[fc1q8-check] {json}" line per process at exit.
_FC1Q8_CHECK = os.environ.get("VLLM_NM4_FC1Q8_CHECK", "0") == "1"


class _Fc1q8Check:
    def __init__(self) -> None:
        self.cnt: torch.Tensor | None = None
        if _FC1Q8_CHECK:
            import atexit

            atexit.register(self.report)

    def add(self, new: torch.Tensor, ref: torch.Tensor, side: bool) -> None:
        capturing = torch.cuda.is_current_stream_capturing()
        if self.cnt is None:
            if capturing:
                return  # allocated by the first eager (warm-up) call
            self.cnt = torch.zeros(2, 4, dtype=torch.int64, device=new.device)
        row = 1 if capturing else 0
        self.cnt[row, 0] += 1
        self.cnt[row, 3] += int(side)
        if new.shape != ref.shape or new.dtype != ref.dtype:
            self.cnt[row, 1] += 1 << 40
        elif new.numel() > 0:
            d = new.contiguous().view(torch.uint8) != ref.contiguous().view(torch.uint8)
            self.cnt[row, 1] += d.sum()
            self.cnt[row, 2] += new.shape[0]

    def report(self) -> None:
        import json

        rec: dict = {"rank": os.environ.get("RANK", "?"), "pid": os.getpid()}
        try:
            if self.cnt is not None:
                torch.cuda.synchronize(self.cnt.device)
                c = self.cnt.tolist()
                for r, name in ((0, "eager"), (1, "graph")):
                    rec[f"{name}_calls"] = c[r][0]
                    rec[f"{name}_bad"] = c[r][1]
                    rec[f"{name}_rows"] = c[r][2]
                    rec[f"{name}_side"] = c[r][3]
        except Exception as ex:  # pragma: no cover - report only
            rec["error"] = repr(ex)[:200]
        print("[fc1q8-check] " + json.dumps(rec, sort_keys=True), flush=True)


_fc1q8_check = _Fc1q8Check()


@dataclass
class _Routed:
    """Routed experts' input, kept from `begin_staged` to `run_staged_experts`."""

    hidden_states: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    pre_transform_trunc_size: int | None
    post_transform_trunc_size: int | None
    # Set when the side stream dispatched the tokens.
    tokens: DispatchedTokens | None = None
    # Whether the compute stream has yet to wait for that dispatch.
    dispatch_pending: bool = False
    # VLLM_NM4_MOE_MASK_PAD_CHECK: the unmasked routing, all-gathered.
    check: "mask_check.RouteCheck | None" = None


@dataclass
class _Combined:
    """Routed experts' output, kept from `run_staged_experts` to the finish."""

    output: torch.Tensor
    pre_transform_trunc_size: int | None
    post_transform_trunc_size: int | None
    # Set while the side stream reduce-scatters it into `output`: it must live
    # until the compute stream waits for that.
    fused_output: torch.Tensor | None = None


class StagedDispatch(NamedTuple):
    """`begin_staged`'s result, passed on to the later stages.

    The side stream may still read the routing inputs after `begin_staged`
    returns. Passed to the experts op, which waits for it, they keep inductor
    from reusing their memory before then.
    """

    dependency: torch.Tensor
    hidden_states: torch.Tensor
    router_logits: torch.Tensor
    # VLLM_NM4_FC1Q8_DP: the prequantized routed read, kept for the experts op.
    fc1_input_fp8: torch.Tensor | None = None


# One per device, shared by all layers, so their collectives keep their order.
_side_streams: dict[torch.device, torch.cuda.Stream] = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    side = _side_streams.get(device)
    if side is None:
        side = _side_streams[device] = torch.cuda.Stream(device)
    return side


def _launch_on_side_stream(
    device: torch.device, done: torch.cuda.Event, launch: Callable[[], _T]
) -> _T:
    """Run `launch` on the side stream and record `done` after it.

    The side stream first waits for the compute stream's work so far (marked
    with `done` too), so it never overtakes a compute-stream read of memory
    freed to it. Tensors both streams use stay referenced until the compute
    stream waits for `done`, which keeps this safe under CUDA graph capture
    (no `record_stream`).
    """
    side = _side_stream(device)
    done.record(current_stream())
    side.wait_event(done)
    with torch.cuda.stream(side):
        result = launch()
    done.record(side)
    return result


def _capturing_graph_piece() -> bool:
    """Whether a piecewise CUDA graph piece is being captured.

    A piece must join every stream it forks before it ends. A full CUDA graph
    is one capture of the whole forward pass, in runtime mode NONE or FULL.
    """
    return torch.cuda.is_current_stream_capturing() and in_piecewise_cudagraph()


class NemotronShortcutMoERunner(MoERunner):
    """`MoERunner` with the forward split into three caller-placed stages.

    Shared experts are not part of the runner: the caller runs them on its
    own input and passes their (unreduced) output to `finish_staged`.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.shared_experts is not None:
            raise ValueError("pass the shared experts output to finish_staged")
        if self.moe_config.is_sequence_parallel:
            raise NotImplementedError("staged MoE does not support sequence parallel")
        slots = 2 if self.enable_dbo else 1
        self._routed: list[_Routed | None] = [None] * slots
        self._combined: list[_Combined | None] = [None] * slots
        # VLLM_NM4_SIDECHAIN_EAGER: routing inputs whose side chain a piecewise
        # capture left for the mixer's eager op (sidechain.py), with the
        # prequantized routed read (VLLM_NM4_FC1Q8_DP) when there is one.
        self._deferred: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None
        ] = [None] * slots

    def _op_layer_name(self) -> _LayerNameType:
        # Always the real name: the shared "from_forward_context" counter
        # counts one call per MoE layer.
        return LayerName(self.layer_name) if _USE_LAYERNAME else self.layer_name

    @property
    def _slot(self) -> int:
        return dbo_current_ubatch_id() if self.enable_dbo else 0

    # The side stream's events, reused across forwards: the compute stream
    # waits for each before the next forward records it again.
    @cached_property
    def _dispatch_done(self) -> torch.cuda.Event:
        return torch.cuda.Event()

    @cached_property
    def _combine_done(self) -> torch.cuda.Event:
        return torch.cuda.Event()

    @property
    def overlaps_transport(self) -> bool:
        """Whether the dispatch and the combine run on the side stream.

        Only the all-gather/reduce-scatter transport, the one these experts
        use with DP. DBO overlaps it with the other microbatch instead, and
        PCP adds collectives outside the kernel.
        """
        kernel = self._quant_method.moe_kernel
        return (
            current_platform.is_cuda()
            and not self.enable_dbo
            and self.moe_config.pcp_size == 1
            and kernel is not None
            and isinstance(
                kernel.prepare_finalize, MoEPrepareAndFinalizeNaiveDPEPModular
            )
        )

    def begin_staged(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        fc1_input_fp8: torch.Tensor | None = None,
    ) -> StagedDispatch:
        """Route and dispatch `hidden_states`; returns the later stages' input.
        `fc1_input_fp8`: `hidden_states` already quantized for the routed input
        transform's static FP8 input (VLLM_NM4_RQ=fc1_q8)."""
        if fc1_input_fp8 is None:
            dependency = torch.ops.vllm.nemotron_shortcut_moe_begin(
                hidden_states, router_logits, self._op_layer_name()
            )
        else:
            dependency = torch.ops.vllm.nemotron_shortcut_moe_begin_q(
                hidden_states, fc1_input_fp8, router_logits, self._op_layer_name()
            )
        keep = fc1_input_fp8 if _FC1Q8_DP else None
        return StagedDispatch(dependency, hidden_states, router_logits, keep)

    def receive_staged(
        self, dispatch: StagedDispatch, projections: Sequence[torch.Tensor]
    ) -> StagedDispatch:
        """Wait for the dispatch if a piecewise CUDA graph piece is captured.

        Callers place this after `projections` and before the op that ends the
        piece (an attention or GDP op), so the dispatch still overlaps the
        projections. Otherwise the experts stage waits, after the whole mixer.
        """
        dependency = torch.ops.vllm.nemotron_shortcut_moe_receive(
            dispatch.dependency, list(projections), self._op_layer_name()
        )
        return StagedDispatch(
            dependency,
            dispatch.hidden_states,
            dispatch.router_logits,
            dispatch.fc1_input_fp8,
        )

    def run_staged_experts(
        self, dispatch: StagedDispatch, current_path_output: torch.Tensor
    ) -> torch.Tensor:
        """Run the routed experts after `current_path_output` is computed."""
        if dispatch.fc1_input_fp8 is not None:
            return torch.ops.vllm.nemotron_shortcut_moe_experts_q(
                dispatch.dependency,
                current_path_output,
                dispatch.hidden_states,
                dispatch.fc1_input_fp8,
                dispatch.router_logits,
                self._op_layer_name(),
            )
        return torch.ops.vllm.nemotron_shortcut_moe_experts(
            dispatch.dependency,
            current_path_output,
            dispatch.hidden_states,
            dispatch.router_logits,
            self._op_layer_name(),
        )

    def finish_staged(
        self,
        dependency: torch.Tensor,
        output_template: torch.Tensor,
        shared_output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reduce, transform and add the shared output.

        `output_template` gives the result's shape and dtype.
        """
        return torch.ops.vllm.nemotron_shortcut_moe_finish(
            dependency, output_template, shared_output, self._op_layer_name()
        )

    def finish_staged_split(
        self,
        dependency: torch.Tensor,
        output_template: torch.Tensor,
        shared_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`finish_staged` without the final add (VLLM_NM4_RQ=moe_add): returns
        (reduced shared output, transformed routed output); their bf16 sum is
        `finish_staged`'s result."""
        return torch.ops.vllm.nemotron_shortcut_moe_finish_split(
            dependency, output_template, shared_output, self._op_layer_name()
        )

    def begin_staged_routed(
        self,
        latent: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> StagedDispatch:
        """VLLM_NM4_SP: `begin_staged` with the routing already done (latent fc1, router,
        expert selection computed by nm4_sp_boundary, sp_resid.py)."""
        dependency = torch.ops.vllm.nemotron_shortcut_moe_begin_routed(
            latent, topk_weights, topk_ids, self._op_layer_name()
        )
        return StagedDispatch(dependency, latent, topk_weights)

    def finish_staged_latent(
        self,
        dependency: torch.Tensor,
        output_template: torch.Tensor,
    ) -> torch.Tensor:
        """VLLM_NM4_SP: the routed experts' unreduced latent output (no
        all-reduce, routed scale or fc2 transform: nm4_sp_boundary does them).
        `output_template`: the latent's shape and dtype."""
        return torch.ops.vllm.nemotron_shortcut_moe_finish_latent(
            dependency, output_template, self._op_layer_name()
        )

    def _begin_routed_impl(
        self,
        latent: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        slot = self._slot
        if self._routed[slot] is not None or self._combined[slot] is not None:
            raise RuntimeError(f"{self.layer_name}: a staged forward is pending")
        assert not self.overlaps_transport, "VLLM_NM4_SP needs the synchronous route"
        pre, post = getattr(self, "_sp_trunc", (None, None))
        self._routed[slot] = _Routed(latent, topk_weights, topk_ids, pre, post)
        return latent.new_empty(0)

    def _finish_latent_impl(self) -> torch.Tensor:
        slot = self._slot
        combined = self._combined[slot]
        if combined is None:
            raise RuntimeError(f"{self.layer_name}: run_staged_experts was not called")
        self._combined[slot] = None
        if combined.fused_output is not None:
            current_stream().wait_event(self._combine_done)
        output = combined.output
        if combined.pre_transform_trunc_size is not None:
            output = output[..., : combined.pre_transform_trunc_size]
        return output

    def _begin_impl(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        fc1_input_fp8: torch.Tensor | None = None,
    ) -> torch.Tensor:
        slot = self._slot
        if (
            self._routed[slot] is not None
            or self._combined[slot] is not None
            or self._deferred[slot] is not None
        ):
            raise RuntimeError(f"{self.layer_name}: a staged forward is pending")
        if self.overlaps_transport:
            assert fc1_input_fp8 is None or _FC1Q8_DP, (
                "fc1 prequant needs the synchronous route (or VLLM_NM4_FC1Q8_DP)"
            )
            logger.info_once(
                "Nemotron Shortcut MoE: all-gather and reduce-scatter run on a "
                "side stream, overlapped with the mixer and the shared experts"
            )
            if fc1_input_fp8 is not None:
                logger.info_once(
                    "VLLM_NM4_FC1Q8_DP: the side-stream route takes the "
                    "prequantized routed read (fc1_q8)"
                )
            if (
                _sidechain.ON
                and _sidechain.block_prefix(self.layer_name) is not None
                and _capturing_graph_piece()
            ):
                # Left out of this piece: the mixer's eager op runs it (receive).
                self._deferred[slot] = (hidden_states, router_logits, fc1_input_fp8)
                return hidden_states.new_empty(0)
            # The mixer reads neither the routing nor the dispatch. The
            # prequantized read (if any) stays referenced by the experts op.
            routed = _launch_on_side_stream(
                hidden_states.device,
                self._dispatch_done,
                lambda: self._route(
                    hidden_states,
                    router_logits,
                    dispatch=True,
                    fc1_input_fp8=fc1_input_fp8,
                ),
            )
            routed.dispatch_pending = True
        else:
            routed = self._route(
                hidden_states, router_logits, dispatch=False, fc1_input_fp8=fc1_input_fp8
            )
        self._routed[slot] = routed
        return hidden_states.new_empty(0)

    def _prequantized_input_transform(
        self, block_input: torch.Tensor, fc1_input_fp8: torch.Tensor
    ) -> torch.Tensor:
        """The routed input transform (latent fc1, static FP8) on an input the
        caller already quantized with the transform's input scale."""
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8StaticTensorSym,
        )

        transform = self.routed_input_transform
        assert transform is not None
        qa = QuantizedActivation(
            data=fc1_input_fp8,
            scale=transform.input_scale,
            orig_dtype=block_input.dtype,
            orig_shape=block_input.shape,
            quant_key=kFp8StaticTensorSym,
        )
        result = transform(qa)
        return result[0] if isinstance(result, tuple) else result

    def _route(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        dispatch: bool,
        fc1_input_fp8: torch.Tensor | None = None,
    ) -> _Routed:
        block_input = hidden_states
        if fc1_input_fp8 is None:
            hidden_states, _ = self.apply_routed_input_transform(hidden_states)
        else:
            hidden_states = self._prequantized_input_transform(
                block_input, fc1_input_fp8
            )
            if _FC1Q8_CHECK:
                ref, _ = self.apply_routed_input_transform(block_input)
                _fc1q8_check.add(hidden_states, ref, dispatch)
        # The block input sizes the final output: the transform returns to it.
        hidden_states, pre_trunc, post_trunc = self._maybe_pad_hidden_states(
            block_input, hidden_states
        )
        self.routed_experts._ensure_moe_quant_config_init()
        with self._sequence_parallel_context():
            hidden_states, router_logits, hidden_states_scale = self._maybe_dispatch(
                hidden_states, router_logits
            )
            # Only the PCP gather pre-quantizes, and only for monolithic kernels.
            assert hidden_states_scale is None
            topk_weights, topk_ids = self.router.select_experts(
                hidden_states=hidden_states,
                router_logits=router_logits,
                topk_indices_dtype=self._quant_method.topk_indices_dtype,
            )
            tokens = None
            if dispatch:
                kernel = self._quant_method.moe_kernel
                assert kernel is not None
                tokens = dispatch_tokens(
                    kernel, self.routed_experts, hidden_states, topk_weights, topk_ids
                )
            check = None
            if NM4_MOE_MASK_PAD:
                pad = nm4_moe_pad_rows(topk_ids.shape[0])
                if pad is not None:
                    logger.info_once(
                        "VLLM_NM4_MOE_MASK_PAD: DP / CUDA-graph padding rows are "
                        "routed to no expert (id -1, weight 0)"
                    )
                    if mask_check.CHECK and dispatch:
                        check = mask_check.on_route(
                            self, hidden_states, router_logits, topk_weights,
                            topk_ids, pad,
                        )
        return _Routed(
            hidden_states, topk_weights, topk_ids, pre_trunc, post_trunc, tokens,
            check=check,
        )

    def _capture_side_chain(
        self, slot: int
    ) -> tuple[torch.cuda.CUDAGraph, torch.cuda.Stream]:
        """Capture the deferred chain (routing, latent down-projection, dispatch) as
        a graph on the side stream; its outputs feed this forward's experts stage,
        which the next piece captures with their addresses."""
        deferred = self._deferred[slot]
        assert deferred is not None
        self._deferred[slot] = None
        hidden_states, router_logits, fc1_input_fp8 = deferred
        side = _side_stream(hidden_states.device)
        graph, routed = _sidechain.capture_graph(
            side,
            lambda: self._route(
                hidden_states,
                router_logits,
                dispatch=True,
                fc1_input_fp8=fc1_input_fp8,
            ),
        )
        # Joined by the eager op before the next piece starts.
        routed.dispatch_pending = False
        self._routed[slot] = routed
        return graph, side

    def _receive_impl(self) -> None:
        slot = self._slot
        deferred = self._deferred[slot]
        if deferred is not None and _capturing_graph_piece():
            # The block's mixer op comes next: it captures the chain as a graph of
            # its own and replays it beside itself (sidechain.region).
            hidden_states = deferred[0]
            _sidechain.arm(
                hidden_states.device,
                _sidechain.block_prefix(self.layer_name),
                hidden_states.shape[0],
                lambda: self._capture_side_chain(slot),
                lambda: None,
            )
            return
        routed = self._routed[slot]
        if routed is None:
            raise RuntimeError(f"{self.layer_name}: begin_staged was not called")
        if routed.dispatch_pending and _capturing_graph_piece():
            current_stream().wait_event(self._dispatch_done)
            routed.dispatch_pending = False

    def _experts_impl(self, dependency: torch.Tensor) -> torch.Tensor:
        slot = self._slot
        if self._deferred[slot] is not None:
            # No eager op took the chain (no mixer between the stages, or no hooked
            # op): run it here, in this piece, as begin_staged would have.
            hidden_states, router_logits, fc1_input_fp8 = self._deferred[slot]
            self._deferred[slot] = None
            _sidechain.disarm(
                hidden_states.device, _sidechain.block_prefix(self.layer_name)
            )
            routed = _launch_on_side_stream(
                hidden_states.device,
                self._dispatch_done,
                lambda: self._route(
                    hidden_states,
                    router_logits,
                    dispatch=True,
                    fc1_input_fp8=fc1_input_fp8,
                ),
            )
            routed.dispatch_pending = True
            self._routed[slot] = routed
        routed = self._routed[slot]
        if routed is None:
            raise RuntimeError(f"{self.layer_name}: begin_staged was not called")
        self._routed[slot] = None
        with self._sequence_parallel_context():
            if routed.tokens is None:
                combined = self._run_experts(routed)
            else:
                combined = self._run_dispatched_experts(routed, routed.tokens)
        self._combined[slot] = combined
        return torch.empty_like(dependency)

    def _run_experts(self, routed: _Routed) -> _Combined:
        output = self.routed_experts.forward_modular(
            x=routed.hidden_states,
            topk_weights=routed.topk_weights,
            topk_ids=routed.topk_ids,
        )
        if isinstance(output, UnfinalizedMoEOutput):
            raise NotImplementedError("staged MoE needs a finalized output")
        output = self._maybe_combine(None, output)
        assert isinstance(output, torch.Tensor)
        return _Combined(
            output, routed.pre_transform_trunc_size, routed.post_transform_trunc_size
        )

    def _run_dispatched_experts(
        self, routed: _Routed, tokens: DispatchedTokens
    ) -> _Combined:
        if routed.dispatch_pending:
            current_stream().wait_event(self._dispatch_done)
        kernel = self._quant_method.moe_kernel
        assert kernel is not None
        fused_output = run_experts(
            kernel, self.routed_experts, tokens, self.routed_experts.activation
        )
        if routed.check is not None:
            mask_check.on_experts(
                kernel.fused_experts, self.routed_experts, tokens, fused_output,
                routed.check,
            )
        output = fused_output.new_empty(tokens.output_shape)
        # The caller's shared experts overlap the reduce-scatter.
        _launch_on_side_stream(
            output.device,
            self._combine_done,
            lambda: combine_tokens(kernel, tokens, fused_output, output),
        )
        return _Combined(
            output,
            routed.pre_transform_trunc_size,
            routed.post_transform_trunc_size,
            fused_output,
        )

    def _finish_impl(
        self, shared_output: torch.Tensor | None, split: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        slot = self._slot
        combined = self._combined[slot]
        if combined is None:
            raise RuntimeError(f"{self.layer_name}: run_staged_experts was not called")
        self._combined[slot] = None
        if combined.fused_output is not None:
            current_stream().wait_event(self._combine_done)
        # The same steps as MoERunner.forward after its custom op.
        output = combined.output
        if combined.pre_transform_trunc_size is not None:
            output = output[..., : combined.pre_transform_trunc_size]
        output, reduced = self._maybe_reduce_routed_output_before_transform(
            output, self._fused_output_is_reduced
        )
        shared_output = self._maybe_reduce_shared_expert_output(shared_output, reduced)
        shared_output, output = self._maybe_apply_routed_scale_to_output(
            shared_output, output
        )
        output = self.apply_routed_output_transform(output)
        if split:
            # moe_add: both parts are final (no late all-reduce of their sum
            # follows), the caller adds them.
            cfg = self.moe_config
            assert shared_output is not None
            assert (
                reduced
                or cfg.is_sequence_parallel
                or cfg.skip_final_all_reduce
                or (cfg.tp_size == 1 and cfg.ep_size == 1)
            ), "moe_add needs reduced MoE parts"
            t = combined.post_transform_trunc_size
            if t is not None:
                shared_output = shared_output[..., :t].contiguous()
                output = output[..., :t].contiguous()
            return shared_output, output
        if shared_output is not None:
            output = shared_output + output
        return self._maybe_reduce_final_output(
            output, combined.post_transform_trunc_size, reduced
        )


def _runner(layer_name: _LayerNameType) -> NemotronShortcutMoERunner:
    runner = get_layer_from_name(_resolve_layer_name(layer_name))
    assert isinstance(runner, NemotronShortcutMoERunner)
    return runner


def _begin(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return _runner(layer_name)._begin_impl(hidden_states, router_logits)


def _begin_fake(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return hidden_states.new_empty(0)


def _begin_q(
    hidden_states: torch.Tensor,
    fc1_input_fp8: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return _runner(layer_name)._begin_impl(hidden_states, router_logits, fc1_input_fp8)


def _begin_q_fake(
    hidden_states: torch.Tensor,
    fc1_input_fp8: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return hidden_states.new_empty(0)


def _experts_q(
    dependency: torch.Tensor,
    current_path_output: torch.Tensor,
    hidden_states: torch.Tensor,
    fc1_input_fp8: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    # _experts with the prequantized routed read as one more keep-alive input
    # (VLLM_NM4_FC1Q8_DP: the side-stream route reads it).
    return _runner(layer_name)._experts_impl(dependency)


def _experts_q_fake(
    dependency: torch.Tensor,
    current_path_output: torch.Tensor,
    hidden_states: torch.Tensor,
    fc1_input_fp8: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return torch.empty_like(dependency)


def _receive(
    dependency: torch.Tensor,
    projections: list[torch.Tensor],
    layer_name: _LayerNameType,
) -> torch.Tensor:
    # `projections` is only an ordering input.
    _runner(layer_name)._receive_impl()
    return torch.empty_like(dependency)


def _receive_fake(
    dependency: torch.Tensor,
    projections: list[torch.Tensor],
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return torch.empty_like(dependency)


def _experts(
    dependency: torch.Tensor,
    current_path_output: torch.Tensor,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    # Only `dependency` is read: `current_path_output` orders the op after the
    # mixer, and the routing inputs stay alive while the side stream reads them.
    return _runner(layer_name)._experts_impl(dependency)


def _experts_fake(
    dependency: torch.Tensor,
    current_path_output: torch.Tensor,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return torch.empty_like(dependency)


def _finish(
    dependency: torch.Tensor,
    output_template: torch.Tensor,
    shared_output: torch.Tensor | None,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    output = _runner(layer_name)._finish_impl(shared_output)
    # The fake returns the template's dtype; keep the real op to it.
    return output.to(output_template.dtype)


def _finish_fake(
    dependency: torch.Tensor,
    output_template: torch.Tensor,
    shared_output: torch.Tensor | None,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return torch.empty_like(output_template)


def _finish_split(
    dependency: torch.Tensor,
    output_template: torch.Tensor,
    shared_output: torch.Tensor,
    layer_name: _LayerNameType,
) -> tuple[torch.Tensor, torch.Tensor]:
    shared, output = _runner(layer_name)._finish_impl(shared_output, split=True)
    if shared is shared_output:  # not reduced here (TP 1): never alias an input
        shared = shared.clone()
    return shared.to(output_template.dtype), output.to(output_template.dtype)


def _finish_split_fake(
    dependency: torch.Tensor,
    output_template: torch.Tensor,
    shared_output: torch.Tensor,
    layer_name: _LayerNameType,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(output_template), torch.empty_like(output_template)


def _begin_routed(
    latent: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return _runner(layer_name)._begin_routed_impl(latent, topk_weights, topk_ids)


def _begin_routed_fake(
    latent: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return latent.new_empty(0)


def _finish_latent(
    dependency: torch.Tensor,
    output_template: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    latent = _runner(layer_name)._finish_latent_impl()
    return latent.to(output_template.dtype).contiguous()


def _finish_latent_fake(
    dependency: torch.Tensor,
    output_template: torch.Tensor,
    layer_name: _LayerNameType,
) -> torch.Tensor:
    return torch.empty_like(output_template)


direct_register_custom_op(
    op_name="nemotron_shortcut_moe_begin",
    op_func=_begin,
    fake_impl=_begin_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_begin_routed",
    op_func=_begin_routed,
    fake_impl=_begin_routed_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_finish_latent",
    op_func=_finish_latent,
    fake_impl=_finish_latent_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_receive",
    op_func=_receive,
    fake_impl=_receive_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_experts",
    op_func=_experts,
    fake_impl=_experts_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_experts_q",
    op_func=_experts_q,
    fake_impl=_experts_q_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_finish",
    op_func=_finish,
    fake_impl=_finish_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_begin_q",
    op_func=_begin_q,
    fake_impl=_begin_q_fake,
)
direct_register_custom_op(
    op_name="nemotron_shortcut_moe_finish_split",
    op_func=_finish_split,
    fake_impl=_finish_split_fake,
)
