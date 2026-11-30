# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-p straight from BF16 logits (with the tile-parallel top-p).

When top-p is the only processing the rows need, the tile-parallel top-p
reads the BF16 logits as they are and writes the masked FP32 logits to a new
buffer. That gives the same bits as the sampler's FP32 copy followed by the
unchanged pipeline: BF16 -> FP32 is exact and every load in the path is
upcast.
"""

from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.v1.sample.ops import topk_topp_triton as tt
from vllm.models.nemotron_shortcut.nvidia.sample import topp_fast_triton as tf
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.sample.sampler import Sampler

ENABLED = tf.BF16_IN and tf.ENABLED


def apply(
    sampler: "Sampler",
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    idx_mapping_np: np.ndarray,
) -> torch.Tensor | None:
    """The masked FP32 logits, or None: take the sampler's usual path."""
    if (
        logits.dtype != torch.bfloat16
        or logits.device.type != "cuda"
        or logits.ndim != 2
        or logits.stride(1) != 1
        or logits.shape[0] <= tt._SPLIT_MAX_BATCH
        or not tf.supported(logits)
    ):
        return None
    # Every other step of apply_sampling_params must be a no-op here.
    for processor in sampler.logits_processors:
        if isinstance(processor, LogitBiasState):
            if np.any(processor.use_logit_bias[idx_mapping_np]):
                return None
        elif isinstance(processor, PenaltiesState):
            if np.any(processor.use_penalty[idx_mapping_np]):
                return None
        elif isinstance(processor, BadWordsState):
            if int(processor.num_bad_words.np[idx_mapping_np].max()) != 0:
                return None
        else:
            return None
    tb = sampler.thinking_budget_state
    if tb.enabled and np.any(tb.use_thinking_budget[idx_mapping_np]):
        return None
    states = sampler.sampling_states
    temp_np = states.temperature.np[idx_mapping_np]
    if not np.all((temp_np == 0.0) | (temp_np == 1.0)):
        return None
    if not np.all(states.min_p.np[idx_mapping_np] == 0.0):
        return None
    top_k, top_p, _ = states.get_top_k_top_p(
        expanded_idx_mapping, idx_mapping_np, logits.shape[-1]
    )
    if top_k is not None or top_p is None:
        return None
    out = torch.empty_like(logits, dtype=torch.float32)
    # The sigma table is taken in FP32 (out's dtype), as the FP32 path does.
    tf.apply_top_p_monolithic(logits, top_p.to(torch.float32), float("-inf"), out=out)
    return out
