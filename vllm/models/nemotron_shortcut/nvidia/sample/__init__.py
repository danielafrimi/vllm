# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fast top-p for the sampler: the tile-parallel top-p (the same bits as the
monolithic kernel) and top-p read straight from BF16 logits. Importing this
package fills the registration slots of core's top-k / top-p module, so the
sampler and the profile run's warm-up use them in every process that loads the
model."""
from vllm.logger import init_logger
from vllm.models.nemotron_shortcut.nvidia.sample import top_p_bf16, topp_fast_triton
from vllm.v1.sample.ops import topk_topp_triton as _slots

_slots._topp_fast = topp_fast_triton
_slots._topp_bf16 = top_p_bf16
init_logger(__name__).info(
    "Fast top-p registered: %s (BF16 input: %s)",
    topp_fast_triton.__name__,
    top_p_bf16.ENABLED,
)
