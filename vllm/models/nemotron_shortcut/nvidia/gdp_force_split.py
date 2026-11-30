# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The forward bench's forced prefill checkpoint split. Core's mamba checkpoint
module reads the flag (VLLM_NM4_GDP_FORCE_SPLIT); the GDN metadata builder calls
this only when it is set."""
import torch

from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointMetadata,
    _gather_checkpoint_state_indices,
)
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import CommonAttentionMetadata


def forced_prefill_checkpoint(
    m: CommonAttentionMetadata, request_rows: list[int], every: int
) -> "MambaPrefillCheckpointMetadata | None":
    """The VLLM_NM4_GDP_FORCE_SPLIT checkpoint (bench only, see above)."""
    all_query_lens = m.query_start_loc_cpu.diff().tolist()
    query_lens = [all_query_lens[row] for row in request_rows]
    offsets = [every * ((n - 1) // every) if n > every else 0 for n in query_lens]
    if not any(offsets):
        return None
    device = m.query_start_loc.device
    rows = async_tensor_h2d(request_rows, dtype=torch.int64, device=device)
    cols = async_tensor_h2d([-1] * len(request_rows), dtype=torch.int64, device=device)
    return MambaPrefillCheckpointMetadata(
        async_tensor_h2d(offsets, dtype=torch.int32, device=device),
        _gather_checkpoint_state_indices(m.block_table_tensor, rows, cols),
        offsets=offsets,
        query_lens=query_lens,
        request_rows=rows,
        block_cols=cols,
    )
