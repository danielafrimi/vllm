# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_NM4_GDP_FRV_SLOTS=2 on the scheduler side (FRV's capacity stage): an
align-mode Mamba group with 1 draft-state block (FRV's two
GDP state slots per request) against num_speculative_tokens = 5 blocks, under
MTP-5 decode steps with random acceptance across block boundaries.

FRV's verify reads and writes the running state column r (snapshot) and r + 1
(records); its align pre-copy reads the previous step's columns src and src + 1
and writes the new running column; its postprocess writes the boundary column.
Each must be a live block of the request when the worker runs, and the record
block must be private and unhashed. The request holds exactly 4 state blocks
fewer, and prefix caching keeps the same boundary states (the next turn hits
the same length). The two runs see the same tokens and acceptances.
"""

import random
from math import lcm

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.request import Request

from .utils import new_kv_cache_group

pytestmark = pytest.mark.cpu_test

HASH_BLOCK_SIZE = 16
MAMBA_BLOCK = 32
DRAFTS = 5
NUM_BLOCKS = 600


@pytest.fixture(autouse=True)
def _none_hash():
    init_none_hash(sha256)


@pytest.fixture(params=[False, True], ids=["plain", "served"])
def served_flags(request, monkeypatch) -> bool:
    """r11b's prefix-cache parts: keystone hold + fix v2 protection, or none."""
    for name in (
        "VLLM_MAMBA_HOLD_PROMPT_CHECKPOINT",
        "VLLM_MAMBA_PROTECT_RESUME_STATE",
        "VLLM_MAMBA_PROTECT_RESUME_ATTN",
    ):
        monkeypatch.setenv(name, str(int(request.param)))
    return request.param


def _manager(num_spec_blocks: int, retention_interval: int | None) -> KVCacheManager:
    attn = new_kv_cache_group(
        ["attn"],
        AttentionSpec(
            block_size=HASH_BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
    )
    mamba = new_kv_cache_group(
        ["mamba"],
        MambaManager.layer_config(
            MambaSpec(block_size=MAMBA_BLOCK, shapes=((1, 1),), dtypes=(torch.float32,)),
            enable_prefix_caching=True,
            num_speculative_blocks=num_spec_blocks,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=MAMBA_BLOCK,
        ),
    )
    config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[attn, mamba],
        prefix_cache_retention_interval=retention_interval,
    )
    return KVCacheManager(
        config,
        max_model_len=8192,
        scheduler_block_size=lcm(HASH_BLOCK_SIZE, MAMBA_BLOCK),
        hash_block_size=HASH_BLOCK_SIZE,
        enable_caching=True,
        num_hash_lookahead_tokens=1,
    )


def _mamba(manager: KVCacheManager) -> MambaManager:
    (mamba,) = [
        m
        for m in manager.coordinator.single_type_managers
        if isinstance(m, MambaManager)
    ]
    return mamba


def _request(request_id: str, tokens: list[int]) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=4096),
        pooling_params=None,
        block_hasher=get_request_block_hasher(HASH_BLOCK_SIZE, sha256, 1),
    )


def _end_step(manager: KVCacheManager) -> None:
    manager.new_step_starts()
    _, retained = manager.take_kv_cache_block_copies()
    manager.block_pool.free_blocks(retained)


def _run(num_spec_blocks: int, seed: int, retention_interval: int | None):
    """One request: prefill, then MTP-5 verify steps. Returns per step (running
    column, state blocks held) and the next turn's hit length."""
    rng = random.Random(seed)
    prompt_len = rng.randrange(MAMBA_BLOCK + 3, 4 * MAMBA_BLOCK)
    tokens = [rng.randrange(1, 30000) for _ in range(prompt_len)]
    manager = _manager(num_spec_blocks, retention_interval)
    mamba = _mamba(manager)
    req = _request("r", tokens)
    computed, num_computed, _ = manager.get_computed_blocks(req)
    assert num_computed == 0
    assert manager.allocate_slots(
        req, prompt_len, num_computed, computed, num_lookahead_tokens=DRAFTS
    )
    req.num_computed_tokens = prompt_len
    _end_step(manager)
    cap = 2 + num_spec_blocks + 1  # max_allocated_blocks_per_request
    trace = []
    prev = None
    for _ in range(rng.randrange(30, 70)):
        c = req.num_computed_tokens
        assert manager.allocate_slots(req, 1 + DRAFTS, num_lookahead_tokens=DRAFTS)
        row = mamba.req_to_blocks[req.request_id]
        r = (c + DRAFTS) // MAMBA_BLOCK  # the worker's (seq_len - 1) // B
        assert len(row) >= r + 1 + num_spec_blocks
        snap, rec = row[r], row[r + 1]
        assert not snap.is_null and not rec.is_null
        # FRV writes this step's records here: private scratch, never hashed.
        assert rec.block_hash is None and rec.ref_cnt == 1
        if prev is not None and prev[0] != r:
            src, src_snap, src_rec = prev
            assert r == src + 1
            # Pre-copy: replay(row[src], records of row[src + 1]) -> row[r],
            # in place on the old record block.
            assert row[src] is src_snap and not src_snap.is_null
            assert row[src + 1] is src_rec and row[r] is src_rec
        held = sum(1 for b in row if not b.is_null)
        assert held <= cap
        trace.append((r, held))
        prev = (r, snap, rec)
        accepted = rng.randint(1, DRAFTS + 1)
        for _ in range(accepted):
            req.append_output_token_ids(rng.randrange(1, 30000))
        req.num_computed_tokens += accepted
        _end_step(manager)
        # The boundary column the postprocess wrote is the request's until the
        # scheduler retires it; it is hashed once complete (cache_blocks).
    manager.free(req)
    assert manager.block_pool.get_num_free_blocks() == NUM_BLOCKS - 1
    follow = _request("r-next", list(req.all_token_ids) + [7] * 40)
    _, hit, _ = manager.get_computed_blocks(follow)
    return trace, hit


@pytest.mark.parametrize("retention_interval", [None, 0], ids=["dense", "sparse"])
@pytest.mark.parametrize("seed", range(6))
def test_two_slots_keep_frv_columns_live(served_flags, seed, retention_interval):
    trace1, hit1 = _run(1, seed, retention_interval)
    trace5, hit5 = _run(DRAFTS, seed, retention_interval)
    # Same running columns; exactly the 4 draft-state blocks fewer at every step.
    assert [r for r, _ in trace1] == [r for r, _ in trace5]
    assert [h5 - h1 for (_, h1), (_, h5) in zip(trace1, trace5)] == [4] * len(trace1)
    assert len({r for r, _ in trace1}) > 2, "no block boundary crossed"
    # Prefix caching keeps the same boundary states.
    assert hit1 == hit5


def test_per_request_accounting():
    """What the KV config, the startup concurrency line and the DP router's page
    model (kv_page_model) see per request and Mamba group: 2 + K + 1."""
    for k, want in ((DRAFTS, 8), (1, 4)):
        config = new_kv_cache_group(
            ["mamba"],
            MambaManager.layer_config(
                MambaSpec(block_size=6144, shapes=((1, 1),), dtypes=(torch.float32,)),
                enable_prefix_caching=True,
                num_speculative_blocks=k,
                num_prefill_checkpoint_blocks=1,
                prefill_checkpoint_alignment=1536,
            ),
        ).manager_config
        assert MambaManager.max_allocated_blocks_per_request(config, 6144, False, None) == want
        # Block-table rows: one column per 6,144 tokens of max_len plus K.
        assert (
            MambaManager.max_num_blocks_per_req(config, 6144, False, None, 1048576)
            == 171 + k
        )
