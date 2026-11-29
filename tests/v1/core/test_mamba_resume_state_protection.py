# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MAMBA_PROTECT_RESUME_STATE: keep a running request's previous resume
state out of LRU eviction.

With VLLM_MAMBA_HOLD_PROMPT_CHECKPOINT a request holds one Mamba state: the
state it resumed from until its own prompt boundary is registered, then that
boundary. A client that re-renders the tail of the previous prompt makes the
next turn diverge just before that boundary whenever the prompt had only just
crossed a hash unit; the next turn then needs the older resume state, which
the hold released into the LRU free queue and churn recycles during a long
turn, so the hit falls back far. Protection gives that block a second chance
in `BlockPool.get_new_blocks` until the request is freed. The block stays
free and allocatable: free counts, tables and estimates do not change.
"""

import itertools

import pytest
import torch

from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec

from .test_mamba_boundary_snapshot_lifetime import (
    HASH_BLOCK_SIZE,
    NUM_BLOCKS,
    _churn,
    _decode,
    _make_manager,
    _make_request,
    _prefill,
    _snapshot,
)
from .utils import new_kv_cache_group

pytestmark = pytest.mark.cpu_test

_tokens = itertools.count(500_000)


@pytest.fixture(autouse=True)
def _none_hash():
    init_none_hash(sha256)


@pytest.fixture(autouse=True)
def _hold_on(monkeypatch):
    monkeypatch.setenv("VLLM_MAMBA_HOLD_PROMPT_CHECKPOINT", "1")


def _turns(manager: KVCacheManager, protect: bool, num_spec: int):
    """Turn 0 (70 tokens) and turn 1 (+40, resumes at 64, boundary 96, long
    decode under churn), then turn 2 whose re-rendered tail diverges at 91,
    before turn 1's boundary. Returns turn 2's hit and the free counts seen."""
    manager.block_pool.protect_resume_states = protect
    pool = manager.block_pool
    free_counts = []
    prompt0 = [next(_tokens) for _ in range(70)]
    turn0 = _make_request(manager, "t0", prompt0)
    _prefill(manager, turn0, [70])
    _decode(manager, turn0, 5)
    manager.free(turn0)
    prompt1 = prompt0 + [next(_tokens) for _ in range(40)]
    turn1 = _make_request(manager, "t1", prompt1)
    _, hit1, _ = manager.get_computed_blocks(turn1)
    assert hit1 == 64
    _prefill(manager, turn1, [len(prompt1) - hit1])
    resume = _snapshot(manager, 64)
    _snapshot(manager, 96)
    assert (pool._protected.get(resume.block_id) is resume) == protect
    free_counts.append(pool.get_num_free_blocks())
    _decode(manager, turn1, 20)
    _churn(manager)
    free_counts.append(pool.get_num_free_blocks())
    manager.free(turn1)
    assert not pool._protected
    assert pool.get_num_free_blocks() == NUM_BLOCKS - 1
    prompt2 = prompt1[:91] + [next(_tokens) for _ in range(30)]
    turn2 = _make_request(manager, "t2", prompt2)
    _, hit2, _ = manager.get_computed_blocks(turn2)
    return hit2, free_counts


@pytest.mark.parametrize("num_spec", [0, 2])
def test_resume_state_survives_churn_for_a_rerendered_next_turn(num_spec):
    off = _turns(
        _make_manager(num_speculative_blocks=num_spec, prefill_checkpoint=True),
        protect=False,
        num_spec=num_spec,
    )
    on = _turns(
        _make_manager(num_speculative_blocks=num_spec, prefill_checkpoint=True),
        protect=True,
        num_spec=num_spec,
    )
    # Off: churn recycled the resume state; the next turn falls back past it.
    assert off[0] < 64
    # On: the next turn resumes where turn 1 resumed.
    assert on[0] == 64
    # Protection never changes what counts as free.
    assert on[1] == off[1]


def test_protected_blocks_are_reused_last_and_never_block_allocation():
    manager = _make_manager()
    pool = manager.block_pool
    prompt = [next(_tokens) for _ in range(70)]
    request = _make_request(manager, "r", prompt)
    _prefill(manager, request, [70])
    manager.free(request)
    cached = [b for b in pool.blocks if b.block_hash is not None and b.ref_cnt == 0]
    assert cached
    for block in cached:
        pool.protect(block)
    num_free = pool.get_num_free_blocks()
    first = pool.get_new_blocks(num_free - len(cached))
    assert not any(b in cached for b in first)
    assert all(b.block_hash is not None for b in cached)
    rest = pool.get_new_blocks(len(cached))
    assert sorted(b.block_id for b in rest) == sorted(b.block_id for b in cached)
    assert not pool._protected
    assert pool.get_num_free_blocks() == 0


def test_flag_off_leaves_the_pool_untouched():
    manager = _make_manager(prefill_checkpoint=True)
    assert manager.block_pool.protect_resume_states is False
    hit, _ = _turns(manager, protect=False, num_spec=0)
    assert not manager.block_pool._protected


WIDE_BLOCK = 4 * HASH_BLOCK_SIZE


def _make_wide_manager(num_spec: int) -> KVCacheManager:
    """The served DP4 layout in miniature: attention and Mamba blocks of four
    hash units each, hits on the hash grid (sub-block keys), the prompt
    checkpoint at a chunk end (no internal checkpoint)."""
    attn = new_kv_cache_group(
        ["attn"],
        AttentionSpec(
            block_size=WIDE_BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
    )
    mamba = new_kv_cache_group(
        ["mamba"],
        MambaManager.layer_config(
            MambaSpec(block_size=WIDE_BLOCK, shapes=((1, 1),), dtypes=(torch.float32,)),
            enable_prefix_caching=True,
            num_speculative_blocks=num_spec,
        ),
    )
    config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[attn, mamba],
        prefix_cache_retention_interval=0,
    )
    return KVCacheManager(
        config,
        max_model_len=4096,
        scheduler_block_size=WIDE_BLOCK,
        hash_block_size=HASH_BLOCK_SIZE,
        enable_caching=True,
        num_hash_lookahead_tokens=int(num_spec > 0),
    )


def _same_block_turns(protect_states: bool, protect_attn: bool, num_spec: int):
    """Turn 0 (90 tokens, checkpoint 80 inside attention block 1), turn 1
    (+8, resumes at 80 with a copy-on-write of block 1, checkpoint 96, long
    decode under churn), then turn 2 whose re-rendered tail diverges at 95:
    below turn 1's checkpoint and inside the block that holds 80. Returns
    turn 2's hit and the free counts seen during turn 1."""
    manager = _make_wide_manager(num_spec)
    pool = manager.block_pool
    pool.protect_resume_states = protect_states
    pool.protect_resume_attn = protect_attn
    prompt0 = [next(_tokens) for _ in range(90)]
    turn0 = _make_request(manager, "t0", prompt0)
    _prefill(manager, turn0, [80, 10])
    _decode(manager, turn0, 3)
    manager.free(turn0)
    prompt1 = prompt0 + [next(_tokens) for _ in range(8)]
    turn1 = _make_request(manager, "t1", prompt1)
    _, hit1, _ = manager.get_computed_blocks(turn1)
    assert hit1 == 80
    _prefill(manager, turn1, [16, 2])
    free_counts = [pool.get_num_free_blocks()]
    _decode(manager, turn1, 20)
    _churn(manager)
    free_counts.append(pool.get_num_free_blocks())
    manager.free(turn1)
    assert not pool._protected and not pool._protect_counts
    prompt2 = prompt1[:95] + [next(_tokens) for _ in range(30)]
    turn2 = _make_request(manager, "t2", prompt2)
    _, hit2, _ = manager.get_computed_blocks(turn2)
    return hit2, free_counts


@pytest.mark.parametrize("num_spec", [0, 2])
def test_same_block_rerender_needs_the_attention_resume_key(num_spec):
    off = _same_block_turns(False, False, num_spec)
    states = _same_block_turns(True, False, num_spec)
    both = _same_block_turns(True, True, num_spec)
    # Off and Mamba-state protection alone: the attention key at 80 lived only
    # on turn 0's block, recycled by churn while turn 1 ran; full attention
    # blocks reach 64, where no Mamba state was kept: a deep fallback.
    assert off[0] < 64 and states[0] < 64
    # Both protected: turn 2 resumes where turn 1 resumed.
    assert both[0] == 80
    # Protection never changes what counts as free.
    assert both[1] == off[1] == states[1]


def test_protection_is_counted_per_request():
    manager = _make_manager()
    pool = manager.block_pool
    request = _make_request(manager, "r", [next(_tokens) for _ in range(70)])
    _prefill(manager, request, [70])
    manager.free(request)
    block = next(b for b in pool.blocks if b.block_hash is not None)
    pool.protect(block)
    pool.protect(block)
    pool.unprotect(block, to_tail=True)
    assert pool._protected.get(block.block_id) is block
    pool.unprotect(block, to_tail=True)
    assert not pool._protected and not pool._protect_counts
