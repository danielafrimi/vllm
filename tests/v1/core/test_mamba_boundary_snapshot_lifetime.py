# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lifetime of a hybrid request's reusable Mamba prompt-boundary state.

A hybrid (attention + Mamba align) prefix-cache hit is the minimum over groups,
and its Mamba side is a single state block. Align mode frees that block a step
into decode while the request's attention blocks stay referenced, so under
allocation pressure the next turn finds every attention block and no state, and
recomputes the whole prompt. With VLLM_MAMBA_HOLD_PROMPT_CHECKPOINT (a port of
vllm-project/vllm#61282) the block stays referenced until the request is freed
and is the last of the request's blocks to reach the free queue. Off (the
default), nothing changes.
"""

import itertools
from math import lcm

import pytest
import torch

import vllm.envs as envs
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    get_group_id,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.request import Request

from .utils import new_kv_cache_group

pytestmark = pytest.mark.cpu_test

HASH_BLOCK_SIZE = 16
NUM_BLOCKS = 48
CHURN_PROMPT_LEN = 8 * HASH_BLOCK_SIZE
CHURN_REQUESTS = 24  # cycles the pool several times

_token_ids = itertools.count(1000)


@pytest.fixture(autouse=True)
def _none_hash():
    init_none_hash(sha256)


@pytest.fixture(params=[False, True], ids=["off", "hold"])
def hold(request, monkeypatch) -> bool:
    monkeypatch.setenv("VLLM_MAMBA_HOLD_PROMPT_CHECKPOINT", str(int(request.param)))
    return request.param


def _make_manager(
    mamba_block_size: int = HASH_BLOCK_SIZE,
    *,
    mamba_first: bool = False,
    retention_interval: int | None = 0,
    num_speculative_blocks: int = 0,
    prefill_checkpoint: bool = False,
    num_blocks: int = NUM_BLOCKS,
) -> KVCacheManager:
    attn = new_kv_cache_group(
        ["attn"],
        AttentionSpec(
            block_size=HASH_BLOCK_SIZE,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        ),
    )
    mamba = new_kv_cache_group(
        ["mamba"],
        MambaManager.layer_config(
            MambaSpec(
                block_size=mamba_block_size,
                shapes=((1, 1),),
                dtypes=(torch.float32,),
            ),
            enable_prefix_caching=True,
            num_speculative_blocks=num_speculative_blocks,
            num_prefill_checkpoint_blocks=int(prefill_checkpoint),
            prefill_checkpoint_alignment=(
                mamba_block_size if prefill_checkpoint else None
            ),
        ),
    )
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[mamba, attn] if mamba_first else [attn, mamba],
        prefix_cache_retention_interval=retention_interval,
    )
    return KVCacheManager(
        config,
        max_model_len=4096,
        scheduler_block_size=lcm(HASH_BLOCK_SIZE, mamba_block_size),
        hash_block_size=HASH_BLOCK_SIZE,
        enable_caching=True,
        # MTP-style drafters hash one token ahead.
        num_hash_lookahead_tokens=int(num_speculative_blocks > 0),
    )


def _make_request(manager: KVCacheManager, request_id: str, prompt: list[int]):
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(max_tokens=64),
        pooling_params=None,
        block_hasher=get_request_block_hasher(
            HASH_BLOCK_SIZE, sha256, manager.block_pool.num_hash_lookahead_tokens
        ),
    )


def _num_spec(manager: KVCacheManager) -> int:
    (mamba,) = _mamba_managers(manager)
    return mamba.num_speculative_blocks


def _release_cow_copies(manager: KVCacheManager) -> None:
    """The scheduler's release of CoW endpoints once the copy has run."""
    _, retained = manager.take_kv_cache_block_copies()
    manager.block_pool.free_blocks(retained)


def _end_step(manager: KVCacheManager) -> None:
    manager.new_step_starts()
    _release_cow_copies(manager)


def _prefill(manager: KVCacheManager, request: Request, chunks: list[int]) -> None:
    computed, num_computed, _ = manager.get_computed_blocks(request)
    for i, chunk in enumerate(chunks):
        blocks = manager.allocate_slots(
            request,
            chunk,
            num_computed if i == 0 else 0,
            computed if i == 0 else None,
            num_lookahead_tokens=_num_spec(manager),
        )
        assert blocks is not None
        # The scheduler commits the hit together with the first chunk.
        request.num_computed_tokens += chunk + (num_computed if i == 0 else 0)
        _end_step(manager)


def _decode(manager: KVCacheManager, request: Request, num_steps: int) -> None:
    for _ in range(num_steps):
        request.append_output_token_ids(next(_token_ids))
        blocks = manager.allocate_slots(
            request, 1, num_lookahead_tokens=_num_spec(manager)
        )
        assert blocks is not None
        request.num_computed_tokens += 1
        _end_step(manager)


def _churn(manager: KVCacheManager) -> None:
    """Admit and finish unrelated requests; each allocation pops the head of
    the free queue, so anything parked there is recycled."""
    for i in range(CHURN_REQUESTS):
        prompt = [next(_token_ids) for _ in range(CHURN_PROMPT_LEN)]
        other = _make_request(manager, f"other-{i}", prompt)
        _prefill(manager, other, [CHURN_PROMPT_LEN])
        manager.free(other)


def _mamba_managers(manager: KVCacheManager) -> list[MambaManager]:
    return [
        m
        for m in manager.coordinator.single_type_managers
        if isinstance(m, MambaManager)
    ]


def _group_id(manager: KVCacheManager, mamba: bool) -> int:
    for m in manager.coordinator.single_type_managers:
        if isinstance(m, MambaManager) == mamba:
            return m.kv_cache_group_id
    raise AssertionError(mamba)


def _snapshot(manager: KVCacheManager, boundary: int):
    """The cached Mamba state block at `boundary`."""
    group_id = _group_id(manager, mamba=True)
    [block] = [
        block
        for block in manager.block_pool.blocks
        if block.block_hash is not None
        and get_group_id(block.block_hash) == group_id
        and block.block_hash_num_tokens == boundary
    ]
    return block


def _follow_up(manager: KVCacheManager, request: Request, num_new_tokens: int):
    tokens = list(request.all_token_ids)
    tokens += [next(_token_ids) for _ in range(num_new_tokens)]
    return _make_request(manager, f"{request.request_id}-next", tokens)


# (mamba block size, prefill checkpoint, prompt length, chunks, boundary)
BOUNDARY_CASES = [
    # The state at the boundary is a chunk's end state; `remove_skipped_blocks`
    # retires it at the first decode step.
    pytest.param(HASH_BLOCK_SIZE, False, 65, [64, 1], 64, id="chunk-end"),
    # The prompt's last chunk exports the boundary state into a reserved
    # checkpoint block (what NM4 GDP does), in one chunk or after another.
    pytest.param(HASH_BLOCK_SIZE, True, 83, [83], 80, id="checkpoint"),
    pytest.param(HASH_BLOCK_SIZE, True, 83, [48, 35], 80, id="checkpoint-2chunks"),
    # Boundary inside a Mamba block: the state is CoW-copied out of the running
    # block, and the copy is released once the copy has run.
    pytest.param(2 * HASH_BLOCK_SIZE, False, 49, [48, 1], 48, id="partial-tail"),
]
RETENTION = [pytest.param(None, id="dense"), pytest.param(0, id="sparse")]
SPEC = [pytest.param(0, id="k0"), pytest.param(2, id="k2")]


@pytest.mark.parametrize("num_spec", SPEC)
@pytest.mark.parametrize("retention_interval", RETENTION)
@pytest.mark.parametrize(
    "mamba_block_size, prefill_checkpoint, prompt_len, chunks, boundary",
    BOUNDARY_CASES,
)
def test_boundary_state_outlives_decode(
    hold,
    mamba_block_size,
    prefill_checkpoint,
    prompt_len,
    chunks,
    boundary,
    retention_interval,
    num_spec,
):
    manager = _make_manager(
        mamba_block_size,
        retention_interval=retention_interval,
        num_speculative_blocks=num_spec,
        prefill_checkpoint=prefill_checkpoint,
    )
    pool = manager.block_pool
    request = _make_request(
        manager, "req", [next(_token_ids) for _ in range(prompt_len)]
    )
    _prefill(manager, request, chunks)
    snapshot = _snapshot(manager, boundary)
    key = snapshot.block_hash

    _decode(manager, request, 2)
    if hold:
        # Held on the request's behalf: not in the free queue, hash intact.
        assert snapshot.ref_cnt >= 1
        assert snapshot.block_hash == key
    else:
        # Main: back in the free queue a step into decode.
        assert snapshot.ref_cnt == 0

    _churn(manager)
    assert (snapshot.block_hash == key) == hold

    _decode(manager, request, 2)
    manager.free(request)
    # The hold is released with the request: nothing leaks.
    assert pool.get_num_free_blocks() == NUM_BLOCKS - 1
    assert snapshot.ref_cnt == 0

    follow_up = _follow_up(manager, request, 32)
    _, num_computed, _ = manager.get_computed_blocks(follow_up)
    if hold:
        assert num_computed == boundary
    else:
        assert num_computed < boundary


@pytest.mark.parametrize("num_spec", SPEC)
def test_next_turn_moves_the_hold_to_its_own_boundary(hold, num_spec):
    """Agentic turns: each turn resends the previous prompt plus new text
    (not its own output), resumes at the previous boundary, and must leave its
    own boundary for the turn after, under pool pressure between turns."""
    manager = _make_manager(num_speculative_blocks=num_spec, prefill_checkpoint=True)
    pool = manager.block_pool
    prompt = [next(_token_ids) for _ in range(70)]
    previous = None
    for turn in range(3):
        request = _make_request(manager, f"turn{turn}", prompt)
        boundary = (len(prompt) - 1) // HASH_BLOCK_SIZE * HASH_BLOCK_SIZE
        _, num_computed, _ = manager.get_computed_blocks(request)
        assert num_computed == (0 if turn == 0 or not hold else previous)
        _prefill(manager, request, [len(prompt) - num_computed])
        snapshot = _snapshot(manager, boundary)
        _decode(manager, request, 20)
        # Retired from the table at the first decode step: only the hold is left.
        assert (snapshot.ref_cnt == 1) == hold
        if hold and turn > 0:
            # The hold moved from the hit to this turn's own boundary.
            assert _snapshot(manager, previous).ref_cnt == 0
        _churn(manager)
        manager.free(request)
        assert pool.get_num_free_blocks() == NUM_BLOCKS - 1
        previous = boundary
        prompt = prompt + [next(_token_ids) for _ in range(40)]


@pytest.mark.parametrize("resume", ["preempted", "sibling"])
@pytest.mark.parametrize(
    "mamba_block_size, prefill_checkpoint, prompt_len, chunks, boundary",
    BOUNDARY_CASES,
)
def test_boundary_state_held_after_cache_hit(
    hold, mamba_block_size, prefill_checkpoint, prompt_len, chunks, boundary, resume
):
    """A request that takes the boundary state over from the cache (resumed
    after preemption, or a sibling with the same prompt) holds it too."""
    manager = _make_manager(mamba_block_size, prefill_checkpoint=prefill_checkpoint)
    pool = manager.block_pool
    prompt = [next(_token_ids) for _ in range(prompt_len)]
    producer = _make_request(manager, "producer", prompt)
    _prefill(manager, producer, chunks)
    _decode(manager, producer, 1)
    snapshot = _snapshot(manager, boundary)
    key = snapshot.block_hash
    if resume == "preempted":
        manager.free(producer)

    request = _make_request(manager, "req", prompt)
    _, num_computed, _ = manager.get_computed_blocks(request)
    assert num_computed == boundary
    _prefill(manager, request, [prompt_len - num_computed])
    _decode(manager, request, 2)
    if resume == "sibling":
        manager.free(producer)

    assert (snapshot.ref_cnt >= 1) == hold
    _churn(manager)
    assert (snapshot.block_hash == key) == hold

    manager.free(request)
    assert pool.get_num_free_blocks() == NUM_BLOCKS - 1
    assert snapshot.ref_cnt == 0
    follow_up = _follow_up(manager, request, 32)
    _, num_computed, _ = manager.get_computed_blocks(follow_up)
    assert (num_computed == boundary) == hold


@pytest.mark.parametrize("deferred_free", [False, True], ids=["free", "deferred"])
@pytest.mark.parametrize(
    "mamba_first", [False, True], ids=["attn-first", "mamba-first"]
)
def test_request_end_evicts_attention_before_boundary_state(
    hold, mamba_first, deferred_free
):
    manager = _make_manager(mamba_first=mamba_first)
    pool = manager.block_pool
    attn_group = _group_id(manager, mamba=False)

    request = _make_request(manager, "req", [next(_token_ids) for _ in range(65)])
    _prefill(manager, request, [64, 1])
    _decode(manager, request, 2)
    snapshot = _snapshot(manager, 64)
    attn_cached = {
        block.block_id
        for block in manager.get_blocks(request.request_id).blocks[attn_group]
        if block.block_hash is not None
    }
    assert attn_cached

    if deferred_free:
        # Scheduler._free_request_blocks with `defer_block_free`.
        blocks = manager.pop_blocks_for_free(request)
        pool.free_blocks(reversed(blocks))
    else:
        manager.free(request)
    assert pool.get_num_free_blocks() == NUM_BLOCKS - 1

    queue = [block.block_id for block in pool.free_block_queue.get_all_free_blocks()]
    snapshot_pos = queue.index(snapshot.block_id)
    attn_positions = [queue.index(block_id) for block_id in attn_cached]
    if hold:
        # Evicted after every attention block of its prefix.
        assert max(attn_positions) < snapshot_pos
    else:
        # Main released it at the first decode step, ahead of all of them.
        assert snapshot_pos < min(attn_positions)


def test_hold_changes_only_the_boundary_block_lifetime(monkeypatch):
    """Off and on, step by step: identical block tables, allocation and
    admission estimates; the hold keeps exactly one extra block allocated
    (the prompt-boundary state, once its table entry is retired) and returns
    it with the request."""
    runs = []
    for value in ("0", "1"):
        monkeypatch.setenv("VLLM_MAMBA_HOLD_PROMPT_CHECKPOINT", value)
        runs.append(
            _make_manager(
                num_speculative_blocks=2, prefill_checkpoint=True, num_blocks=400
            )
        )
    off, on = runs
    assert not _mamba_managers(off)[0].hold_prompt_checkpoint
    assert _mamba_managers(on)[0].hold_prompt_checkpoint
    prompt = [next(_token_ids) for _ in range(150)]
    reqs = [_make_request(m, "r", prompt) for m in runs]
    tail = [next(_token_ids) for _ in range(60)]

    def check(extra_held: int) -> None:
        assert [b.block_id for g in off.get_blocks("r").blocks for b in g] == [
            b.block_id for g in on.get_blocks("r").blocks for b in g
        ]
        free_off = off.block_pool.get_num_free_blocks()
        assert free_off - on.block_pool.get_num_free_blocks() == extra_held

    def estimate(manager: KVCacheManager, request: Request) -> int:
        return manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=request.num_tokens + 1 + 2,
            new_computed_blocks=manager.empty_kv_cache_blocks.blocks,
            num_encoder_tokens=0,
            total_computed_tokens=request.num_computed_tokens,
            num_local_computed_tokens=request.num_computed_tokens,
            num_tokens_main_model=request.num_tokens + 1,
        )

    for manager, request in zip(runs, reqs):
        _prefill(manager, request, [64, 86])
    check(0)  # The checkpoint at 144 is still in the table.
    held_after_retirement = False
    # Decode across three block boundaries (160, 176, 192).
    for _ in range(50):
        assert estimate(off, reqs[0]) == estimate(on, reqs[1])
        for manager, request in zip(runs, reqs):
            _decode(manager, request, 1)
        retired = off.get_blocks("r").blocks[1][8].is_null
        held_after_retirement |= retired
        check(int(retired))
    assert held_after_retirement
    snapshot = _snapshot(on, 144)
    for manager, request in zip(runs, reqs):
        manager.free(request)
    check(0)
    assert snapshot.ref_cnt == 0
    # Same pool, same cached state: a next turn that resends the prompt with
    # other text after it (not this turn's output) hits the boundary either way.
    for manager in runs:
        nxt = _make_request(manager, "n", prompt + tail)
        assert manager.get_computed_blocks(nxt)[1] == 144


def test_hold_flags_stay_out_of_compile_factors(monkeypatch):
    monkeypatch.setenv("VLLM_MAMBA_HOLD_PROMPT_CHECKPOINT", "1")
    monkeypatch.setenv("VLLM_MAMBA_ALIGN_ADMIT_SKIP", "1")
    factors = envs.compile_factors()
    assert "VLLM_MAMBA_HOLD_PROMPT_CHECKPOINT" not in factors
    assert "VLLM_MAMBA_ALIGN_ADMIT_SKIP" not in factors
