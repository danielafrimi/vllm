# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA fused decode selector (VLLM_SDSA_DECSEL): decode rows' exact Top-K
without an FP32 score matrix.

The dense decode selector scores every decode row against all of its
request's keys (FlashInfer's PagedScorer "decode" mode, M = 128 keys on the
TMEM lanes x N = 8 query columns), writes the FP32 scores of every row to HBM
and then runs gvr_2's Top-K over them. Here the same scorer (same TMA, MMA
and K order, so every score is bitwise the same) compares each score with
its row's threshold in its store warps and keeps only the keys above it
(candidates) and at it (ties), as (key, score bits) pairs:

  - a warp keeps its rows' candidates in a shared-memory ring per row (warp-
    uniform counts, no atomics) and flushes a ring to the row's candidate
    slots with one global atomic per flush (at the end of its run, or when
    the ring would overflow); ties reserve their slots with one atomic per
    warp, as FlashInfer's select mode does;
  - the last CTA of a request (an arrival count, as select mode) checks each
    of its rows: one that holds more than `capacity` candidates, or fewer
    than min(row end, K) candidates and ties, is swept again over all its
    keys: five 7-bit radix counting sweeps find its exact K-th largest
    score, and a last sweep selects at it (select mode's repair);
  - the thresholds come from the production sample path (gather_key_sample,
    the decode scorer on the sample, gvr_2 Top-RANK, thresholds_kernel), and
    FlashInfer's candidate_top_k writes each row's exact Top-K keys from its
    candidates and ties (select_decode_rows below).

Exact by construction: the kept keys are the K largest scores of the row
(the multiset of kept scores is bitwise the dense path's); only which of
several keys tied at the K-th score are kept, and the slot order, can differ,
and both are atomic-ordered in the dense path too (gvr_2).

DecodeSelect.kernel's prologue (shared memory, TMEM, pipelines, TMA and the
load / MMA warps' loops) is FlashInfer fi-zuker fb9312b's PagedScorer.kernel
in decode mode (flashinfer/sdsa/indexer_sm100.py, source md5
1fee9a43082889e4b3b6d6c2c3a110d7 at the time of writing, checked by the
an internal preflight), with the sweep loop and the store warps' epilogue new.
"""

import functools
import os

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import torch
from flashinfer.sdsa import indexer_sm100 as _fi

# The kernel resolves FlashInfer's module names (constants, helpers, cutlass
# modules) exactly as in its own module.
globals().update({k: v for k, v in vars(_fi).items() if not k.startswith("__")})

# Pairs per (store warp, row) ring: a warp appends at most 32 per row per tile.
RING = 64
# Misc shared words: arrival count, repair flag, then per row: missed flag,
# rank, digit mask, digit value, repaired threshold bits.
MISC_FIXED, MISC_PER_ROW = 2, 5

MODE = int(os.environ.get("VLLM_SDSA_DECSEL", "0") or 0)
if MODE not in (0, 1, 2):
    raise ValueError(f"VLLM_SDSA_DECSEL must be 0, 1 or 2, got {MODE}")
if MODE:
    # One line per process when the selector is on, so a served run's log
    # shows whether this path was set up (the module is imported when the
    # attention layers reserve its workspace at startup).
    from vllm.logger import init_logger as _init_logger

    _init_logger(__name__).info(
        "SDSA fused decode selector on (VLLM_SDSA_DECSEL=%d): %s take the "
        "exact Top-K without the FP32 score matrix",
        MODE,
        "MTP verify rows" if MODE == 1 else "all decode rows",
    )


def enabled(rows: int, mode: int | None = None) -> bool:
    """Whether decode requests of `rows` query rows take the fused selector:
    mode 1 those with more than one row (MTP verify rows), mode 2 all."""
    mode = MODE if mode is None else mode
    return mode == 2 or (mode == 1 and rows > 1)


class DecodeSelect(_fi.PagedScorer):
    """FlashInfer's PagedScorer in decode mode whose store warps select
    instead of storing scores (module docstring). A job is `rows` query rows
    of one request; row r of job j sees keys below row_ends[j * rows + r]."""

    def __init__(self, rows: int, nvfp4: bool):
        super().__init__("decode", rows, nvfp4)
        ring_words = 2 * STORE_WARPS * rows * RING  # Int64 pairs as Int32 words
        self.misc = max(ring_words, rows * BINS)  # the repair's bins alias the rings
        self.staged_words = self.misc + MISC_FIXED + MISC_PER_ROW * MAX_ROWS

    @cute.jit
    def __call__(
        self,
        stream: cuda.CUstream,
        query: cute.Tensor,
        query_scales: Optional[cute.Tensor],
        key_cache: cute.Tensor,
        key_scales: Optional[cute.Tensor],
        row_ends: cute.Tensor,
        tile_requests: cute.Tensor,
        block_table: cute.Tensor,
        thresholds: cute.Tensor,
        counters: cute.Tensor,
        arrivals: cute.Tensor,
        ranges: cute.Tensor,
        output: cute.Tensor,
        key_rows: cutlass.Int32,
        workers: cutlass.Int32,
        wide: cutlass.Int32,
        ties: cutlass.Int32,
    ):
        # FlashInfer fb9312b's PagedScorer.__call__ (decode mode), with the
        # staged words in the fixed shared memory.
        jobs, pages = query.shape[0] // self.rows, key_cache.shape[0]
        packing = key_cache.element_type.width // self.values.width  # NVFP4: 2
        matrix_key = cute.make_tensor(
            cute.recast_ptr(key_cache.iterator, dtype=self.values),
            cute.make_layout(
                (PAGE, DIM, pages), stride=(DIM, 1, packing * key_cache.stride[0])
            ),
        )
        matrix_query = cute.make_tensor(
            cute.recast_ptr(query.iterator, dtype=self.values),
            cute.make_layout((self.rows, DIM, jobs), stride=(DIM, 1, self.rows * DIM)),
        )
        k_major = cute.nvgpu.OperandMajorMode.K
        if cutlass.const_expr(self.scaled):
            tiled_mma = cute.make_tiled_mma(
                tcgen05.MmaMXF4NVF4Op(
                    SCALE_TYPE,
                    self.tile[:2] + (MXF4_K,),
                    tcgen05.CtaGroup.ONE,
                    tcgen05.OperandSource.SMEM,
                )
            )
        else:
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.values,
                self.values,
                k_major,
                k_major,
                cutlass.Float32,
                tcgen05.CtaGroup.ONE,
                self.tile[:2],
            )
        make_key = (
            sm100_utils.make_smem_layout_a,
            blockscaled_utils.make_smem_layout_sfa,
        )
        make_query = (
            sm100_utils.make_smem_layout_b,
            blockscaled_utils.make_smem_layout_sfb,
        )

        def operand(make: tuple, stages: int) -> tuple:
            layout = make[0](tiled_mma, self.tile, self.values, stages)
            scales, size = None, cute.size_in_bytes(self.values, layout)
            if cutlass.const_expr(self.scaled):
                scales = make[1](tiled_mma, self.tile, SCALE_VECTOR, stages)
                size += cute.size_in_bytes(SCALE_TYPE, scales)
            return layout, scales, size

        capacity = utils.get_smem_capacity_in_bytes("sm_100") + SMEM_RESERVED_PER_CTA
        layout_query, scales_query, fixed = operand(make_query, 1)
        fixed += 8 * 2 * (1 + self.accumulators) + 4 + ALIGN - 1
        fixed += 4 * PAGES_PER_TILE * self.max_tiles
        fixed += 4 * self.staged_words + 15
        stage = 2 * 8 + operand(make_key, 1)[2]
        ctas = min(CTAS_PER_SM, capacity // (fixed + stage + SMEM_RESERVED_PER_CTA))
        self.stages = (capacity // ctas - SMEM_RESERVED_PER_CTA - fixed) // stage
        layout_key, scales_key, _ = operand(make_key, self.stages)
        shared_bytes = fixed + self.stages * stage
        key_tile = cute.slice_(
            sm100_utils.make_smem_layout(k_major, (TILE, DIM), self.values, 1),
            (None, None, 0),
        )
        layout_key_page = cute.get(cute.tiled_divide(key_tile, (PAGE, DIM)), mode=[0])
        key_pages = cute.select(cute.tiled_divide(key_tile.outer, (PAGE, DIM)), [0, 1])
        key_pages = cute.append(
            key_pages,
            cute.make_layout(
                self.stages,
                stride=cute.cosize(
                    cute.slice_(layout_key.outer, (None, None, None, 0))
                ),
            ),
        )
        tma_key, tensor_key = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            matrix_key,
            layout_key_page,
            (PAGE, DIM),
        )
        tma_query, tensor_query = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            matrix_query,
            cute.slice_(layout_query, (None, None, None, 0)),
            self.tile,
            tiled_mma,
        )
        self.kernel(
            tiled_mma,
            tma_key,
            tensor_key,
            tma_query,
            tensor_query,
            key_scales,
            query_scales,
            row_ends,
            tile_requests,
            block_table,
            thresholds,
            counters,
            arrivals,
            ranges,
            output,
            layout_key,
            layout_query,
            scales_key,
            scales_query,
            key_pages,
            key_rows,
            workers,
            wide,
            ties,
        ).launch(
            grid=(jobs, workers + cutlass.Int32(wide > 0), 1),
            block=(self.threads, 1, 1),
            smem=shared_bytes,
            min_blocks_per_mp=ctas,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_key: cute.CopyAtom,
        tensor_key: cute.Tensor,
        tma_query: cute.CopyAtom,
        tensor_query: cute.Tensor,
        key_scales: Optional[cute.Tensor],
        query_scales: Optional[cute.Tensor],
        row_ends: cute.Tensor,
        tile_requests: cute.Tensor,
        block_table: cute.Tensor,
        thresholds: cute.Tensor,
        counters: cute.Tensor,
        arrivals: cute.Tensor,
        ranges: cute.Tensor,
        output: cute.Tensor,
        layout_key: cute.ComposedLayout,
        layout_query: cute.ComposedLayout,
        scales_key: Optional[cute.Layout],
        scales_query: Optional[cute.Layout],
        key_pages: cute.Layout,
        key_rows: cutlass.Int32,
        workers: cutlass.Int32,
        wide: cutlass.Int32,
        ties: cutlass.Int32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        job, worker, _ = cute.arch.block_idx()
        workers = cutlass.Int32(cutlass.select_(job < wide, workers + 1, workers))
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        @cute.struct
        class SharedStorage:
            key_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.stages]
            query_barriers: cute.struct.MemRange[cutlass.Int64, 2]
            acc_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.accumulators]
            tmem_address: cutlass.Int32

        shared = utils.SmemAllocator()
        storage = shared.allocate(SharedStorage)
        tmem = utils.TmemAllocator(
            storage.tmem_address.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(1, self.threads),
        )
        tmem_pool = tmem.reserve(self.tmem_columns)
        tmem.relinquish_alloc_permit()
        base = tmem_pool.base_ptr
        local_thread = thread % TILE  # the store warps' TMEM lane: a key
        flat_int64 = cute.make_layout(cutlass.Int64(2**31 - 1))
        pages = cute.make_tensor(block_table.iterator, flat_int64)
        request = cute.make_tensor(tile_requests.iterator, flat_int64)[job]
        # The job's rows and their ends; the job ends at its longest row.
        row0 = job * self.rows
        job_end = cutlass.Int32(0)
        for r in cutlass.range_constexpr(self.rows):
            job_end = cutlass.max(job_end, row_ends[row0 + r])
        job_end = cutlass.min(job_end, key_rows)
        job_tiles = (job_end + TILE - 1) // TILE
        run = (job_tiles + workers - 1) // workers
        first_tile = worker * run
        tile_count = cutlass.min(run, job_tiles - first_tile)
        if tile_count <= 0:
            if job_tiles == 0 and worker == 0 and thread < self.rows:
                ranges[0, row0 + thread] = ties  # no keys: an empty range
                ranges[1, row0 + thread] = ties
            if warp == 0:
                cute.arch.dealloc_tmem(base, self.tmem_columns)
            exit_thread()
        shared_key = shared.allocate_tensor(
            self.values, layout_key.outer, ALIGN, layout_key.inner
        )
        shared_query = shared.allocate_tensor(
            self.values, layout_query.outer, ALIGN, layout_query.inner
        )
        shared_key_scales = shared_query_scales = scale_key = scale_query = None
        if cutlass.const_expr(self.scaled):
            shared_key_scales = shared.allocate_tensor(SCALE_TYPE, scales_key, ALIGN)
            shared_query_scales = shared.allocate_tensor(
                SCALE_TYPE, scales_query, ALIGN
            )
        tile_pages = shared.allocate_tensor(
            cutlass.Int32, cute.make_layout(PAGES_PER_TILE * self.max_tiles), 16
        )
        # The staged words: the store warps' rings (Int64 pairs), aliased by
        # the repair's digit bins, then the misc words.
        words = shared.allocate_tensor(
            cutlass.Int32, cute.make_layout(self.staged_words), 16
        )
        accumulator = tmem_pool.allocate_tensor(
            tiled_mma.make_fragment_C(
                cute.append(
                    tiled_mma.partition_shape_C(self.tile[:2]), self.accumulators
                )
            ).layout,
            cutlass.Float32,
        )
        if cutlass.const_expr(self.scaled):
            scale_key = tmem_pool.allocate_tensor(
                blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma,
                    self.tile,
                    SCALE_VECTOR,
                    cute.slice_(scales_key, (None, None, None, 0)),
                ),
                SCALE_TYPE,
            )
            scale_query = tmem_pool.allocate_tensor(
                blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma,
                    self.tile,
                    SCALE_VECTOR,
                    cute.slice_(scales_query, (None, None, None, 0)),
                ),
                SCALE_TYPE,
            )
        fragment_key = tiled_mma.make_fragment_A(shared_key)
        fragment_query = tiled_mma.make_fragment_B(shared_query)
        request_row = request.to(cutlass.Int64) * block_table.shape[1]
        paging = (tile_pages, pages, request_row, job_end)
        for slot in cutlass.range(thread, PAGES_PER_TILE * tile_count, self.threads):
            tile_pages[slot] = self.page(paging, 1, first_tile * PAGES_PER_TILE + slot)
        if cutlass.const_expr(self.scaled):
            scale_words = cute.make_tensor(
                cute.recast_ptr(shared_query_scales.iterator, dtype=cutlass.Uint32),
                cute.make_layout(SCALE_WORDS * TILE),
            )
            if thread < self.rows:
                packed = cute.make_tensor(
                    cute.recast_ptr(query_scales.iterator, dtype=cutlass.Uint64),
                    flat_int64,
                )[job * self.rows + thread]
                scale_words[(thread % 32) * 4 + thread // 32] = cutlass.Uint32(packed)
                scale_words[TILE + (thread % 32) * 4 + thread // 32] = cutlass.Uint32(
                    packed >> 32
                )
            cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        key_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.key_barriers.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, TILE + 1 if self.scaled else 1
            ),
            consumer_group=consumer_group,
            tx_count=cute.size_in_bytes(self.values, shared_key.layout) // self.stages,
        )
        key_producer, key_consumer = key_pipeline.make_participants()
        query_producer, query_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.query_barriers.data_ptr(),
            num_stages=1,
            producer_group=producer_group,
            consumer_group=consumer_group,
            tx_count=cute.size_in_bytes(self.values, shared_query.layout),
        ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_barriers.data_ptr(),
            num_stages=self.accumulators,
            producer_group=producer_group,
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 32 * STORE_WARPS
            ),
        ).make_participants()
        mma_thread = tiled_mma.get_slice(0)
        global_key = cute.local_tile(tensor_key, (PAGE, DIM), (None, None, None))
        load_key_dst, load_key_src = cpasync.tma_partition(
            tma_key,
            0,
            cute.make_layout(1),
            cute.make_tensor(shared_key.iterator, key_pages),
            cute.group_modes(global_key, 0, 2),
        )
        query_tile = cute.local_tile(tensor_query, (MAX_ROWS, DIM), (None,) * 3)
        load_query_dst, load_query_src = cpasync.tma_partition(
            tma_query,
            0,
            cute.make_layout(1),
            cute.group_modes(shared_query, 0, 3),
            cute.group_modes(mma_thread.partition_B(query_tile), 0, 3),
        )
        load_query_dst = cute.filter_zeros(load_query_dst)
        load_query_src = cute.filter_zeros(load_query_src)
        # A store thread reads its key's MAX_ROWS query columns from TMEM.
        atom = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(MAX_ROWS), tcgen05.Pack.NONE),
            cutlass.Float32,
        )
        resident_layout = cute.make_layout((TILE, MAX_ROWS), stride=(1 << 16, 1))
        resident = cute.make_tensor(base, resident_layout)
        tiled_copy = tcgen05.make_tmem_copy(atom, resident)
        thread_copy = tiled_copy.get_slice(local_thread)
        registers = cute.make_fragment_like(
            thread_copy.partition_D(cute.make_identity_tensor((TILE, MAX_ROWS))),
            cutlass.Float32,
        )
        copies = scale_loads = None
        if cutlass.const_expr(self.scaled):
            copies = (
                partition_scales(shared_query_scales, scale_query),
                partition_scales(shared_key_scales, scale_key),
            )
            scale_loads = (key_scales, shared_key_scales, paging, key_pipeline)
        mma: tuple = (tiled_mma, accumulator, fragment_key, fragment_query)
        mma += (scale_key, scale_query, copies)
        key_loads = (tma_key, load_key_src, load_key_dst, paging)
        ahead = self.stages - 1
        scale_stage = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.stages
        )

        # Selection state. The store threads' per-row ends, thresholds and
        # ring counts (warp-uniform) in registers; the repair's per-row state
        # in the misc words (thread r < rows owns row r's).
        misc = self.misc
        capacity = output.shape[1] - ties
        selection = (
            counters,
            cutlass.Int64(output.iterator.toint()),
            output.shape[1],
            ties,
            capacity,
            row0,
            lane,
            cute.make_tensor(
                cute.recast_ptr(words.iterator, dtype=cutlass.Int64),
                cute.make_layout(STORE_WARPS * self.rows * RING),
            ),
            (warp % STORE_WARPS) * (self.rows * RING),
        )
        ends = cute.make_rmem_tensor((self.rows,), cutlass.Int32)
        thr = cute.make_rmem_tensor((self.rows,), cutlass.Float32)
        counts = cute.make_rmem_tensor((self.rows,), cutlass.Int32)
        missed = cute.make_rmem_tensor((self.rows,), cutlass.Int32)
        masks = cute.make_rmem_tensor((self.rows,), cutlass.Uint32)
        values = cute.make_rmem_tensor((self.rows,), cutlass.Uint32)
        for r in cutlass.range_constexpr(self.rows):
            ends[r] = cutlass.min(row_ends[row0 + r], key_rows)
            thr[r] = thresholds[row0 + r]
            counts[r] = 0
            missed[r] = 0
            masks[r] = cutlass.Uint32(0)
            values[r] = cutlass.Uint32(0)
        bins = cute.recast_ptr(words.iterator, dtype=cutlass.Int32)

        # Sweep 0 is this CTA's run: warp 5 loads the query once and then the
        # keys, warp 4 issues tile t's MMA into one accumulator while warps
        # 0-3 select from tile t - 1's scores in the other. The last of the
        # job's CTAs to arrive then checks its rows, and if one misses, sweeps
        # all the job's keys again for the rows that miss: PASSES counting
        # sweeps radix-select each such row's rank-th largest score, a digit at
        # a time, and a last sweep selects at it (select mode's repair).
        is_last_cta = cutlass.Boolean(False)
        sweep, sweeps = cutlass.Int32(0), cutlass.Int32(1)
        while sweep < sweeps:
            counting_sweep = sweep > 0 and sweep + 1 < sweeps
            digit = cutlass.max(sweep - 1, 0)
            digit_shift = cutlass.max(32 - DIGIT * (digit + 1), 0)
            digit_mask = (cutlass.Int32(1) << (32 - DIGIT * digit - digit_shift)) - 1
            if warp == LOAD_WARP:
                if sweep == 0:
                    query_empty = query_producer.acquire_and_advance()
                    cute.copy(
                        tma_query,
                        load_query_src[None, 0, 0, job],
                        load_query_dst[None, 0],
                        tma_bar_ptr=query_empty.barrier,
                    )
                # Decode reads each key once (a repair is rare): evict first.
                policy = evict_first()
                for tile in cutlass.range(tile_count):
                    self.load_keys(
                        key_producer.acquire_and_advance(),
                        key_loads,
                        sweep,
                        tile,
                        policy,
                    )
            elif warp == MMA_WARP:
                if sweep == 0:
                    query_consumer.wait_and_advance()
                for tile in cutlass.range(tile_count):
                    self.mma(
                        mma,
                        acc_producer.acquire_and_advance(),
                        key_consumer.wait_and_advance(),
                        sweep == 0 and tile == 0,
                    )
            elif warp < STORE_WARPS:
                if cutlass.const_expr(self.scaled):
                    for slot in cutlass.range(cutlass.min(ahead, tile_count)):
                        self.load_scales(scale_loads, sweep, slot, scale_stage, thread)
                        scale_stage.advance()
                for tile in cutlass.range(tile_count):
                    if cutlass.const_expr(self.scaled):
                        if tile + ahead < tile_count:
                            self.load_scales(
                                scale_loads, sweep, tile + ahead, scale_stage, thread
                            )
                            scale_stage.advance()
                    acc_full = acc_consumer.wait_and_advance()
                    cute.copy(
                        tiled_copy,
                        thread_copy.partition_S(
                            cute.make_tensor(
                                accumulator[None, None, None, acc_full.index].iterator,
                                resident_layout,
                            )
                        ),
                        registers,
                    )
                    cute.arch.fence_view_async_tmem_load()
                    acc_full.release()
                    # Register r is the job's query row r; a warp holds 32 keys.
                    key = (first_tile + tile) * TILE + local_thread
                    if counting_sweep:
                        self.count_rows(
                            registers,
                            key,
                            ends,
                            missed,
                            masks,
                            values,
                            digit_shift,
                            cutlass.Uint32(digit_mask),
                            bins,
                        )
                    else:
                        self.select_rows(registers, key, ends, thr, counts, selection)
                if not counting_sweep:
                    self.flush_all(counts, selection)
            cute.arch.barrier()
            # Every CTA's candidates, ties and counts are in memory before its
            # arrival; the last active CTA reads them (select mode's scheme).
            if sweep == 0:
                if thread == 0:
                    words[misc] = cute.arch.atomic_add(
                        (arrivals.iterator + job).llvm_ptr,
                        cutlass.Int32(1),
                        sem="acq_rel",
                        scope="gpu",
                    )
                    words[misc + 1] = 0
                cute.arch.barrier()
                arrived_before = words[misc]
                is_last_cta = arrived_before == (job_tiles + run - 1) // run - 1
                if is_last_cta and thread < self.rows:
                    above, tied = self.read_counters(
                        counters.iterator + (row0 + thread) * COUNTERS
                    )
                    rank = cutlass.min(
                        cutlass.min(row_ends[row0 + thread], key_rows), ties
                    )
                    row_missed = (
                        above > capacity or above + cutlass.min(tied, ties) < rank
                    )
                    words[misc + MISC_FIXED + thread] = cutlass.Int32(0)
                    words[misc + MISC_FIXED + MAX_ROWS + thread] = rank
                    words[misc + MISC_FIXED + 2 * MAX_ROWS + thread] = 0
                    words[misc + MISC_FIXED + 3 * MAX_ROWS + thread] = 0
                    if row_missed:
                        words[misc + MISC_FIXED + thread] = cutlass.Int32(1)
                        words[misc + 1] = 1
                cute.arch.barrier()
                if words[misc + 1] != 0:
                    sweeps += PASSES + 1
                    first_tile, tile_count = cutlass.Int32(0), job_tiles
                    for r in cutlass.range_constexpr(self.rows):
                        missed[r] = words[misc + MISC_FIXED + r]
            if counting_sweep:
                # The digit holding each missed row's rank-th largest score,
                # from the top (thread r for row r).
                if thread < self.rows:
                    if words[misc + MISC_FIXED + thread] != 0:
                        rank = words[misc + MISC_FIXED + MAX_ROWS + thread]
                        above, chosen = cutlass.Int32(0), cutlass.Int32(-1)
                        for bin in cutlass.range(digit_mask, -1, -1):
                            here = words[thread * BINS + bin]
                            if chosen < 0 and above + here >= rank:
                                chosen = bin
                                rank -= above
                            above += here
                        words[misc + MISC_FIXED + MAX_ROWS + thread] = rank
                        mask = cutlass.Uint32(
                            words[misc + MISC_FIXED + 2 * MAX_ROWS + thread]
                        ) | (cutlass.Uint32(digit_mask) << digit_shift)
                        value = cutlass.Uint32(
                            words[misc + MISC_FIXED + 3 * MAX_ROWS + thread]
                        ) | (cutlass.Uint32(chosen) << digit_shift)
                        words[misc + MISC_FIXED + 2 * MAX_ROWS + thread] = cutlass.Int32(
                            mask
                        )
                        words[misc + MISC_FIXED + 3 * MAX_ROWS + thread] = cutlass.Int32(
                            value
                        )
                        if sweep == PASSES:
                            # The cutoff: the row's rank-th largest score.
                            cutoff = self.unordered(value)
                            words[misc + MISC_FIXED + 4 * MAX_ROWS + thread] = (
                                cutlass.Int32(cutoff.bitcast(cutlass.Uint32))
                            )
                            cute.make_tensor(thresholds.iterator, flat_int64)[
                                row0 + thread
                            ] = cutoff
                            zeros = cute.make_tensor(
                                counters.iterator + (row0 + thread) * COUNTERS,
                                cute.make_layout(COUNTERS),
                            )
                            zeros[0] = 0
                            zeros[1] = 0
                cute.arch.barrier()
            # Before a counting sweep: zero its counts (they alias the rings,
            # flushed by now); the store threads take the rows' digit state, and
            # before the last sweep, the missed rows' cutoffs (the others end
            # at 0, so they select nothing).
            if sweep + 1 < sweeps:
                for i in cutlass.range(thread, self.rows * BINS, self.threads):
                    words[i] = 0
                for r in cutlass.range_constexpr(self.rows):
                    masks[r] = cutlass.Uint32(words[misc + MISC_FIXED + 2 * MAX_ROWS + r])
                    values[r] = cutlass.Uint32(
                        words[misc + MISC_FIXED + 3 * MAX_ROWS + r]
                    )
                if sweep + 2 == sweeps:
                    for r in cutlass.range_constexpr(self.rows):
                        if missed[r] != 0:
                            thr[r] = cutlass.Uint32(
                                words[misc + MISC_FIXED + 4 * MAX_ROWS + r]
                            ).bitcast(cutlass.Float32)
                        else:
                            ends[r] = 0
                cute.arch.barrier()
            sweep += 1
        # The job's rows' Top-K ranges over their written slots, and the
        # arrival count back to zero.
        if is_last_cta:
            if thread < self.rows:
                above, tied = self.read_counters(
                    counters.iterator + (row0 + thread) * COUNTERS
                )
                ranges[0, row0 + thread] = ties - cutlass.min(tied, ties)
                ranges[1, row0 + thread] = ties + cutlass.min(above, capacity)
            if thread == 0:
                arrivals[job] = 0
        cute.arch.barrier()
        tmem.free(base)

    @cute.jit
    def pair_word(
        self, key: cutlass.Int32, score: cutlass.Float32, lower_bound: cutlass.Float32
    ) -> cutlass.Int64:
        """store_pair's (key, score bits) word: the score less the lower bound
        where that is exact (at most twice it), which keeps the order."""
        if score <= lower_bound + lower_bound:
            score -= lower_bound
        bits = score.bitcast(cutlass.Uint32).to(cutlass.Int64)
        return (bits << 32) | key.to(cutlass.Uint32).to(cutlass.Int64)

    @cute.jit
    def select_rows(
        self,
        registers: cute.Tensor,
        key: cutlass.Int32,
        ends: cute.Tensor,
        thr: cute.Tensor,
        counts: cute.Tensor,
        selection: tuple,
    ):
        """A store thread's key against each row: above the row's threshold,
        a candidate, appended to the warp's ring of the row (flushed first if
        the warp's candidates would not fit); neither above nor below it, a
        tie, stored in the row's tie slots from the top (one atomic per warp,
        as select_keys). Keys at or past a row's end are neither."""
        counters, pairs, slots, ties, capacity, row0, lane, ring, ring_base = selection
        lower = cutlass.Uint32(cute.arch.lanemask_lt())
        for r in cutlass.range_constexpr(self.rows):
            score = registers[r]
            live = key < ends[r]
            above = live and thr[r] < score
            ballot = cutlass.Uint32(cute.arch.vote_ballot_sync(above))
            if ballot != 0:
                n = cutlass.Int32(cute.arch.popc(ballot))
                if counts[r] + n > RING:
                    self.flush_ring(r, counts, selection)
                if above:
                    place = counts[r] + cutlass.Int32(cute.arch.popc(ballot & lower))
                    ring[ring_base + r * RING + place] = self.pair_word(
                        key, score, thr[r]
                    )
                counts[r] = counts[r] + n
            tie = live and self.is_tie(score, thr[r])
            tie_ballot = cutlass.Uint32(cute.arch.vote_ballot_sync(tie))
            if tie_ballot != 0:
                slot = cutlass.Int32(0)
                if lane == 0:
                    slot = cute.arch.atomic_add(
                        (counters.iterator + (row0 + r) * COUNTERS + 1).llvm_ptr,
                        cutlass.Int32(cute.arch.popc(tie_ballot)),
                        sem="relaxed",
                        scope="gpu",
                    )
                slot = cute.arch.shuffle_sync(slot, 0)
                slot += cutlass.Int32(cute.arch.popc(tie_ballot & lower))
                if tie and slot < ties:
                    row_pairs = pairs + PAIR_BYTES * (
                        (row0 + r).to(cutlass.Int64) * slots
                    )
                    self.store_pair(
                        row_pairs + PAIR_BYTES * (ties - 1 - slot).to(cutlass.Int64),
                        key,
                        score,
                        thr[r],
                    )

    @cute.jit
    def flush_ring(self, r, counts: cute.Tensor, selection: tuple):
        """Row r's ring of this warp to the row's next candidate slots: one
        atomic reserves them; past the row's capacity they are counted, not
        written."""
        counters, pairs, slots, ties, capacity, row0, lane, ring, ring_base = selection
        n = counts[r]
        slot = cutlass.Int32(0)
        if lane == 0:
            slot = cute.arch.atomic_add(
                (counters.iterator + (row0 + r) * COUNTERS).llvm_ptr,
                n,
                sem="relaxed",
                scope="gpu",
            )
        slot = cute.arch.shuffle_sync(slot, 0)
        self.write_ring(r, n, slot, selection)
        counts[r] = 0

    @cute.jit
    def write_ring(self, r, n: cutlass.Int32, slot: cutlass.Int32, selection: tuple):
        """The warp's n pairs of row r's ring to candidate slots slot, slot + 1,
        ... below the row's capacity."""
        counters, pairs, slots, ties, capacity, row0, lane, ring, ring_base = selection
        cute.arch.sync_warp()  # the ring's pairs, written by other lanes
        row_pairs = pairs + PAIR_BYTES * (
            (row0 + r).to(cutlass.Int64) * slots + ties
        )
        for i in cutlass.range(lane, n, 32):
            if slot + i < capacity:
                out = cute.make_tensor(
                    cute.make_ptr(
                        cutlass.Int64,
                        row_pairs + PAIR_BYTES * (slot + i).to(cutlass.Int64),
                        cute.AddressSpace.gmem,
                        assumed_align=8,
                    ),
                    cute.make_layout(1),
                )
                out[0] = ring[ring_base + r * RING + i]
        cute.arch.sync_warp()  # read before the ring is reused

    @cute.jit
    def flush_all(self, counts: cute.Tensor, selection: tuple):
        """Every row's ring of this warp, the end of a sweep: lane r reserves
        row r's slots, so the rows' atomics are in flight together."""
        counters, pairs, slots, ties, capacity, row0, lane, ring, ring_base = selection
        slot = cutlass.Int32(0)
        for r in cutlass.range_constexpr(self.rows):
            if lane == r and counts[r] > 0:
                slot = cute.arch.atomic_add(
                    (counters.iterator + (row0 + r) * COUNTERS).llvm_ptr,
                    counts[r],
                    sem="relaxed",
                    scope="gpu",
                )
        for r in cutlass.range_constexpr(self.rows):
            if counts[r] > 0:
                self.write_ring(r, counts[r], cute.arch.shuffle_sync(slot, r), selection)
            counts[r] = 0

    @cute.jit
    def count_rows(
        self,
        registers: cute.Tensor,
        key: cutlass.Int32,
        ends: cute.Tensor,
        missed: cute.Tensor,
        masks: cute.Tensor,
        values: cute.Tensor,
        digit_shift: cutlass.Int32,
        field: cutlass.Uint32,
        bins: cute.Pointer,
    ):
        """A repair counting sweep: for each missed row, the key's score, if
        live and its ordered bits match the row's value on its mask, counts in
        the row's bin of the next digit (count_keys, per row)."""
        for r in cutlass.range_constexpr(self.rows):
            if missed[r] != 0 and key < ends[r]:
                bits = self.ordered(registers[r])
                if bits & masks[r] == values[r]:
                    digit = ((bits >> digit_shift) & field).to(cutlass.Int32)
                    cute.arch.atomic_add(
                        (bins + r * BINS + digit).llvm_ptr, cutlass.Int32(1), scope="cta"
                    )


@functools.cache
def _selector(rows: int, nvfp4: bool) -> DecodeSelect:
    return DecodeSelect(rows, nvfp4)


def decode_select(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    row_ends: torch.Tensor,
    job_requests: torch.Tensor,
    block_table: torch.Tensor,
    *,
    thresholds: torch.Tensor,
    counters: torch.Tensor,
    candidates: torch.Tensor,
    arrivals: torch.Tensor,
    ranges: torch.Tensor,
    max_context: int,
    top_k: int,
    query_scales: torch.Tensor | None = None,
    key_scales: torch.Tensor | None = None,
) -> None:
    """Candidates and ties of decode rows, in jobs of `rows` = len(query) //
    len(job_requests) rows of one request (block-table row job_requests[j]);
    row r sees keys below row_ends[r]. The contract of FlashInfer's
    indexer_threshold_select with arrivals and ranges (thresholds float32
    [rows], counters int32 [rows, 2] zeroed by the caller, candidates int32
    [rows, top_k + capacity, 2], arrivals int32 [jobs] zeroed once and left
    zeroed, ranges int32 [2, rows] out), with decode jobs instead of 128-row
    query tiles: every row fits, so top_k_from_candidates gives its exact
    Top-K."""
    from flashinfer.cute_dsl.launch import argument_kind, compiled
    from flashinfer.utils import get_device_sm_count

    jobs = job_requests.shape[0]
    total = query.shape[0]
    rows = total // max(jobs, 1)
    key_tiles = (max_context + TILE - 1) // TILE
    if min(jobs, key_cache.shape[0], block_table.shape[1], key_tiles) <= 0:
        raise ValueError("decode_select: empty jobs, keys, table or context")
    if not 1 <= rows <= MAX_ROWS or rows * jobs != total:
        raise ValueError(f"decode_select: each job must have 1 to {MAX_ROWS} rows")
    per_row = {t.shape[0] for t in (row_ends, thresholds, counters, candidates)}
    if per_row != {total} or ranges.shape != (2, total) or arrivals.shape[0] < jobs:
        raise ValueError("decode_select: mismatched rows, outputs, ranges or arrivals")
    if counters.shape[1:] != (COUNTERS,) or candidates.shape[2:] != (2,):
        raise ValueError("decode_select: counters [rows, 2], candidates [rows, slots, 2]")
    if not 0 <= top_k < candidates.shape[1] or candidates.shape[1] - top_k < top_k - 1:
        raise ValueError("decode_select: candidates need top_k tie slots and top_k - 1 more")
    if max_context > PAGE * block_table.shape[1]:
        raise ValueError("decode_select: the block table must cover the context")
    int32 = (row_ends, job_requests, block_table, counters, candidates, arrivals, ranges)
    if any(t.dtype != torch.int32 for t in int32) or thresholds.dtype != torch.float32:
        raise ValueError("decode_select: int32 indices and counts, float32 thresholds")
    nvfp4 = key_cache.dtype == torch.uint8
    if nvfp4 != (key_scales is not None) or nvfp4 != (query_scales is not None):
        raise ValueError("decode_select: NVFP4 keys and queries need scales, BF16 none")
    tensors = (query, query_scales, row_ends, job_requests, block_table, thresholds,
               counters, arrivals, ranges, candidates)
    if not all(t.is_contiguous() for t in tensors if t is not None):
        raise ValueError("decode_select: queries, tables and outputs must be contiguous")
    sms = get_device_sm_count(query.device)
    runs = -(-key_tiles // TILES_PER_CTA)
    workers = max(CTAS_PER_SM * sms // jobs, runs, 1)
    args = (query, query_scales, key_cache, key_scales, row_ends, job_requests,
            block_table, thresholds, counters, arrivals, ranges, candidates,
            max_context, workers, 0, top_k)
    function = compiled(
        _selector(rows, nvfp4),
        "sdsa_indexer",
        f"decsel_{rows}_{'nvfp4' if nvfp4 else 'bf16'}",
        (),
        query.device,
        tuple(map(argument_kind, args)),
        (_fi.__file__, __file__),
    )
    function(*args)


def arena_layout(jobs: int, rows: int, max_context: int, config) -> list:
    """The fused decode selector's workspace for `jobs` requests and
    jobs * rows query rows: the sampled keys and their scales (8-byte words),
    the rows' sample scores, their Top-RANK positions, thresholds, counters,
    ranges and candidates (as sdsa/prefill.py's arena)."""
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import (
        INDEXER_FORMATS,
        RANK_AND_CAPACITY,
        _sample_capacity,
    )

    sample_capacity = _sample_capacity(max_context)
    rank, capacity = RANK_AND_CAPACITY[config.top_k]
    _, key_bytes, scale_bytes = INDEXER_FORMATS[config.indexer_dtype]
    n, samples = jobs * rows, jobs * sample_capacity
    return [
        ((samples, key_bytes // 8), torch.int64),  # sampled keys
        ((samples, scale_bytes // 8), torch.int64),  # their scales
        ((n, sample_capacity), torch.float32),  # sample scores
        ((n, rank), torch.int32),  # their Top-RANK positions
        ((n,), torch.float32),  # thresholds
        ((n, 2), torch.int32),  # counters: candidates, ties
        ((n, 2), torch.int32),  # Top-K slot ranges, read as [2, rows]
        ((n, config.top_k + capacity, 2), torch.int32),  # candidates
    ]


def arrivals(jobs: int) -> torch.Tensor:
    """The decode select's per-job arrival counts: zeroed once, left zeroed by
    every call, shared by all layers."""
    from vllm.v1.worker.workspace import current_workspace_manager

    return current_workspace_manager().get_persistent(
        "sdsa_decsel_arrivals", (jobs,), torch.int32, zero_init=True
    )


def derive(lengths: torch.Tensor, rows: int, jobs: torch.Tensor, max_context: int) -> tuple:
    """A step's per-row inputs (the same for every layer): row r of request i
    sees keys below lengths[i] - rows + 1 + r (the MTP rows); its samples are
    the runs of PAGES pages wholly below its end (sdsa/prefill.py SdsaTiles);
    the sample table numbers each request's sample pages."""
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import (
        PAGE,
        PAGES,
        SAMPLES,
        _sample_capacity,
    )

    count = lengths.shape[0]
    column = torch.arange(rows, dtype=torch.int32, device=lengths.device)
    row_ends = (lengths[:, None] - (rows - 1) + column).clamp_(min=0).flatten()
    row_ends = row_ends.to(torch.int32).contiguous()
    sample_ends = (lengths // (PAGES * PAGE) * SAMPLES).to(torch.int32)
    sample_row_ends = (row_ends // (PAGES * PAGE) * SAMPLES).to(torch.int32)
    pages = _sample_capacity(max_context) // PAGE
    sample_table = torch.arange(count * pages, dtype=torch.int32, device=lengths.device)
    return row_ends, sample_ends, sample_row_ends, sample_table.view(count, pages), jobs


def select_decode_rows(
    query: torch.Tensor,
    query_scales: torch.Tensor | None,
    key_cache: torch.Tensor,
    key_scales: torch.Tensor | None,
    block_table: torch.Tensor,
    derived: tuple,
    out: torch.Tensor,
    *,
    topk_workspace: torch.Tensor,
    sample_offsets: torch.Tensor,
    arena: list,
    arrival_counts: torch.Tensor,
    max_context: int,
    config,
) -> None:
    """The exact Top-K key positions of decode rows (query: `rows` rows per
    request of block_table's rows, `derived` from `derive`) into `out`, -1
    last: thresholds from the production sample path, then decode_select and
    FlashInfer's candidate Top-K (the same kernels as the prefill selector's
    sweep, with decode jobs)."""
    from flashinfer.sdsa import (
        gather_key_sample,
        indexer_scores,
        thresholds_from_sample,
        top_k_from_candidates,
    )

    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import (
        PAGE,
        PAGES,
        SAMPLES,
        _sample_capacity,
        _top_k,
    )

    row_ends, sample_ends, sample_row_ends, sample_table, jobs = derived
    count, n = jobs.shape[0], row_ends.shape[0]
    sample_capacity = _sample_capacity(max_context)
    width = key_cache.shape[2]
    sample_keys = arena[0][: count * sample_capacity].view(key_cache.dtype)
    sample_keys = sample_keys.view(count, sample_capacity, width)
    sample_scales = None
    if key_scales is not None:
        sample_scales = arena[1][: count * sample_capacity].view(key_scales.dtype)
        sample_scales = sample_scales.view(count, sample_capacity, key_scales.shape[2])
    gather_key_sample(
        key_cache,
        block_table,
        sample_offsets,
        sample_ends,
        sample_keys=sample_keys,
        samples_per_run=SAMPLES,
        pages_per_run=PAGES,
        key_scales=key_scales,
        sample_scales=sample_scales,
    )
    sample_scores, sample_top, thresholds, counters = (b[:n] for b in arena[2:6])
    ranges = arena[6][:n].view(2, n)
    candidates = arena[7][:n]
    # The threshold: the least of each row's Top-RANK sampled scores; a
    # request's rows share its sample (one decode-mode job).
    indexer_scores(
        query,
        sample_keys.view(-1, PAGE, width),
        sample_table,
        sample_ends,
        requests=jobs,
        scores=sample_scores,
        query_scales=query_scales,
        key_scales=None
        if sample_scales is None
        else sample_scales.view(-1, PAGE, sample_scales.shape[2]),
    )
    _top_k(sample_scores, sample_row_ends, sample_top, topk_workspace)
    thresholds_from_sample(
        sample_scores, sample_top, thresholds=thresholds, counters=counters
    )
    decode_select(
        query,
        key_cache,
        row_ends,
        jobs,
        block_table,
        thresholds=thresholds,
        counters=counters,
        candidates=candidates,
        arrivals=arrival_counts,
        ranges=ranges,
        max_context=max_context,
        top_k=config.top_k,
        query_scales=query_scales,
        key_scales=key_scales,
    )
    top_k_from_candidates(candidates, ranges, top_keys=out)


def reserve(
    max_rows: int, row_options: tuple, max_context: int, config, topk_workspace
) -> None:
    """The profiling run: request the arena and the arrival counts for up to
    `max_rows` decode rows in jobs of each of `row_options` rows (the layout
    `layout_args` gives), and bind gvr_2's sample Top-RANK for every row count
    a step can take (gvr_2 binds a launch per shape on first use)."""
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import _top_k
    from vllm.v1.worker.workspace import current_workspace_manager

    jobs, rows = layout_args(max_rows, row_options)
    arena = current_workspace_manager().get_simultaneous(
        *arena_layout(jobs, rows, max_context, config)
    )
    arrivals(jobs)
    sample_scores, sample_top = arena[2], arena[3]
    counts = sorted({c * r for r in row_options for c in range(1, max_rows // r + 1)})
    for n in counts:
        lengths = sample_top.new_zeros(n)
        _top_k(sample_scores[:n], lengths, sample_top[:n], topk_workspace)


def layout_args(max_rows: int, row_options: tuple) -> tuple[int, int]:
    """(jobs, rows) of the one arena layout that serves jobs of any of
    `row_options` rows, up to `max_rows` rows in all."""
    rows = min(row_options)
    return max_rows // rows, rows
