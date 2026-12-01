# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron Shortcut's own environment flags (read only by this package).

They are registered into `vllm.envs.environment_variables` when the package is
imported, before any of its modules reads them, so `envs.<NAME>` and the
torch.compile cache key (`envs.compile_factors()`, computed when the model is
compiled) see them exactly as if vllm/envs.py listed them."""
import os
from collections.abc import Callable
from typing import Any

from vllm import envs

FLAGS: dict[str, Callable[[], Any]] = {
    # Nemotron Shortcut residual / quant folds (resid_quant.py): a comma list of
    # resid_q, fc1_q8, moe_add, gnorm_q, relu2_q, gdp_nozero, or "all". Changes
    # the traced graph, so it is part of the compile-cache key. Default off.
    "VLLM_NM4_RQ": lambda: os.getenv("VLLM_NM4_RQ", ""),
    # Nemotron Shortcut sequence-parallel block boundaries (sp_resid.py): forwards
    # of at least this many rows (mixed steps) reduce, run the residual and the
    # replicated layers on this rank's rows and all-gather; 0 = off (default).
    # Changes the traced graph: part of the compile-cache key.
    "VLLM_NM4_SP": lambda: int(os.getenv("VLLM_NM4_SP", "0") or 0),
    # With VLLM_NM4_SP: an exact reduce-scatter (FlashInfer's two-shot arithmetic)
    # instead of today's all-reduce + rows, where FlashInfer's all-reduce serves.
    "VLLM_NM4_SP_RS": lambda: os.getenv("VLLM_NM4_SP_RS", "0") == "1",
    # With VLLM_NM4_SP: the MoE latent fc2 on this rank's rows instead of all rows
    # (faster; not bit-identical: its FP8 GEMM tactic depends on M).
    "VLLM_NM4_SP_FC2_ROWS": lambda: os.getenv("VLLM_NM4_SP_FC2_ROWS", "0") == "1",
    # With VLLM_NM4_SP: the SDSA indexer q / k GEMMs on this rank's rows instead of at
    # today's M (faster; not bit-identical: its FP8 GEMM tactic depends on M).
    "VLLM_NM4_SP_IDX_ROWS": lambda: os.getenv("VLLM_NM4_SP_IDX_ROWS", "0") == "1",
    # Nemotron 4 SDSA with an NVFP4 KV cache: the trtllm-gen FMHA over each
    # decode conversion launch's rows (MTP verify and draft rows, and the
    # decode rows of mixed steps) runs as ONE launch in trtllm-gen's own
    # launch config for that many rows, instead of 32-row blocks in the config
    # of a 32-row launch (FlashInfer's config batch: each row's 2,048 keys split
    # over 4 CTAs). Same precision, another KV partition / summation order:
    # outputs are not bit-identical to the 32-row blocks. Read once per layer
    # at construction; it stays in the compile-cache key.
    "VLLM_SDSA_DECODE_FMHA_NATURAL": lambda: bool(
        int(os.getenv("VLLM_SDSA_DECODE_FMHA_NATURAL", "0"))
    ),
    # Nemotron 4 SDSA on the TP path (no DCP, dense decode selector): N > 0 sizes
    # the decode-score buffer for N requests (N x (1 + k) rows of max_model_len
    # FP32 scores) instead of max_num_seqs / TP, and scores and selects a step's
    # decode requests in even chunks of at most N; the profiling run books the
    # prefill arena's samples for max_num_seqs requests instead of max_num_seqs
    # x (1 + k). The kernels, their arguments and every row's selection are
    # unchanged; only the shared workspace (counted against the KV cache) shrinks.
    # 0 (default): the buffer and arena as before.
    "VLLM_SDSA_WS_TRIM": lambda: int(os.getenv("VLLM_SDSA_WS_TRIM", "0")),
    # Nemotron 4 SDSA on the TP path (no DCP): the fused decode selector
    # (sdsa/decsel_sm100.py) replaces the dense decode selector (FP32 scores of
    # every decode row against all its keys, then gvr_2's Top-K): the same
    # scorer compares each score with the row's sampled threshold and keeps only
    # candidates and ties, the last CTA of a request repairs a row that misses,
    # and FlashInfer's candidate Top-K gives the exact Top-K. 0 (default): off;
    # 1: decode requests with MTP verify rows (more than one row); 2: every
    # decode request (also one-row decodes and the drafter's).
    "VLLM_SDSA_DECSEL": lambda: int(os.getenv("VLLM_SDSA_DECSEL", "0")),
    # Debug, with VLLM_SDSA_DECSEL: also run the dense decode selector on the
    # same rows and log each call's per-row comparison (sdsa/decsel_check.py:
    # kept-score multisets bitwise, key sets up to ties at the K-th score).
    "VLLM_SDSA_DECSEL_CHECK": lambda: bool(
        int(os.getenv("VLLM_SDSA_DECSEL_CHECK", "0"))
    ),
    # Nemotron 4 SDSA with an NVFP4 KV cache: decode rows (MTP verify and draft
    # rows, and the decode rows of mixed steps) attend straight from the NVFP4
    # cache (sdsa/nvfp4_native.py: no compaction, no FP8 workspace, no per-row
    # gather) instead of converting their selected keys to FP8 for trtllm-gen.
    # Same K/V bytes and precision (E4M3 Q/K/V/P, FP32 softmax, BF16 output);
    # another kernel, so not bit-identical. Read once per layer at
    # construction (host side); default off. A host-side refusal on the first
    # (eager) call falls back to the conversion path for good.
    "VLLM_SDSA_NVFP4_NATIVE": lambda: bool(
        int(os.getenv("VLLM_SDSA_NVFP4_NATIVE", "0"))
    ),
    # Nemotron Shortcut: block-outer (BLHNC) KV cache, Roi Garnett's layout
    # (sdsa/block_outer.py): each block row packs every SDSA layer's core and
    # indexer pages and several GDP states, so no GDP state is padded to a core
    # page. Default off (today's LBHNC). Falls back to LBHNC for DCP > 1, PP > 1,
    # HiSparse and KV connectors that need another layout (NIXL, offloading).
    "VLLM_SDSA_BLOCK_OUTER": lambda: bool(
        int(os.getenv("VLLM_SDSA_BLOCK_OUTER", "0"))
    ),
    # Debug (kernel-level check on served inputs): N > 0 runs the native decode
    # kernel next to the active path on every N-th eager decode launch (mixed
    # steps), compares the outputs and logs running statistics (and the decode
    # requests' union sizes). Host syncs; never during graph capture. Default 0.
    "VLLM_SDSA_NVFP4_NATIVE_CHECK": lambda: int(
        os.getenv("VLLM_SDSA_NVFP4_NATIVE_CHECK", "0")
    ),
    # Exact rewrites of FlashInfer's pre-FC2 GEMM1 epilogue for the Nemotron
    # Shortcut NVFP4 experts (models/nemotron_shortcut/nvidia/moe/fc1_epi.py):
    # comma list of "p2div" (div.full(v, L) as v * (1 / L) for a power-of-two
    # clamp L), "afold" (1 / L folded into alpha on full tiles), "pk" (packed
    # f32x2 multiplies) and "bfch" (relu and square on packed BF16 pairs). The
    # same output bits (see fc1_epi.py for the exact domain); applied only to
    # the FlashInfer build it was written against. Default off (unset/empty).
    "VLLM_NM4_MOE_FC1": lambda: os.getenv("VLLM_NM4_MOE_FC1", ""),
    # Nemotron Shortcut dense MLP / shared expert (models/nemotron_shortcut/nvidia/
    # fc1_relu2q.py): fc1 as FlashInfer's CuTe-DSL NVFP4 GEMM with the clamped
    # relu2 and down_proj's NVFP4 input quant in its epilogue (needs
    # VLLM_NM4_RQ=relu2_q). Same output bytes; same tactic as today's call;
    # split-K / swap_ab calls and any other FlashInfer build run today's two
    # kernels. Default off.
    "VLLM_NM4_C1": lambda: os.getenv("VLLM_NM4_C1", "0").lower() in ("1", "true"),
    # Nemotron Shortcut with DP (all-gather / reduce-scatter on the MoE side
    # stream): VLLM_NM4_RQ=fc1_q8's prequantized routed read (the boundary
    # kernel's static-FP8 copy) also feeds the side-stream route; the FP8 read
    # stays referenced until the experts op (models/nemotron_shortcut/nvidia/
    # moe/runner.py). Same bytes as the latent fc1's own quant. Default off.
    "VLLM_NM4_FC1Q8_DP": lambda: os.getenv("VLLM_NM4_FC1Q8_DP", "0").lower()
    in ("1", "true"),
    # Nemotron Shortcut MTP draft row cut (draft0.py): the first draft pass over a
    # step's rows only fills the drafter's KV and indexer-key caches (embedding,
    # norms, eh_proj, input projections, cache writes: no query side, no MoE, no
    # collective), and draft token 0 comes from a decode pass over each request's
    # sampled row, run as the first pass of the draft decode graph. The sampled
    # rows see the same ops on the same inputs (GEMM tactics chosen by row count
    # may reorder accumulation); target outputs cannot change. Changes the traced
    # graph and the captured decode graph: part of the compile key. Default off.
    "VLLM_NM4_DRAFT0_ROWCUT": lambda: os.getenv("VLLM_NM4_DRAFT0_ROWCUT", "0").lower()
    in ("1", "true"),
}

for _name, _getter in FLAGS.items():
    envs.environment_variables.setdefault(_name, _getter)
