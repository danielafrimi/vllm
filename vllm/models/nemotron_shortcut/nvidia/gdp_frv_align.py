# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""FRV's align-mode block-boundary copies (``VLLM_NM4_GDP_FRV`` with prefix caching).

Under FRV a request's GDP state between steps is spec column 0 (the snapshot
after the previous window's first token) plus spec column 1 (that window's
draft records); the accepted state is ``replay(col 0, num_accepted - 1 records
of col 1)``. The align copies in ``vllm/v1/worker/mamba_utils.py`` take the
accepted state from column ``src + num_accepted - 1``, a snapshot FRV no
longer writes. With FRV on they skip the GDP temporal states
(``SKIP_TEMPORAL_STATE_COPY``; conv states and the accepted-count reset are
unchanged) and this module rebuilds those states for every GDP layer in one
launch per call:

* pre-copy (before the forward; a row whose running block column moves from
  ``src`` to ``dst``): ``state[bt[dst]] = replay(state[bt[src]], token_bias
  records of state[bt[src + 1]])``, token_bias = the previous step's
  num_accepted - 1. ``dst`` is usually ``src + 1``, the record block: the
  records are staged in shared memory before the write.
* postprocess (after acceptance; a row whose accepted tokens reach a block end
  at ``aligned`` tokens, ``mamba_state_copy_boundary``):
  ``state[bt[dest]] = replay(state[bt[src]], bias records of state[bt[src +
  1]])``. ``dest == src`` (the window ends on the boundary, all accepted)
  rewrites the snapshot in place; the Triton kernel resets num_accepted to 1
  as today, so the next step replays nothing.

The replay is ``nm4_gdp_frv_replay``'s loop on the same device functions
(``gdp_frv._FRV_SRC``, same NVRTC options), so a rebuilt state is bitwise the
snapshot today's kernel stores at that position. Decisions are made on the GPU
from the same inputs as the Triton kernels (no host sync).
"""

import ctypes
import os

import torch

from vllm.models.nemotron_shortcut.nvidia import gdp_frv

GDP_FRV = os.environ.get("VLLM_NM4_GDP_FRV", "") not in ("", "0", "off")
MODE_PRECOPY = 0
MODE_POSTPROCESS = 1

_ALIGN_KERNEL = r"""
// FRV align copies for every GDP layer in one launch (gdp_frv_align.py). Grid (heads, layers), RTHREADS threads.
// Each CTA scans the batch in order; for each row that needs a copy it rebuilds its (layer, head) state:
//   state[bt[dc]] = replay(state[bt[sc]], n records of state[bt[sc + 1]])   (nm4_gdp_frv_replay's code)
// mode 0 (pre-copy): sc = src_col[req], dc = run_col[req], n = nbias[req]; todo iff sc >= 0 && sc != dc.
// mode 1 (postprocess, mamba_state_copy_boundary): na = acc[req], nnc = new_computed[req], sc = run_col[req],
//   nrs = nnc - na + 1, aligned = nnc / B * B, dc = aligned / B - 1, n = aligned - nrs;
//   todo iff aligned >= nrs && (sc != dc || n != 0).
extern "C" __global__ void __launch_bounds__(RTHREADS) nm4_gdp_frv_align_replay(
    const long long* __restrict__ layer_base, const long long* __restrict__ layer_str,
    const int* __restrict__ layer_group, const long long* __restrict__ group_bt, long long bt_stride,
    long long pool_size, const long long* __restrict__ idx_mapping, int num_reqs, int mode, int block_size,
    const int* __restrict__ src_col, const int* __restrict__ run_col, const int* __restrict__ nbias,
    const int* __restrict__ acc, const int* __restrict__ new_computed) {
  __shared__ __align__(16) float sRec[REC_SMEM];
  __shared__ int sRow[RTHREADS * 4];
  constexpr int PER = DV * DK / 4 / RTHREADS;
  const int tid = threadIdx.x;
  const int h = blockIdx.x;
  const int l = blockIdx.y;
  float* const state = reinterpret_cast<float*>(layer_base[l]);
  const long long ss_p = layer_str[3 * l], ss_h = layer_str[3 * l + 1], ss_v = layer_str[3 * l + 2];
  const int* const bt0 = reinterpret_cast<const int*>(group_bt[layer_group[l]]);
  for (int base = 0; base < num_reqs; base += RTHREADS) {
    const int b = base + tid;
    long long req = -1;
    int sc = 0, dc = 0, n = 0;
    if (b < num_reqs) {
      req = idx_mapping != nullptr ? idx_mapping[b] : (long long)b;
      if (req >= 0) {
        if (mode == 0) {
          sc = src_col[req];
          dc = run_col[req];
          n = nbias[req];
          if (sc < 0 || sc == dc) req = -1;
        } else {
          const int na = acc[req], nnc = new_computed[req];
          sc = run_col[req];
          const int nrs = nnc - na + 1;
          const int aligned = nnc / block_size * block_size;
          dc = aligned / block_size - 1;
          n = aligned - nrs;
          if (aligned < nrs || (sc == dc && n == 0)) req = -1;
        }
      }
    }
    sRow[4 * tid] = (int)req;
    sRow[4 * tid + 1] = sc;
    sRow[4 * tid + 2] = dc;
    sRow[4 * tid + 3] = n;
    if (!__syncthreads_or(req >= 0)) continue;
    for (int i = 0; i < RTHREADS; ++i) {
      const int r = sRow[4 * i];
      if (r < 0) continue;
      const int* bt = bt0 + (long long)r * bt_stride;
      const int scol = sRow[4 * i + 1], dcol = sRow[4 * i + 2];
      const long long s = bt[scol], d = bt[dcol];
      int np = sRow[4 * i + 3];
      const long long rs = np > 0 ? (long long)bt[scol + 1] : -1;
      if (s < 0 || s >= pool_size || d < 0 || d >= pool_size) continue;
      // block 0 is vLLM's null block (NULL_BLOCK_ID): no records, as gdp.py's _frv_tables masks it
      np = (rs > 0 && rs < pool_size) ? np : 0;
      np = np < 0 ? 0 : (np > NREC ? NREC : np);
      float2 S[PER][2];
      const float* sp = state + s * ss_p + (long long)h * ss_h;
#pragma unroll
      for (int m = 0; m < PER; ++m) {
        const int f = tid + m * RTHREADS, row = f / (DK / 4), col = (f % (DK / 4)) * 4;
        const float4 x = *reinterpret_cast<const float4*>(sp + row * ss_v + col);
        S[m][0] = make_float2(x.x, x.y);
        S[m][1] = make_float2(x.z, x.w);
      }
      if (np > 0) stage_records(sRec, state + rs * ss_p + (long long)h * ss_h, np, tid, RTHREADS);
      cp_wait_all();
      __syncthreads();
      for (int p = 0; p < np; ++p) {
        const float2 al = make_float2(sRec[REC_A + p], sRec[REC_A + p]);
#pragma unroll
        for (int m = 0; m < PER; ++m) {
          S[m][0] = fmul2(S[m][0], al);
          S[m][1] = fmul2(S[m][1], al);
        }
#pragma unroll
        for (int j = 0; j < NHH; ++j) {
          const int vec = p * NHH + j;
#pragma unroll
          for (int m = 0; m < PER; ++m) {
            const int f = tid + m * RTHREADS, row = f / (DK / 4), col = (f % (DK / 4)) * 4;
            const float4 x = *reinterpret_cast<const float4*>(&sRec[vec * DK + col]);
            const float cf = sRec[REC_C + vec * DV + row];
            const float2 cf2 = make_float2(cf, cf);
            S[m][0] = ffma2(make_float2(x.x, x.y), cf2, S[m][0]);
            S[m][1] = ffma2(make_float2(x.z, x.w), cf2, S[m][1]);
          }
        }
      }
      __syncthreads();
      float* dp = state + d * ss_p + (long long)h * ss_h;
#pragma unroll
      for (int m = 0; m < PER; ++m) {
        const int f = tid + m * RTHREADS, row = f / (DK / 4), col = (f % (DK / 4)) * 4;
        *reinterpret_cast<float4*>(dp + row * ss_v + col) = make_float4(S[m][0].x, S[m][0].y, S[m][1].x, S[m][1].y);
      }
      __syncthreads();
    }
    __syncthreads();
  }
}
"""

ALIGN_SRC = gdp_frv._FRV_SRC + _ALIGN_KERNEL
_ALIGN_FUNCS: dict[tuple, object] = {}


def compile_options(arch: str, num_tokens: int) -> list[str]:
    """gdp_frv's NVRTC options (replay only): the replay is compiled exactly
    like nm4_gdp_frv_replay."""
    return gdp_frv.compile_options(arch, num_tokens, replay_only=True)


def _align_func(device: torch.device, num_tokens: int):
    key = (device.index, num_tokens)
    fn = _ALIGN_FUNCS.get(key)
    if fn is not None:
        return fn
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    major, minor = torch.cuda.get_device_capability(device)
    arch = f"sm_{major}{minor}" + ("a" if major >= 9 else "")
    opts = compile_options(arch, num_tokens)
    err, prog = nvrtc.nvrtcCreateProgram(ALIGN_SRC.encode(), b"nm4_gdp_frv_align.cu", 0, [], [])
    assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
    (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), [o.encode() for o in opts])
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        _, size = nvrtc.nvrtcGetProgramLogSize(prog)
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(f"nm4_gdp_frv_align NVRTC compile failed ({opts}):\n{log.decode()}")
    _, size = nvrtc.nvrtcGetCUBINSize(prog)
    cubin = b" " * size
    (err,) = nvrtc.nvrtcGetCUBIN(prog, cubin)
    assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
    nvrtc.nvrtcDestroyProgram(prog)
    with torch.cuda.device(device):
        torch.cuda.init()
        err, module = cu.cuModuleLoadData(cubin)
        assert err == cu.CUresult.CUDA_SUCCESS, err
        err, f = cu.cuModuleGetFunction(module, b"nm4_gdp_frv_align_replay")
        assert err == cu.CUresult.CUDA_SUCCESS, err
        _ALIGN_FUNCS[key] = (f, module)
    return _ALIGN_FUNCS[key]


def is_frv_layer(attention) -> bool:
    """A GDP mixer whose MTP verify runs FRV (gdp.py: VLLM_NM4_GDP_FRV and
    num_spec > 0)."""
    return (
        GDP_FRV
        and type(attention).__name__ == "NemotronShortcutGDPMixer"
        and getattr(attention, "num_spec", 0) > 0
    )


class FrvAlignReplay:
    """The FRV replacement of the align copies' GDP temporal-state copies, for
    all GDP layers (see the module docstring). Built once from the mamba
    context's metadata; launches are graph-safe and need no host sync."""

    def __init__(
        self,
        states: list[torch.Tensor],
        groups: list[int],
        block_table_ptrs: torch.Tensor,
        block_table_stride_req: int,
        block_size: int,
        num_tokens: int,
    ) -> None:
        assert states and len(states) == len(groups)
        assert gdp_frv.frv_supported(num_tokens), num_tokens
        for s in states:
            gdp_frv._check_pool(s)
        self.num_layers = len(states)
        self.heads = states[0].size(1)
        self.pool_size = states[0].size(0)
        assert all(s.size(1) == self.heads and s.size(0) == self.pool_size for s in states)
        dev = states[0].device
        self.device = dev
        self.layer_base = torch.tensor([s.data_ptr() for s in states], dtype=torch.int64, device=dev)
        self.layer_str = torch.tensor(
            [x for s in states for x in s.stride()[:3]], dtype=torch.int64, device=dev
        )
        self.layer_group = torch.tensor(groups, dtype=torch.int32, device=dev)
        assert block_table_ptrs.dtype == torch.int64 and block_table_ptrs.is_contiguous()
        self.group_bt = block_table_ptrs
        self.bt_stride = int(block_table_stride_req)
        self.block_size = int(block_size)
        self.num_tokens = num_tokens
        self._fn = _align_func(dev, num_tokens)[0]

    @staticmethod
    def _i32(t: torch.Tensor) -> int:
        assert t.dtype == torch.int32 and t.stride(0) == 1, (t.dtype, t.stride())
        return t.data_ptr()

    def _launch(self, mode, num_reqs, idx_mapping, src_col, run_col, nbias, acc, new_computed) -> None:
        if num_reqs == 0:
            return
        from cuda.bindings import driver as cu

        if idx_mapping is not None:
            assert idx_mapping.dtype == torch.int64 and idx_mapping.stride(0) == 1, idx_mapping.dtype
        P = ctypes.c_void_p
        L = ctypes.c_longlong
        I = ctypes.c_int  # noqa: E741
        vals = (
            self.layer_base.data_ptr(), self.layer_str.data_ptr(), self.layer_group.data_ptr(),
            self.group_bt.data_ptr(), self.bt_stride, self.pool_size,
            0 if idx_mapping is None else idx_mapping.data_ptr(), num_reqs, mode, self.block_size,
            src_col, run_col, nbias, acc, new_computed,
        )
        types = (P, P, P, P, L, L, P, I, I, I, P, P, P, P, P)
        stream = cu.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        (err,) = cu.cuLaunchKernel(
            self._fn, self.heads, self.num_layers, 1, gdp_frv.REPLAY_THREADS, 1, 1, 0, stream,
            (vals, types), 0,
        )
        assert err == cu.CUresult.CUDA_SUCCESS, err

    def precopy(
        self,
        num_reqs: int,
        state_idx: torch.Tensor,
        src_col: torch.Tensor,
        token_bias: torch.Tensor,
        idx_mapping: torch.Tensor | None,
    ) -> None:
        """Pre-copy (before the forward): run after the Triton pre-copy, which
        skipped the GDP temporal states. Same inputs as
        precopy_mamba_align_*_kernel."""
        s = self._i32(src_col)
        self._launch(MODE_PRECOPY, num_reqs, idx_mapping, s, self._i32(state_idx), self._i32(token_bias), s, s)

    def postprocess(
        self,
        num_reqs: int,
        accepted_snapshot: torch.Tensor,
        state_idx: torch.Tensor,
        new_num_computed: torch.Tensor,
        idx_mapping: torch.Tensor,
    ) -> None:
        """Postprocess (after acceptance): reads the accepted counts' snapshot
        taken before the Triton kernel reset them."""
        r = self._i32(state_idx)
        self._launch(
            MODE_POSTPROCESS, num_reqs, idx_mapping, r, r, r,
            self._i32(accepted_snapshot), self._i32(new_num_computed),
        )


def decisions(mode: int, num_reqs: int, idx_mapping, src_col, run_col, nbias, acc, new_computed,
              block_size: int) -> list[tuple[int, int, int, int]]:
    """Host reference of the kernel's per-row decisions (tests; lists or
    numpy): [(req, src column, dst column, records to replay)] in batch order."""
    out = []
    for b in range(num_reqs):
        req = int(idx_mapping[b]) if idx_mapping is not None else b
        if req < 0:
            continue
        if mode == MODE_PRECOPY:
            sc, dc, n = int(src_col[req]), int(run_col[req]), int(nbias[req])
            if sc < 0 or sc == dc:
                continue
        else:
            na, nnc, sc = int(acc[req]), int(new_computed[req]), int(run_col[req])
            nrs = nnc - na + 1
            aligned = nnc // block_size * block_size
            dc, n = aligned // block_size - 1, aligned - nrs
            if aligned < nrs or (sc == dc and n == 0):
                continue
        out.append((req, sc, dc, n))
    return out
