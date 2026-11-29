# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in exact rewrites of FlashInfer's pre-FC2 GEMM1 epilogue (VLLM_NM4_MOE_FC1).

The NVFP4 experts (NemotronShortcutCuteDslNvFp4Experts) run FlashInfer's CuTe-DSL
gather grouped GEMM with the pre-FC2 epilogue: per element
    v = bf16(acc * alpha); y = L * tanh.approx(div.full(v, L)); v = bf16(y);
    v = max(v, 0); v = bf16(v * v); out = bf16(v * w_route)
then the E4M3 block scale and the NVFP4 quantization. At mixed-step sizes (full
128-row tiles) the epilogue's instruction stream, not the weight stream, sets
the tile time ([internal]: ~187 us per call at T 5,376 vs a ~128 us weight floor).
The tactic itself is pinned (FlashInfer validates this path for the single-CTA
128x128 tile only), so the lever is the epilogue's instructions.

Options (comma-separated; unset or empty = FlashInfer's kernel untouched):
  p2div  div.full(v, L) as mul.rn(v, div.full(1, L)) for a power-of-two clamp L
         (L = 16 here): 1 / L is exact, so the product is the quotient's bits
         (every non-NaN FP32 v, checked exhaustively in the unit test).
  afold  (implies p2div) the full-tile path folds 1 / L into alpha:
         bf16(acc * (alpha / L)) == bf16(acc * alpha) / L exactly, because a
         power-of-two scale commutes with both roundings away from the
         subnormal and overflow ends (2^-122 <= |acc * alpha| < 2^127; FP4 x
         E4M3 operands at this model's K and alphas stay within
         ~1e-14 .. 1e5).
  pk     the FP32 multiplies as packed mul.f32x2 pairs (two IEEE round-to-
         nearest products per instruction: the same bits).
  bfch   bf16(y) -> max(., 0) -> bf16(v * v) on packed BF16 pairs
         (cvt.rn.bf16x2, max.bf16x2, mul.rn.bf16x2): the square of a BF16 value
         is exact in FP32, so one BF16 rounding of the exact product is the
         same as FP32-then-BF16 (for |v| >= 2^-60; checked exhaustively).
Every other operation, its order and its rounding stay FlashInfer's. The patch
replaces the epilogue method of FlashInfer's kernel class in this process,
before any GEMM1 is compiled, and only for the FlashInfer build it was written
against (KERNEL_FILE_SHA256); otherwise it logs a warning and changes nothing.
"""

import hashlib
import inspect
import math

from vllm.logger import init_logger

logger = init_logger(__name__)

OPTIONS = ("p2div", "afold", "pk", "bfch")
# sha256[:16] of the kernel module's source file in the FlashInfer build this was
# validated against.
KERNEL_FILE_SHA256 = "a088d75c6284ab8b"
_KERNEL_MODULE = (
    "flashinfer.fused_moe.cute_dsl.blackwell."
    "blockscaled_contiguous_gather_grouped_gemm_act_fusion"
)
_WRAPPER_MODULE = (
    "flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion"
)
# PTX of the packed BF16 step (bfch): round a pair to BF16, relu, square with one
# BF16 rounding, widen both halves back to FP32 (low half = first value).
BFCH_ASM = (
    "{ .reg .b32 p, z; cvt.rn.bf16x2.f32 p, $3, $2; mov.b32 z, 0; "
    "max.bf16x2 p, p, z; mul.rn.bf16x2 p, p, p; "
    "shl.b32 $0, p, 16; and.b32 $1, p, 0xffff0000; }"
)
MUL_RN_ASM = "mul.rn.f32 $0, $1, $2;"
_installed: tuple[str, ...] | None = None


def parse(value: str | None) -> tuple[str, ...]:
    """Options in canonical order; raises on an unknown name."""
    names = [s.strip() for s in (value or "").split(",") if s.strip()]
    bad = [n for n in names if n not in OPTIONS]
    if bad:
        raise ValueError(f"VLLM_NM4_MOE_FC1: unknown option(s) {bad}; known {OPTIONS}")
    return tuple(o for o in OPTIONS if o in names)


def _file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def _is_power_of_two(x: float) -> bool:
    return x > 0 and math.isfinite(x) and math.frexp(x)[0] == 0.5


def installed() -> tuple[str, ...] | None:
    return _installed


def install(options: tuple[str, ...], clamp: float | None) -> tuple[str, ...]:
    """Patch FlashInfer's pre-FC2 epilogue with `options` (idempotent).

    Returns the options in effect (empty if nothing was patched)."""
    global _installed
    if not options:
        return ()
    if _installed is not None:
        if _installed != options:
            logger.warning(
                "VLLM_NM4_MOE_FC1: already installed %s; ignoring %s", _installed, options
            )
        return _installed
    import importlib

    try:
        K = importlib.import_module(_KERNEL_MODULE)
        W = importlib.import_module(_WRAPPER_MODULE)
        cls = K.BlockScaledContiguousGatherGroupedGemmKernel
        got = _file_sha256(inspect.getsourcefile(K))
        for name in ("_f32_asm", "_f32x2_asm", "_div_full_f32", "_tanh_approx_f32",
                     "_round_to_bf16x2", "dsl_user_op"):
            getattr(K, name)
        cls._pre_fc2_act  # noqa: B018
        W._gather_kernel_cache  # noqa: B018
    except Exception as e:  # noqa: BLE001
        logger.warning("VLLM_NM4_MOE_FC1: FlashInfer kernel not found (%r); unchanged", e)
        _installed = ()
        return ()
    if got != KERNEL_FILE_SHA256:
        logger.warning(
            "VLLM_NM4_MOE_FC1: FlashInfer's GEMM1 kernel module is not the one this "
            "patch was written against (sha256 %s, want %s); unchanged",
            got,
            KERNEL_FILE_SHA256,
        )
        _installed = ()
        return ()
    opts = options
    if any(o in opts for o in ("p2div", "afold")) and (
        clamp is None or not _is_power_of_two(float(clamp))
    ):
        logger.warning(
            "VLLM_NM4_MOE_FC1: p2div / afold need a power-of-two clamp, got %s; dropped",
            clamp,
        )
        opts = tuple(o for o in opts if o not in ("p2div", "afold"))
    if not opts:
        _installed = ()
        return ()
    cls._pre_fc2_act = make_pre_fc2_act(K, **{o: True for o in opts})
    # Kernels compiled before the patch (none in a normal start: the experts are
    # built before any forward) would keep today's epilogue: recompile them.
    W._gather_kernel_cache.clear()
    _installed = opts
    logger.info("VLLM_NM4_MOE_FC1: pre-FC2 epilogue rewrites %s installed", opts)
    return opts


def make_pre_fc2_act(K, p2div=False, afold=False, pk=False, bfch=False):
    """FlashInfer's _pre_fc2_act (kernel module K) with the selected rewrites."""
    import cutlass
    import cutlass.cute as cute

    p2div = p2div or afold

    @K.dsl_user_op
    def _mul_rn_f32(a, b, *, loc=None, ip=None):
        # One IEEE round-to-nearest product, pinned as PTX (no ftz, no contraction).
        return K._f32_asm(MUL_RN_ASM, a, b, loc=loc, ip=ip)

    @K.dsl_user_op
    def _bf16_relu_sq_x2(a, b, *, loc=None, ip=None):
        return K._f32x2_asm(BFCH_ASM, a, b, loc=loc, ip=ip)

    def _pre_fc2_act(self, xs, alpha_val, clamp_limit, route_weight, staged=False):
        """FlashInfer's _pre_fc2_act with the VLLM_NM4_MOE_FC1 rewrites."""
        assert len(xs) % 2 == 0
        n = len(xs)

        def mul(a, b):
            if not pk:
                return [x * y for x, y in zip(a, b)]
            out = []
            for j in range(0, n, 2):
                out.extend(cute.arch.mul_packed_f32x2((a[j], a[j + 1]), (b[j], b[j + 1])))
            return out

        def rnd(vs):
            out = []
            for j in range(0, len(vs), 2):
                out.extend(K._round_to_bf16x2(vs[j], vs[j + 1]))
            return out

        if p2div:
            # 1 / L is exact for a power of two (checked on the host).
            inv = K._div_full_f32(cutlass.Float32(1.0), clamp_limit)
        if afold and not staged:
            # bf16(acc * alpha / L): the same bits as bf16(acc * alpha) / L.
            d = rnd(mul(xs, [cutlass.Float32(alpha_val) * inv] * n))
        else:
            v = list(xs) if staged else rnd(mul(xs, [cutlass.Float32(alpha_val)] * n))
            if p2div:
                d = mul(v, [inv] * n) if pk else [_mul_rn_f32(x, inv) for x in v]
            else:
                d = [K._div_full_f32(x, clamp_limit) for x in v]
        y = mul([clamp_limit] * n, [K._tanh_approx_f32(x) for x in d])
        if bfch:
            v = []
            for j in range(0, n, 2):
                v.extend(_bf16_relu_sq_x2(y[j], y[j + 1]))
        else:
            v = rnd(y)
            v = [cute.arch.fmax(x, cutlass.Float32(0.0)) for x in v]
            v = rnd(mul(v, v))
        return rnd(mul(v, [route_weight] * n))

    return _pre_fc2_act
