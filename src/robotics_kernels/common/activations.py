"""Inline Triton ALU activation helpers (without 16-bit LUT random gathers)."""

import triton
import triton.language as tl


@triton.jit
def silu_fp32(x):
    return x * tl.sigmoid(x)


@triton.jit
def gelu_exact_fp32(x):
    return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))


@triton.jit
def gelu_tanh_fp32(x):
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
    return 0.5 * x * (1.0 + t)
