"""Pointwise Triton fusion keeping intermediate math in FP32 until output store.

Design follows the VLM fused operators, independently implemented for robotics.
Triton is loaded only when this optional module is imported. Reduction order and
GEMM precision are unchanged.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .activations import gelu_tanh_fp32, silu_fp32


@triton.jit
def _rope(
    X,
    C,
    S,
    OUT,
    H: tl.constexpr,
    L: tl.constexpr,
    D: tl.constexpr,
    X0: tl.constexpr,
    X1: tl.constexpr,
    X2: tl.constexpr,
    TOTAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < TOTAL
    d = i % D
    t = i // D % L
    h = i // (D * L) % H
    b = i // (D * L * H)
    off = b * X0 + h * X1 + t * X2
    paired = tl.where(d < D // 2, d + D // 2, d - D // 2)
    x = tl.load(X + off + d, mask, 0)
    r = tl.load(X + off + paired, mask, 0).to(tl.float32)
    r = tl.where(d < D // 2, -r, r)
    c = tl.load(C + (b * L + t) * D + d, mask, 0).to(tl.float32)
    s = tl.load(S + (b * L + t) * D + d, mask, 0).to(tl.float32)
    a = x.to(tl.float32) * c
    v = r * s
    tl.store(OUT + i, (a + v).to(x.dtype), mask)


@triton.jit
def _residual(
    X,
    Y,
    G,
    OUT,
    T: tl.constexpr,
    D: tl.constexpr,
    GS: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    x = tl.load(X + i, mask, 0)
    y = tl.load(Y + i, mask, 0).to(tl.float32)
    gate = tl.load(G + i // (T * D) * GS + i % D, mask, 0).to(tl.float32)
    product = y * gate
    tl.store(OUT + i, (x.to(tl.float32) + product).to(x.dtype), mask)


@triton.jit
def _gelu_mul(X, U, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    x = tl.load(X + i, mask, 0)
    activated = gelu_tanh_fp32(x.to(tl.float32))
    up = tl.load(U + i, mask, 0).to(tl.float32)
    tl.store(OUT + i, (activated * up).to(x.dtype), mask)


def _lowp(*tensors):
    first = tensors[0]
    if first.dtype not in (torch.float16, torch.bfloat16) or not first.is_cuda:
        raise ValueError("Expected CUDA float16 or bfloat16 tensors")
    if any(t.device != first.device or t.dtype != first.dtype for t in tensors):
        raise ValueError("All tensors must share device and dtype")


def rope(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    _lowp(q, k, cos, sin)
    if unsqueeze_dim != 1 or q.ndim != 4 or k.ndim != 4 or q.shape[-1] % 2:
        raise ValueError("RoPE requires B,H,L,D and an even head dimension")
    if (
        q.shape[0] != k.shape[0]
        or q.shape[2:] != k.shape[2:]
        or cos.shape != (q.shape[0], q.shape[2], q.shape[3])
        or sin.shape != cos.shape
    ):
        raise ValueError("Incompatible RoPE shapes")
    if (
        q.stride(-1) != 1
        or k.stride(-1) != 1
        or not cos.is_contiguous()
        or not sin.is_contiguous()
    ):
        raise ValueError("Unsupported RoPE layout")
    results = []
    with torch.cuda.device(q.device):
        for x in (q, k):
            out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
            _rope[(triton.cdiv(x.numel(), 256),)](
                x,
                cos,
                sin,
                out,
                x.shape[1],
                x.shape[2],
                x.shape[3],
                *x.stride()[:3],
                x.numel(),
                256,
            )
            results.append(out)
    return tuple(results)


def gated_residual(x, y, gate):
    if x is None or y is None:
        return y if x is None else x
    if gate is None:
        return x + y
    _lowp(x, y, gate)
    if (
        x.ndim != 3
        or y.shape != x.shape
        or gate.shape != (x.shape[0], 1, x.shape[2])
        or not x.is_contiguous()
        or not y.is_contiguous()
        or gate.stride(-1) != 1
    ):
        raise ValueError(
            "Gated residual expects contiguous B,T,D and unit-stride B,1,D"
        )
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _residual[(triton.cdiv(x.numel(), 256),)](
            x,
            y,
            gate,
            out,
            x.shape[1],
            x.shape[2],
            gate.stride(0),
            x.numel(),
            256,
        )
    return out


def gelu_mul(gate, up):
    _lowp(gate, up)
    if gate.shape != up.shape or not gate.is_contiguous() or not up.is_contiguous():
        raise ValueError("GELU inputs must have matching contiguous layouts")
    out = torch.empty_like(gate)
    with torch.cuda.device(gate.device):
        _gelu_mul[(triton.cdiv(gate.numel(), 256),)](gate, up, out, gate.numel(), 256)
    return out


@triton.jit
def _rmsnorm_affine(
    X,
    S,
    H,
    OUT,
    D: tl.constexpr,
    T: tl.constexpr,
    STRIDE: tl.constexpr,
    ADAPTIVE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    valid = cols < D
    x = tl.load(X + row * D + cols, valid, 0)
    xf = tl.where(valid, x.to(tl.float32), 0.0)
    inv = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + EPS)
    off = cols + (row // T) * STRIDE if ADAPTIVE else cols
    scale = tl.load(S + off, valid, 0).to(tl.float32)
    value = (xf * inv) * (1.0 + scale)
    if ADAPTIVE:
        shift = tl.load(H + off, valid, 0).to(tl.float32)
        value = value + shift
    tl.store(OUT + row * D + cols, value.to(x.dtype), valid)


def rmsnorm_affine(x, scale, shift=None, *, eps=1e-6):
    """Single-pass Gemma RMSNorm (+ optional AdaRMS modulation) in FP32 registers."""
    _lowp(x)
    if x.ndim != 3 or not x.is_contiguous():
        raise ValueError("RMSNorm affine requires contiguous B,T,D tensor")
    b, t, d = x.shape
    if d < 1 or d > 65536:
        raise ValueError("Unsupported RMSNorm feature dimension")
    expected = (b, 1, d) if shift is not None else (d,)
    if scale.shape != expected or (shift is not None and shift.shape != expected):
        raise ValueError("Incompatible norm scale/shift shape")
    valid_dtypes = (torch.float32, torch.bfloat16, torch.float16)
    for tensor in (scale, shift):
        if tensor is not None and (
            tensor.device != x.device
            or tensor.dtype not in valid_dtypes
            or tensor.stride(-1) != 1
        ):
            raise ValueError(
                "Norm scale and shift must be floating point on the input device"
            )
    if shift is not None and scale.stride() != shift.stride():
        raise ValueError("Modulation layouts must match")
    out = torch.empty_like(x)
    block = max(128, triton.next_power_of_2(d))
    with torch.cuda.device(x.device):
        _rmsnorm_affine[(b * t,)](
            x,
            scale,
            shift if shift is not None else scale,
            out,
            d,
            t,
            scale.stride(0),
            shift is not None,
            float(eps),
            block,
            num_warps=4 if d <= 2048 else 8,
        )
    return out


@triton.jit
def _modulate(
    X,
    S,
    H,
    OUT,
    T: tl.constexpr,
    D: tl.constexpr,
    SS: tl.constexpr,
    HS: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    x = tl.load(X + i, valid, 0)
    row = i // (T * D)
    col = i % D
    scale = tl.load(S + row * SS + col, valid, 0).to(tl.float32)
    shift = tl.load(H + row * HS + col, valid, 0).to(tl.float32)
    scale = 1.0 + scale
    product = x.to(tl.float32) * scale
    tl.store(OUT + i, (product + shift).to(x.dtype), valid)


def modulate(x, scale, shift):
    _lowp(x, scale, shift)
    if (
        x.ndim != 3
        or scale.shape != (x.shape[0], 1, x.shape[2])
        or shift.shape != scale.shape
        or not x.is_contiguous()
        or scale.stride(-1) != 1
        or shift.stride(-1) != 1
    ):
        raise ValueError("Modulation expects contiguous B,T,D and unit-stride B,1,D")
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _modulate[(triton.cdiv(x.numel(), 256),)](
            x,
            scale,
            shift,
            out,
            x.shape[1],
            x.shape[2],
            scale.stride(0),
            shift.stride(0),
            x.numel(),
            256,
        )
    return out


@triton.jit
def _rmsnorm_kernel(
    X,
    W,
    Y,
    SX,
    SY,
    D: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < D
    x = tl.load(X + row * SX + col, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    rstd = libdevice.rsqrt(var + EPS) if ROUND_BF16 else tl.rsqrt(var + EPS)
    w = tl.load(W + col, mask=mask, other=0.0).to(tl.float32)
    normed = (x * rstd).to(tl.bfloat16).to(tl.float32) if ROUND_BF16 else (x * rstd)
    tl.store(Y + row * SY + col, (normed * w).to(tl.bfloat16), mask=mask)


def fused_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    round_bf16: bool = False,
) -> torch.Tensor:
    """Single-pass BF16 RMSNorm with optional eager-BF16 intermediate rounding."""
    d = x.shape[-1]
    rows = x.numel() // d
    x2 = x.view(rows, d) if x.stride(-1) == 1 else x.contiguous().view(rows, d)
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    y2 = y.view(rows, d)
    block = triton.next_power_of_2(d)
    with torch.cuda.device(x.device):
        _rmsnorm_kernel[(rows,)](
            x2,
            weight.contiguous(),
            y2,
            x2.stride(0),
            y2.stride(0),
            d,
            float(eps),
            block,
            ROUND_BF16=round_bf16,
            num_warps=4 if block <= 2048 else 8,
        )
    return y


@triton.jit
def _residual_rmsnorm_kernel(
    X,
    RES,
    W,
    NEW_RES,
    Y,
    SX,
    SR,
    D: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < D
    x = tl.load(X + row * SX + col, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(RES + row * SR + col, mask=mask, other=0.0).to(tl.float32)
    rf = x + r
    summed = rf.to(tl.bfloat16)
    tl.store(NEW_RES + row * D + col, summed, mask=mask)
    s_f32 = summed.to(tl.float32) if ROUND_BF16 else rf
    var = tl.sum(s_f32 * s_f32, axis=0) / D
    rstd = libdevice.rsqrt(var + EPS) if ROUND_BF16 else tl.rsqrt(var + EPS)
    w = tl.load(W + col, mask=mask, other=1.0).to(tl.float32)
    normed = (
        (s_f32 * rstd).to(tl.bfloat16).to(tl.float32) if ROUND_BF16 else (s_f32 * rstd)
    )
    tl.store(Y + row * D + col, (normed * w).to(tl.bfloat16), mask=mask)


def fused_residual_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    round_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass `(x + residual, RMSNorm(x + residual))` for BF16 Transformers."""
    d = x.shape[-1]
    rows = x.numel() // d
    x2 = x.view(rows, d) if x.stride(-1) == 1 else x.contiguous().view(rows, d)
    r2 = (
        residual.view(rows, d)
        if residual.stride(-1) == 1
        else residual.contiguous().view(rows, d)
    )
    new_res = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    block = triton.next_power_of_2(d)
    with torch.cuda.device(x.device):
        _residual_rmsnorm_kernel[(rows,)](
            x2,
            r2,
            weight.contiguous(),
            new_res.view(rows, d),
            y.view(rows, d),
            x2.stride(0),
            r2.stride(0),
            d,
            float(eps),
            block,
            ROUND_BF16=round_bf16,
            num_warps=4 if block <= 2048 else 8,
        )
    return new_res, y


@triton.jit
def _residual_layernorm_kernel(
    X,
    RES,
    W,
    B,
    NEW_RES,
    Y,
    D: tl.constexpr,
    EPS: tl.constexpr,
    HAS_AFFINE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < D
    x = tl.load(X + row * D + col, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(RES + row * D + col, mask=mask, other=0.0).to(tl.float32)
    summed = (x + r).to(tl.bfloat16)
    tl.store(NEW_RES + row * D + col, summed, mask=mask)
    s = summed.to(tl.float32)
    mean = tl.sum(s, axis=0) / D
    diff = tl.where(mask, s - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    y = diff * libdevice.rsqrt(var + EPS)
    if HAS_AFFINE:
        w = tl.load(W + col, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(B + col, mask=mask, other=0.0).to(tl.float32)
        y = y * w + b
    tl.store(Y + row * D + col, y.to(tl.bfloat16), mask=mask)


def fused_residual_layernorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    eps: float = 1e-6,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass `(x + residual, LayerNorm(x + residual))` with optional affine."""
    d = x.shape[-1]
    rows = x.numel() // d
    new_res = torch.empty_like(x)
    y = torch.empty_like(x)
    has_affine = weight is not None and bias is not None
    block = triton.next_power_of_2(d)
    with torch.cuda.device(x.device):
        _residual_layernorm_kernel[(rows,)](
            x.contiguous(),
            residual.contiguous(),
            weight if has_affine else x,
            bias if has_affine else x,
            new_res,
            y,
            d,
            float(eps),
            has_affine,
            block,
            num_warps=4 if block <= 2048 else 8,
        )
    return new_res, y


@triton.jit
def _layernorm_modulation_kernel(
    X,
    SCALE,
    SHIFT,
    Y,
    T: tl.constexpr,
    D: tl.constexpr,
    S_STRIDE: tl.constexpr,
    PER_TOKEN: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < D
    x = tl.load(X + row * D + col, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / D
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    normed = (diff * libdevice.rsqrt(var + EPS)).to(tl.bfloat16).to(tl.float32)
    s_row = row if PER_TOKEN else (row // T)
    sc = tl.load(SCALE + s_row * S_STRIDE + col, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(SHIFT + s_row * S_STRIDE + col, mask=mask, other=0.0).to(tl.float32)
    width = (1.0 + sc).to(tl.bfloat16).to(tl.float32)
    prod = (normed * width).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + row * D + col, (prod + sh).to(tl.bfloat16), mask=mask)


def fused_layernorm_modulation(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Single-pass non-affine LayerNorm + AdaLN modulation `(1 + scale) * ln(x) + shift`."""
    bsz, t_len, d = x.shape
    rows = bsz * t_len
    per_token = scale.ndim == 3 and scale.shape[1] == t_len
    s2 = scale.reshape(-1, d)
    sh2 = shift.reshape(-1, d)
    y = torch.empty_like(x)
    block = triton.next_power_of_2(d)
    with torch.cuda.device(x.device):
        _layernorm_modulation_kernel[(rows,)](
            x.contiguous(),
            s2,
            sh2,
            y,
            t_len,
            d,
            s2.stride(0),
            per_token,
            float(eps),
            block,
            num_warps=4 if block <= 2048 else 8,
        )
    return y


@triton.jit
def _swiglu_packed_kernel(
    GU,
    OUT,
    INTER: tl.constexpr,
    BLOCK: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < INTER
    base = row * (2 * INTER)
    g = tl.load(GU + base + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU + base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
    act = silu_fp32(g)
    if ROUND_BF16:
        act = act.to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + row * INTER + offs, (act * u).to(tl.bfloat16), mask=mask)


def fused_swiglu(gate_up: torch.Tensor, *, round_bf16: bool = False) -> torch.Tensor:
    """Single-pass SwiGLU directly from packed `(..., 2*I)` gate+up projection."""
    gu = gate_up.contiguous()
    inter = gu.shape[-1] // 2
    rows = gu.numel() // (2 * inter)
    out = torch.empty((*gu.shape[:-1], inter), device=gu.device, dtype=gu.dtype)
    block = 512
    with torch.cuda.device(gu.device):
        _swiglu_packed_kernel[(rows, triton.cdiv(inter, block))](
            gu, out, INTER=inter, BLOCK=block, ROUND_BF16=round_bf16
        )
    return out


@triton.jit
def _gelu_tanh_kernel(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + idx, gelu_tanh_fp32(x).to(tl.bfloat16), mask=mask)


def fused_gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """Single-pass BF16 tanh-approximate GELU."""
    y = torch.empty_like(x)
    n = x.numel()
    with torch.cuda.device(x.device):
        _gelu_tanh_kernel[(triton.cdiv(n, 256),)](
            x.contiguous(), y, n, 256, num_warps=4
        )
    return y
