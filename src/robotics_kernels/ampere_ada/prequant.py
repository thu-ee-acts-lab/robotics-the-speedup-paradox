"""Unified Triton row-wise Pre-Quant kernels for Rule 1 (GEMM-In Fusion).

Covers:
  1. RMSNorm (+ optional AdaRMS modulation) -> INT8 / INT4 PackedActivations
     (Gemma/PI0.5 with scale_offset=1.0, Qwen2/Llama/DynamicVLA with scale_offset=0.0).
  2. SiLU(gate) * up -> INT8 / INT4 PackedActivation (inline ALU, Qwen2/Llama/DynamicVLA).
  3. AdaLN modulation (+ optional LayerNorm + optional gated residual) and dual-bit
     (INT4 + INT8) single-pass modulation -> PackedActivation / PackedActivations.
  4. Affine LayerNorm, residual + RMSNorm, and SDPA BHSD transpose -> PackedActivation(s).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..common.activations import silu_fp32
from ..common.packed import PackedInputBundle
from .integer import PackedActivation, alloc_packed_activation, store_quant_row


@dataclass
class PackedActivations(PackedInputBundle):
    """Internal model boundary carrying only the requested integer formats."""

    packs: dict[int, PackedActivation]

    def for_bits(self, bits: int) -> PackedActivation:
        if bits not in self.packs:
            raise ValueError("A consumer requested an unprepared integer format")
        return self.packs[bits]

    def select_for(self, consumer) -> PackedActivation:
        return self.for_bits(consumer.bits)

    def with_leading_shape(self, shape: tuple[int, ...]) -> PackedActivations:
        shape = tuple(shape)
        if (
            not shape
            or min(shape) < 1
            or any(
                math.prod(shape) != pack.data.shape[0] for pack in self.packs.values()
            )
        ):
            raise ValueError("Packed leading shape must preserve the row count")
        return PackedActivations(
            {bits: replace(pack, shape=shape) for bits, pack in self.packs.items()}
        )


@triton.jit
def _rmsnorm_quant_kernel(
    X,
    W,
    SCALE,
    SHIFT,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    TOKENS: tl.constexpr,
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    SCALE_OFFSET: tl.constexpr,
    HAS_MOD: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    valid = idx < K
    x = tl.load(X + row * K + idx, valid, 0)
    xf = tl.where(valid, x.to(tl.float32), 0.0)
    mean_sq = tl.sum(xf * xf, 0) / K
    inv = tl.rsqrt(mean_sq + EPS)
    if HAS_MOD:
        normed = xf * inv
        off = (row // TOKENS) * K + idx
        sc = tl.load(SCALE + off, valid, 0).to(tl.float32)
        sh = tl.load(SHIFT + off, valid, 0).to(tl.float32)
        value = tl.where(valid, normed * (1.0 + sc) + sh, 0.0)
    else:
        w = tl.load(W + idx, valid, 0).to(tl.float32)
        normed = (xf * inv) * (SCALE_OFFSET + w)
        value = tl.where(valid, normed, 0.0)
    store_quant_row(value, row, Q, S, PAD, BITS, BLOCK)


@triton.jit
def _silu_mul_quant_kernel(
    GATE,
    UP,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,
    SG: tl.constexpr,
    SU: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    valid = idx < K
    g = tl.load(GATE + row * SG + idx, valid, 0).to(tl.float32)
    u = tl.load(UP + row * SU + idx, valid, 0).to(tl.float32)
    val = tl.where(valid, silu_fp32(g) * u, 0.0)
    store_quant_row(val, row, Q, S, PAD, BITS, BLOCK)


@triton.jit
def _dual_modulation_quant_kernel(
    X,
    SCALE,
    SHIFT,
    Q8,
    S8,
    Q4,
    S4,
    K: tl.constexpr,
    PAD: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    FUSE_NORM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    valid = idx < K
    xf = tl.load(X + row * K + idx, valid, 0).to(tl.float32)
    if FUSE_NORM:
        mean = tl.sum(tl.where(valid, xf, 0.0), 0) / K
        centered = tl.where(valid, xf - mean, 0.0)
        var = tl.sum(centered * centered, 0) / K
        x_in = centered * tl.rsqrt(var + EPS)
    else:
        x_in = xf
    off = (row // TOKENS) * K + idx
    sc = tl.load(SCALE + off, valid, 0).to(tl.float32)
    sh = tl.load(SHIFT + off, valid, 0).to(tl.float32)
    value = tl.where(valid, x_in * (1.0 + sc) + sh, 0.0)
    # Single max(|value|) reduction shared by both INT8 and INT4 outputs.
    maximum = tl.max(tl.abs(value), 0)
    s8 = tl.where(maximum > 0, maximum * (1.0 / 127.0), 1.0)
    s4 = tl.where(maximum > 0, maximum * (1.0 / 7.0), 1.0)
    tl.store(S8 + row, s8)
    tl.store(S4 + row, s4)
    q8 = libdevice.nearbyint(value * (1.0 / s8))
    q8 = tl.minimum(tl.maximum(q8, -127), 127).to(tl.int8)
    tl.store(Q8 + row * PAD + idx, q8, idx < PAD)
    q4 = libdevice.nearbyint(value * (1.0 / s4))
    q4 = tl.minimum(tl.maximum(q4, -7), 7).to(tl.int32) & 15
    pairs = tl.reshape(q4, (BLOCK // 2, 2))
    packed = tl.sum(pairs << (tl.arange(0, 2)[None, :] * 4), 1).to(tl.uint8)
    pair_idx = tl.arange(0, BLOCK // 2)
    tl.store(Q4 + row * (PAD // 2) + pair_idx, packed, pair_idx < PAD // 2)


def prepare_rmsnorm_quant(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bits: int,
    *,
    eps: float = 1e-6,
    scale_offset: float = 0.0,
    cond_scale: torch.Tensor | None = None,
    cond_shift: torch.Tensor | None = None,
) -> PackedActivations:
    """Fuse RMSNorm (+ optional AdaRMS) directly into INT8/INT4 PackedActivations."""
    if (
        bits not in (4, 8)
        or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float32)
        or x.ndim < 2
    ):
        raise ValueError(
            "Expected CUDA BF16/FP32 tensor with ndim>=2 and bits in (4, 8)"
        )
    x_c = x.contiguous()
    k = x_c.shape[-1]
    rows = x_c.numel() // k
    pad = triton.cdiv(k, 128) * 128
    block = max(128, triton.next_power_of_2(pad))
    has_mod = cond_scale is not None and cond_shift is not None
    if has_mod:
        scale_t = cond_scale.reshape(-1, k).contiguous()
        shift_t = cond_shift.reshape(-1, k).contiguous()
        tokens = rows // scale_t.shape[0]
        w_t = x_c
    else:
        if weight is None:
            raise ValueError("RMSNorm weight is required when cond_scale is None")
        w_t = weight.contiguous()
        scale_t = x_c
        shift_t = x_c
        tokens = 1
    q, s = alloc_packed_activation(rows, pad, bits, x_c.device)
    with torch.cuda.device(x_c.device):
        _rmsnorm_quant_kernel[(rows,)](
            x_c,
            w_t,
            scale_t,
            shift_t,
            q,
            s,
            K=k,
            PAD=pad,
            TOKENS=tokens,
            BITS=bits,
            BLOCK=block,
            EPS=float(eps),
            SCALE_OFFSET=float(scale_offset),
            HAS_MOD=has_mod,
            num_warps=4 if pad <= 2048 else 8,
        )
    return PackedActivations(
        {bits: PackedActivation(q, s, tuple(x_c.shape[:-1]), k, bits)}
    )


def prepare_silu_mul_quant(
    gate: torch.Tensor, up: torch.Tensor, bits: int
) -> PackedActivation:
    """Fuse SiLU(gate) * up directly into INT8/INT4 PackedActivation."""
    if (
        bits not in (4, 8)
        or not gate.is_cuda
        or gate.dtype != torch.bfloat16
        or up.shape != gate.shape
        or up.dtype != gate.dtype
    ):
        raise ValueError(
            "Expected matching CUDA BF16 gate/up tensors and bits in (4,8)"
        )
    g_c = gate if gate.stride(-1) == 1 else gate.contiguous()
    u_c = up if up.stride(-1) == 1 else up.contiguous()
    k = g_c.shape[-1]
    rows = g_c.numel() // k
    pad = triton.cdiv(k, 128) * 128
    block = max(128, triton.next_power_of_2(pad))
    q, s = alloc_packed_activation(rows, pad, bits, g_c.device)
    sg = g_c.stride(-2) if g_c.ndim >= 2 else k
    su = u_c.stride(-2) if u_c.ndim >= 2 else k
    with torch.cuda.device(g_c.device):
        _silu_mul_quant_kernel[(rows,)](
            g_c,
            u_c,
            q,
            s,
            K=k,
            PAD=pad,
            BITS=bits,
            BLOCK=block,
            SG=sg,
            SU=su,
            num_warps=4 if pad <= 2048 else 8,
        )
    return PackedActivation(q, s, tuple(g_c.shape[:-1]), k, bits)


def prepare_dual_modulation_quant(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    eps: float | None = None,
) -> PackedActivations:
    """Single-pass [LayerNorm] + AdaLN -> simultaneous INT8 and INT4 PackedActivations."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 3:
        raise ValueError("Expected 3D CUDA BF16 tensor [B, T, K]")
    b, t, k = x.shape
    rows = b * t
    pad = triton.cdiv(k, 128) * 128
    block = max(128, triton.next_power_of_2(pad))
    x_c = x.contiguous()
    s_c = scale.reshape(b, k).contiguous()
    sh_c = shift.reshape(b, k).contiguous()
    q8, s8 = alloc_packed_activation(rows, pad, 8, x_c.device)
    q4, s4 = alloc_packed_activation(rows, pad, 4, x_c.device)
    fuse_norm = eps is not None
    with torch.cuda.device(x_c.device):
        _dual_modulation_quant_kernel[(rows,)](
            x_c,
            s_c,
            sh_c,
            q8,
            s8,
            q4,
            s4,
            K=k,
            PAD=pad,
            TOKENS=t,
            BLOCK=block,
            EPS=float(eps) if fuse_norm else 1e-6,
            FUSE_NORM=fuse_norm,
            num_warps=4 if pad <= 2048 else 8,
        )
    return PackedActivations(
        {
            8: PackedActivation(q8, s8, (b, t), k, 8),
            4: PackedActivation(q4, s4, (b, t), k, 4),
        }
    )


@triton.jit
def _layernorm_quant_kernel(
    X,
    W,
    B,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < K
    x = tl.load(X + row * K + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / K
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / K
    inv = tl.rsqrt(var + EPS)
    y = diff * inv
    w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
    y = y * w
    if HAS_BIAS:
        b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
        y = y + b
    y = tl.where(mask, y, 0.0)
    store_quant_row(y, row, Q, S, PAD, BITS, BLOCK)


@triton.jit
def _residual_rmsnorm_quant_kernel(
    X,
    D,
    W,
    OUT,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < K
    x = tl.load(X + row * K + cols, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(D + row * K + cols, mask=mask, other=0.0).to(tl.float32)
    rf = x + d
    tl.store(OUT + row * K + cols, rf.to(tl.bfloat16), mask=mask)
    inv = tl.rsqrt(tl.sum(rf * rf, axis=0) / K + EPS)
    w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
    y = tl.where(mask, rf * inv * w, 0.0)
    store_quant_row(y, row, Q, S, PAD, BITS, BLOCK)


def prepare_layernorm_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    bits: int,
    *,
    eps: float = 1e-6,
) -> PackedActivations:
    """Single-pass affine LayerNorm -> INT8/INT4 PackedActivations (Rule 1)."""
    if bits not in (4, 8) or not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim < 2:
        raise ValueError("Expected CUDA BF16 tensor with ndim>=2 and bits in (4, 8)")
    x_c = x.contiguous()
    k = x_c.shape[-1]
    rows = x_c.numel() // k
    pad = triton.cdiv(k, 128) * 128
    block = max(128, triton.next_power_of_2(pad))
    w_c = weight.contiguous()
    has_bias = bias is not None
    b_c = bias.contiguous() if has_bias else w_c
    q, s = alloc_packed_activation(rows, pad, bits, x_c.device)
    with torch.cuda.device(x_c.device):
        _layernorm_quant_kernel[(rows,)](
            x_c,
            w_c,
            b_c,
            q,
            s,
            K=k,
            PAD=pad,
            BITS=bits,
            BLOCK=block,
            EPS=float(eps),
            HAS_BIAS=has_bias,
            num_warps=4 if pad <= 2048 else 8,
        )
    return PackedActivations(
        {bits: PackedActivation(q, s, tuple(x_c.shape[:-1]), k, bits)}
    )


def prepare_residual_rmsnorm_quant(
    x: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    bits: int,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, PackedActivations]:
    """Single-pass (x + delta) + RMSNorm -> (updated_residual, PackedActivations)."""
    if (
        bits not in (4, 8)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or delta.shape != x.shape
    ):
        raise ValueError("Expected matching CUDA BF16 tensors and bits in (4, 8)")
    x_c = x.contiguous()
    d_c = delta.contiguous()
    k = x_c.shape[-1]
    rows = x_c.numel() // k
    pad = triton.cdiv(k, 128) * 128
    block = max(128, triton.next_power_of_2(pad))
    w_c = weight.contiguous()
    out = torch.empty_like(x_c)
    q, s = alloc_packed_activation(rows, pad, bits, x_c.device)
    with torch.cuda.device(x_c.device):
        _residual_rmsnorm_quant_kernel[(rows,)](
            x_c,
            d_c,
            w_c,
            out,
            q,
            s,
            K=k,
            PAD=pad,
            BITS=bits,
            BLOCK=block,
            EPS=float(eps),
            num_warps=4 if pad <= 2048 else 8,
        )
    return out, PackedActivations(
        {bits: PackedActivation(q, s, tuple(x_c.shape[:-1]), k, bits)}
    )


@triton.jit
def _bhsd_quant_kernel(
    Y,
    Q,
    S,
    T_TOTAL,
    T_START,
    T_LEN,
    H: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    PAD: tl.constexpr,
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // T_LEN
    t = T_START + (row % T_LEN)
    cols = tl.arange(0, BLOCK)
    mask = cols < K
    h = cols // D
    d = cols % D
    y_off = ((b * H + h) * T_TOTAL + t) * D + d
    y = tl.load(Y + y_off, mask=mask, other=0.0).to(tl.float32)
    y = tl.where(mask, y, 0.0)
    store_quant_row(y, row, Q, S, PAD, BITS, BLOCK)


def prepare_bhsd_quant(
    y: torch.Tensor,
    bits: int,
    *,
    t_start: int = 0,
    t_len: int | None = None,
    squeeze_batch: bool = False,
) -> PackedActivation:
    """Fuse SDPA (B, H, T, D) transpose+reshape directly into INT8/INT4 PackedActivation."""
    if bits not in (4, 8) or not y.is_cuda or y.dtype != torch.bfloat16 or y.ndim != 4:
        raise ValueError("Expected 4D CUDA BF16 (B, H, T, D) tensor and bits in (4, 8)")
    y_c = y if y.is_contiguous() else y.contiguous()
    b, h, t_total, d = y_c.shape
    length = t_total - t_start if t_len is None else t_len
    k = h * d
    rows = b * length
    pad = triton.cdiv(k, 128) * 128
    block = max(128, triton.next_power_of_2(pad))
    q, s = alloc_packed_activation(rows, pad, bits, y_c.device)
    with torch.cuda.device(y_c.device):
        _bhsd_quant_kernel[(rows,)](
            y_c,
            q,
            s,
            t_total,
            t_start,
            length,
            H=h,
            D=d,
            K=k,
            PAD=pad,
            BITS=bits,
            BLOCK=block,
            num_warps=4 if pad <= 2048 else 8,
        )
    shape = (length,) if squeeze_batch else (b, length)
    return PackedActivation(q, s, shape, k, bits)


@triton.jit
def _pack_modulated_row(
    x,
    row,
    SCALE,
    SHIFT,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    TOKENS: tl.constexpr,
    SS: tl.constexpr,
    HS: tl.constexpr,
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.arange(0, BLOCK)
    valid = index < K
    cond_row = row // TOKENS
    scale = tl.load(SCALE + cond_row * SS + index, valid, 0).to(tl.float32)
    shift = tl.load(SHIFT + cond_row * HS + index, valid, 0).to(tl.float32)
    value = tl.where(valid, x.to(tl.float32) * (1.0 + scale) + shift, 0.0)
    store_quant_row(value, row, Q, S, PAD, BITS, BLOCK)


@triton.jit
def _prepare_modulation_kernel(
    X,
    SCALE,
    SHIFT,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    TOKENS: tl.constexpr,
    SS: tl.constexpr,
    HS: tl.constexpr,
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    index = tl.arange(0, BLOCK)
    x = tl.load(X + row * K + index, index < K, 0)
    _pack_modulated_row(x, row, SCALE, SHIFT, Q, S, K, PAD, TOKENS, SS, HS, BITS, BLOCK)


@triton.jit
def _normalize_pack_row(
    x,
    row,
    SCALE,
    SHIFT,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    TOKENS: tl.constexpr,
    SS: tl.constexpr,
    HS: tl.constexpr,
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
):
    index = tl.arange(0, BLOCK)
    valid = index < K
    value = x.to(tl.float32)
    mean = tl.sum(value, 0) / K
    centered = tl.where(valid, value - mean, 0.0)
    variance = tl.sum(centered * centered, 0) / K
    normalized = centered * tl.rsqrt(variance + EPS)
    _pack_modulated_row(
        normalized, row, SCALE, SHIFT, Q, S, K, PAD, TOKENS, SS, HS, BITS, BLOCK
    )


@triton.jit
def _prepare_norm_modulation_kernel(
    X,
    SCALE,
    SHIFT,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    TOKENS: tl.constexpr,
    SS: tl.constexpr,
    HS: tl.constexpr,
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    index = tl.arange(0, BLOCK)
    x = tl.load(X + row * K + index, index < K, 0)
    _normalize_pack_row(
        x, row, SCALE, SHIFT, Q, S, K, PAD, TOKENS, SS, HS, BITS, BLOCK, EPS
    )


@triton.jit
def _prepare_residual_norm_modulation_kernel(
    X,
    SCALE,
    SHIFT,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    TOKENS: tl.constexpr,
    SS: tl.constexpr,
    HS: tl.constexpr,
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    Y,
    GATE,
    GS: tl.constexpr,
    RESIDUAL,
):
    row = tl.program_id(0)
    index = tl.arange(0, BLOCK)
    valid = index < K
    x = tl.load(X + row * K + index, valid, 0)
    y = tl.load(Y + row * K + index, valid, 0).to(tl.float32)
    gate = tl.load(GATE + (row // TOKENS) * GS + index, valid, 0).to(tl.float32)
    residual = x.to(tl.float32) + y * gate
    tl.store(RESIDUAL + row * K + index, residual.to(x.dtype), valid)
    _normalize_pack_row(
        residual, row, SCALE, SHIFT, Q, S, K, PAD, TOKENS, SS, HS, BITS, BLOCK, EPS
    )


def prepare_modulation(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, bits: int
) -> PackedActivation:
    return _prepare_modulation_impl(x, scale, shift, bits)


def prepare_norm_modulation(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    bits: int,
    *,
    eps: float,
) -> PackedActivation:
    """Fuse non-affine LayerNorm into packing; FP32 reduction order may differ."""
    if eps is None:
        raise ValueError("LayerNorm epsilon must be finite and positive")
    return _prepare_modulation_impl(x, scale, shift, bits, eps=eps)


def prepare_residual_norm_modulation(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    bits: int,
    *,
    eps: float,
) -> tuple[torch.Tensor, PackedActivation]:
    """Return the exact BF16 residual and its fused normalized integer pack."""
    if eps is None:
        raise ValueError("LayerNorm epsilon must be finite and positive")
    return _prepare_modulation_impl(x, scale, shift, bits, eps=eps, residual=(y, gate))


def _prepare_modulation_impl(x, scale, shift, bits, *, eps=None, residual=None):
    if eps is not None:
        if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("LayerNorm epsilon must be finite and positive")
        eps = float(eps)
    if (
        bits not in (4, 8)
        or x.ndim != 3
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        raise ValueError(
            "Modulation packing requires contiguous CUDA BF16 B,T,D and bits=4 or 8"
        )
    b, tokens, k = x.shape
    if min(b, tokens, k) < 1 or k > 65536:
        raise ValueError("Unsupported modulation dimensions")
    for value in (scale, shift):
        if (
            value.shape != (b, 1, k)
            or value.dtype != x.dtype
            or value.device != x.device
        ):
            raise ValueError(
                "Modulation scale and shift must match B,1,D, dtype and device"
            )
    if scale.stride(-1) != 1:
        scale = scale.contiguous()
    if shift.stride(-1) != 1:
        shift = shift.contiguous()
    if residual is not None:
        y, gate = residual
        if (
            y.shape != x.shape
            or y.dtype != x.dtype
            or y.device != x.device
            or not y.is_contiguous()
            or gate.shape != (b, 1, k)
            or gate.dtype != x.dtype
            or gate.device != x.device
        ):
            raise ValueError("Residual operands must match BF16 input and B,1,D gate")
        if gate.stride(-1) != 1:
            gate = gate.contiguous()
        residual_out = torch.empty_like(x)
    rows, padded = b * tokens, triton.cdiv(k, 128) * 128
    data, scales = alloc_packed_activation(rows, padded, bits, x.device)
    with torch.cuda.device(x.device):
        kernel = (
            _prepare_modulation_kernel
            if eps is None
            else _prepare_norm_modulation_kernel
        )
        extra = {} if eps is None else {"EPS": eps}
        if residual is not None:
            kernel = _prepare_residual_norm_modulation_kernel
            extra.update(Y=y, GATE=gate, GS=gate.stride(0), RESIDUAL=residual_out)
        kernel[(rows,)](
            x,
            scale,
            shift,
            data,
            scales,
            k,
            padded,
            tokens,
            scale.stride(0),
            shift.stride(0),
            bits,
            triton.next_power_of_2(padded),
            num_warps=4 if padded <= 2048 else 8,
            **extra,
        )
    packed = PackedActivation(data, scales, (b, tokens), k, bits)
    return packed if residual is None else (residual_out, packed)
