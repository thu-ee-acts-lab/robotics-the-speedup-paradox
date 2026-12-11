"""Cosmos-specific Triton kernels (3D DiT QK-Norm+RoPE & Wan/Cosmos 3D VAE channel norm).

Kept scoped to `optimizations/cosmos/` rather than `robotics_kernels/common/`
because both kernels rely on Cosmos-specific tensor layouts and mathematical
recipes (raw 3D angle freqs on power-of-two BSHD heads; Wan/Cosmos VAE channel
RMS normalization with gamma/bias/SiLU).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from robotics_kernels.common.activations import silu_fp32


@triton.jit
def _rmsnorm_rope_qk_2d_kernel(
    Q,
    K,
    QW,
    KW,
    FREQS,
    Q_OUT,
    K_OUT,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    EPS: tl.constexpr,
):
    tok = tl.program_id(0)
    s = tok % S
    h = tl.arange(0, H)[:, None]
    d = tl.arange(0, HALF)[None, :]

    f_base = s * D
    f_lo = tl.load(FREQS + f_base + d).to(tl.float32)
    f_hi = tl.load(FREQS + f_base + HALF + d).to(tl.float32)
    cos_lo = tl.cos(f_lo)
    sin_lo = tl.sin(f_lo)
    cos_hi = tl.cos(f_hi)
    sin_hi = tl.sin(f_hi)

    row_off = tok * H * D + h * D

    q_lo = tl.load(Q + row_off + d).to(tl.float32)
    q_hi = tl.load(Q + row_off + HALF + d).to(tl.float32)
    qw_lo = tl.load(QW + d).to(tl.float32)
    qw_hi = tl.load(QW + HALF + d).to(tl.float32)
    q_ms = (tl.sum(q_lo * q_lo, axis=1) + tl.sum(q_hi * q_hi, axis=1)) / D
    q_inv = tl.rsqrt(q_ms + EPS)[:, None]
    qn_lo = q_lo * q_inv * qw_lo
    qn_hi = q_hi * q_inv * qw_hi
    tl.store(Q_OUT + row_off + d, (qn_lo * cos_lo - qn_hi * sin_lo).to(tl.bfloat16))
    tl.store(
        Q_OUT + row_off + HALF + d, (qn_hi * cos_hi + qn_lo * sin_hi).to(tl.bfloat16)
    )

    k_lo = tl.load(K + row_off + d).to(tl.float32)
    k_hi = tl.load(K + row_off + HALF + d).to(tl.float32)
    kw_lo = tl.load(KW + d).to(tl.float32)
    kw_hi = tl.load(KW + HALF + d).to(tl.float32)
    k_ms = (tl.sum(k_lo * k_lo, axis=1) + tl.sum(k_hi * k_hi, axis=1)) / D
    k_inv = tl.rsqrt(k_ms + EPS)[:, None]
    kn_lo = k_lo * k_inv * kw_lo
    kn_hi = k_hi * k_inv * kw_hi
    tl.store(K_OUT + row_off + d, (kn_lo * cos_lo - kn_hi * sin_lo).to(tl.bfloat16))
    tl.store(
        K_OUT + row_off + HALF + d, (kn_hi * cos_hi + kn_lo * sin_hi).to(tl.bfloat16)
    )


def rmsnorm_rope_qk_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    freqs: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse Q/K RMSNorm + half-split 3D RoPE for contiguous CUDA BF16 [B, S, H, D]."""
    if (
        not q.is_cuda
        or not k.is_cuda
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or q.ndim != 4
        or k.shape != q.shape
    ):
        raise ValueError("Expected matching CUDA BF16 [B, S, H, D] q and k tensors")
    b, s, h, d = q.shape
    if d < 2 or d % 2 != 0 or (d & (d - 1)) != 0 or (h & (h - 1)) != 0:
        raise ValueError(
            f"Expected power-of-two head count and even power-of-two head_dim, got H={h}, D={d}"
        )
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    qw_c = q_weight.contiguous()
    kw_c = k_weight.contiguous()
    f_c = freqs.reshape(s, d).contiguous()
    q_out = torch.empty_like(q_c)
    k_out = torch.empty_like(k_c)
    with torch.cuda.device(q_c.device):
        _rmsnorm_rope_qk_2d_kernel[(b * s,)](
            q_c,
            k_c,
            qw_c,
            kw_c,
            f_c,
            q_out,
            k_out,
            S=s,
            H=h,
            D=d,
            HALF=d // 2,
            EPS=float(eps),
            num_warps=4,
        )
    return q_out, k_out


@triton.jit
def _vae_norm_affine(
    X,
    NORM,
    GAMMA,
    BIAS,
    OUT,
    C: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    X0: tl.constexpr,
    X1: tl.constexpr,
    X2: tl.constexpr,
    X3: tl.constexpr,
    X4: tl.constexpr,
    O0: tl.constexpr,
    O1: tl.constexpr,
    O2: tl.constexpr,
    O3: tl.constexpr,
    O4: tl.constexpr,
    TOTAL: tl.constexpr,
    CHANNEL_LAST: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SCALAR_BIAS: tl.constexpr,
    ACTIVATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < TOTAL
    if CHANNEL_LAST:
        c = i % C
        pixel = i // C
        b = pixel // (T * H * W)
        t = pixel // (H * W) % T
        h = pixel // W % H
        w = pixel % W
    else:
        w = i % W
        h = i // W % H
        t = i // (W * H) % T
        c = i // (W * H * T) % C
        b = i // (W * H * T * C)
        pixel = b * T * H * W + t * H * W + h * W + w
    xi = b * X0 + c * X1 + t * X2 + h * X3 + w * X4
    oi = b * O0 + c * O1 + t * O2 + h * O3 + w * O4
    x = tl.load(X + xi, mask, 0)
    norm = tl.load(NORM + pixel, mask, 1).to(tl.float32)
    gamma = tl.load(GAMMA + c, mask, 1).to(tl.float32)
    value = (x.to(tl.float32) / norm) * SCALE * gamma
    if HAS_BIAS:
        bias = tl.load(BIAS + c, mask, 0).to(tl.float32)
    else:
        bias = SCALAR_BIAS
    value = value + bias
    if ACTIVATE:
        value = silu_fp32(value)
    tl.store(OUT + oi, value.to(x.dtype), mask)


def channel_norm_affine(x, gamma, bias=0.0, *, scale=1.0, activate=False):
    if x.ndim not in (4, 5) or not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("VAE fusion requires CUDA BF16 NCHW or NCTHW")
    if min(x.shape) < 1 or gamma.shape != (x.shape[1], *([1] * (x.ndim - 2))):
        raise ValueError("Channel affine shape mismatch")
    has_bias = isinstance(bias, torch.Tensor)
    for value in (gamma, bias) if has_bias else (gamma,):
        if (
            value.device != x.device
            or value.dtype != x.dtype
            or not value.is_contiguous()
        ):
            raise ValueError(
                "Channel affine parameters must be contiguous and match input"
            )
    if has_bias and bias.shape != gamma.shape:
        raise ValueError("Channel bias shape mismatch")
    norm = x.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12).contiguous()
    out = torch.empty_like(x)
    shape = (x.shape[0], x.shape[1], 1, *x.shape[2:]) if x.ndim == 4 else x.shape

    def strides(value):
        s = value.stride()
        return (s[0], s[1], 0, *s[2:]) if value.ndim == 4 else s

    channel_last = x.is_contiguous(
        memory_format=torch.channels_last if x.ndim == 4 else torch.channels_last_3d
    )
    with torch.cuda.device(x.device):
        _vae_norm_affine[(triton.cdiv(x.numel(), 256),)](
            x,
            norm,
            gamma,
            bias if has_bias else gamma,
            out,
            *shape[1:],
            *strides(x),
            *strides(out),
            x.numel(),
            channel_last,
            float(scale),
            has_bias,
            0.0 if has_bias else float(bias),
            activate,
            256,
        )
    return out


@triton.jit
def _vae_norm_affine_cl_2d(
    X,
    GAMMA,
    BIAS,
    OUT,
    N,
    C: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SCALAR_BIAS: tl.constexpr,
    ACTIVATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    col_offs = tl.arange(0, BLOCK_C)
    row_mask = row_offs < N
    col_mask = col_offs < C
    mask = row_mask[:, None] & col_mask[None, :]
    ptrs = row_offs[:, None] * C + col_offs[None, :]
    x = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)
    norm = tl.maximum(tl.sqrt(tl.sum(x * x, axis=1, keep_dims=True)), 1e-12)
    gamma = tl.load(GAMMA + col_offs, mask=col_mask, other=1.0).to(tl.float32)
    value = (x / norm) * SCALE * gamma[None, :]
    if HAS_BIAS:
        bias = tl.load(BIAS + col_offs, mask=col_mask, other=0.0).to(tl.float32)
        value = value + bias[None, :]
    else:
        value = value + SCALAR_BIAS
    if ACTIVATE:
        value = silu_fp32(value)
    tl.store(OUT + ptrs, value.to(tl.bfloat16), mask=mask)


def channel_norm_affine_channels_last(x, gamma, bias=0.0, *, scale=1.0, activate=False):
    """Single-pass 2D-tiled channel RMS norm + affine (+ optional SiLU) for NHWC/NDHWC."""
    if x.ndim not in (4, 5) or not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("VAE fusion requires CUDA BF16 NCHW or NCTHW")
    c = x.shape[1]
    fmt = torch.channels_last if x.ndim == 4 else torch.channels_last_3d
    if c > 512 or not x.is_contiguous(memory_format=fmt):
        return channel_norm_affine(x, gamma, bias, scale=scale, activate=activate)
    if min(x.shape) < 1 or gamma.shape != (c, *([1] * (x.ndim - 2))):
        raise ValueError("Channel affine shape mismatch")
    has_bias = isinstance(bias, torch.Tensor)
    for value in (gamma, bias) if has_bias else (gamma,):
        if (
            value.device != x.device
            or value.dtype != x.dtype
            or not value.is_contiguous()
        ):
            raise ValueError(
                "Channel affine parameters must be contiguous and match input"
            )
    if has_bias and bias.shape != gamma.shape:
        raise ValueError("Channel bias shape mismatch")
    n = x.numel() // c
    out = torch.empty_like(x)
    block_c = triton.next_power_of_2(c)
    block_n = 16 if block_c <= 128 else (8 if block_c <= 256 else 4)
    with torch.cuda.device(x.device):
        _vae_norm_affine_cl_2d[(triton.cdiv(n, block_n),)](
            x,
            gamma,
            bias if has_bias else gamma,
            out,
            n,
            C=c,
            SCALE=float(scale),
            HAS_BIAS=has_bias,
            SCALAR_BIAS=0.0 if has_bias else float(bias),
            ACTIVATE=activate,
            BLOCK_N=block_n,
            BLOCK_C=block_c,
            num_warps=4,
        )
    return out
