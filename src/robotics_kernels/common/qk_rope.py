"""Fused lossless Q/K RMSNorm + half-split 3D RoPE kernel for BSHD attention.

Each program owns one (batch, token) slice across all H heads (2D block [H, D/2]),
so cos/sin(freqs) and RMSNorm weights are loaded and computed ONCE per token
and shared across all H heads for both Q and K.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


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

    # Load RoPE angles ONCE per token and share cos/sin across all H heads (Q & K).
    f_base = s * D
    f_lo = tl.load(FREQS + f_base + d).to(tl.float32)
    f_hi = tl.load(FREQS + f_base + HALF + d).to(tl.float32)
    cos_lo = tl.cos(f_lo)
    sin_lo = tl.sin(f_lo)
    cos_hi = tl.cos(f_hi)
    sin_hi = tl.sin(f_hi)

    row_off = tok * H * D + h * D

    # --- Q: RMSNorm -> BF16 boundary -> half-split RoPE ---
    q_lo = tl.load(Q + row_off + d).to(tl.float32)
    q_hi = tl.load(Q + row_off + HALF + d).to(tl.float32)
    qw_lo = tl.load(QW + d).to(tl.float32)
    qw_hi = tl.load(QW + HALF + d).to(tl.float32)
    q_ms = (tl.sum(q_lo * q_lo, axis=1) + tl.sum(q_hi * q_hi, axis=1)) / D
    q_inv = tl.rsqrt(q_ms + EPS)[:, None]
    qn_lo = (q_lo * q_inv * qw_lo).to(tl.bfloat16).to(tl.float32)
    qn_hi = (q_hi * q_inv * qw_hi).to(tl.bfloat16).to(tl.float32)
    tl.store(Q_OUT + row_off + d, (qn_lo * cos_lo - qn_hi * sin_lo).to(tl.bfloat16))
    tl.store(
        Q_OUT + row_off + HALF + d, (qn_hi * cos_hi + qn_lo * sin_hi).to(tl.bfloat16)
    )

    # --- K: RMSNorm -> BF16 boundary -> half-split RoPE ---
    k_lo = tl.load(K + row_off + d).to(tl.float32)
    k_hi = tl.load(K + row_off + HALF + d).to(tl.float32)
    kw_lo = tl.load(KW + d).to(tl.float32)
    kw_hi = tl.load(KW + HALF + d).to(tl.float32)
    k_ms = (tl.sum(k_lo * k_lo, axis=1) + tl.sum(k_hi * k_hi, axis=1)) / D
    k_inv = tl.rsqrt(k_ms + EPS)[:, None]
    kn_lo = (k_lo * k_inv * kw_lo).to(tl.bfloat16).to(tl.float32)
    kn_hi = (k_hi * k_inv * kw_hi).to(tl.bfloat16).to(tl.float32)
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
            enable_fp_fusion=False,
        )
    return q_out, k_out
