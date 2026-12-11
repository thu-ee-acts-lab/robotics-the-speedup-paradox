"""Generic attention QKV/KV layout, QK-Norm, and RoPE Triton kernels (BHSD).

Model-agnostic kernels shared across Transformer, ViT, VLM, and DiT architectures:
- `fused_qkv_rope_bhsd`: packed QKV split + half-split 2D RoPE -> contiguous BHSD.
- `fused_qkv_rmsnorm_rope_gqa_bhsd`: packed GQA QKV split + Q/K RMSNorm + RoPE -> BHSD.
- `fused_qkv_split_bhsd` / `fused_kv_split_bhsd`: arbitrary head-dim QKV/KV -> BHSD.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _qkv_rope_bhsd_kernel(
    QKV,
    COS,
    SIN,
    Q_OUT,
    K_OUT,
    V_OUT,
    SEQ,
    H: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    offs = tl.arange(0, HALF)
    dim = H * D
    base = t * (3 * dim) + h * D
    c0 = tl.load(COS + t * D + offs).to(tl.float32)
    c1 = tl.load(COS + t * D + HALF + offs).to(tl.float32)
    s0 = tl.load(SIN + t * D + offs).to(tl.float32)
    s1 = tl.load(SIN + t * D + HALF + offs).to(tl.float32)

    q0 = tl.load(QKV + base + offs).to(tl.float32)
    q1 = tl.load(QKV + base + HALF + offs).to(tl.float32)
    out_off = (h * SEQ + t) * D
    tl.store(Q_OUT + out_off + offs, (q0 * c0 - q1 * s0).to(tl.bfloat16))
    tl.store(Q_OUT + out_off + HALF + offs, (q1 * c1 + q0 * s1).to(tl.bfloat16))

    k0 = tl.load(QKV + base + dim + offs).to(tl.float32)
    k1 = tl.load(QKV + base + dim + HALF + offs).to(tl.float32)
    tl.store(K_OUT + out_off + offs, (k0 * c0 - k1 * s0).to(tl.bfloat16))
    tl.store(K_OUT + out_off + HALF + offs, (k1 * c1 + k0 * s1).to(tl.bfloat16))

    v0 = tl.load(QKV + base + 2 * dim + offs)
    v1 = tl.load(QKV + base + 2 * dim + HALF + offs)
    tl.store(V_OUT + out_off + offs, v0)
    tl.store(V_OUT + out_off + HALF + offs, v1)


@triton.jit
def _qkv_rope_bhsd_masked_kernel(
    QKV,
    COS,
    SIN,
    Q_OUT,
    K_OUT,
    V_OUT,
    IMG_SEQ: tl.constexpr,
    H: tl.constexpr,
    HD: tl.constexpr,
    HALF: tl.constexpr,
    H_PAD: tl.constexpr,
    HALF_PAD: tl.constexpr,
):
    token = tl.program_id(0)
    img = token // IMG_SEQ
    pos = token % IMG_SEQ
    h = tl.arange(0, H_PAD)[:, None]
    col = tl.arange(0, HALF_PAD)[None, :]
    h_mask = h < H
    c_mask = col < HALF
    mask = h_mask & c_mask
    dim_all = H * HD

    c0 = tl.load(COS + token * HD + col, mask=c_mask, other=0.0).to(tl.float32)
    c1 = tl.load(COS + token * HD + HALF + col, mask=c_mask, other=0.0).to(tl.float32)
    s0 = tl.load(SIN + token * HD + col, mask=c_mask, other=0.0).to(tl.float32)
    s1 = tl.load(SIN + token * HD + HALF + col, mask=c_mask, other=0.0).to(tl.float32)

    q_base = QKV + token * (3 * dim_all) + h * HD
    out_base = ((img * H + h) * IMG_SEQ + pos) * HD

    q0 = tl.load(q_base + col, mask=mask, other=0.0).to(tl.float32)
    q1 = tl.load(q_base + HALF + col, mask=mask, other=0.0).to(tl.float32)
    tl.store(Q_OUT + out_base + col, (q0 * c0 - q1 * s0).to(tl.bfloat16), mask=mask)
    tl.store(
        Q_OUT + out_base + HALF + col, (q1 * c1 + q0 * s1).to(tl.bfloat16), mask=mask
    )

    k_base = q_base + dim_all
    k0 = tl.load(k_base + col, mask=mask, other=0.0).to(tl.float32)
    k1 = tl.load(k_base + HALF + col, mask=mask, other=0.0).to(tl.float32)
    tl.store(K_OUT + out_base + col, (k0 * c0 - k1 * s0).to(tl.bfloat16), mask=mask)
    tl.store(
        K_OUT + out_base + HALF + col, (k1 * c1 + k0 * s1).to(tl.bfloat16), mask=mask
    )

    v_base = q_base + 2 * dim_all
    v0 = tl.load(v_base + col, mask=mask, other=0.0)
    v1 = tl.load(v_base + HALF + col, mask=mask, other=0.0)
    tl.store(V_OUT + out_base + col, v0, mask=mask)
    tl.store(V_OUT + out_base + HALF + col, v1, mask=mask)


def fused_qkv_rope_bhsd(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    *,
    num_images: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split `(N*seq, 3*H*D)` QKV, apply 2D RoPE to Q/K, and output `(N, H, seq, D)`."""
    qkv_c = qkv.contiguous()
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    total_tokens = qkv_c.shape[0]
    dim = qkv_c.shape[1] // 3
    head_dim = dim // num_heads
    half = head_dim // 2
    img_seq = total_tokens // num_images
    q = torch.empty(
        (num_images, num_heads, img_seq, head_dim), device=qkv.device, dtype=qkv.dtype
    )
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    with torch.cuda.device(qkv.device):
        if num_images == 1 and (half & (half - 1)) == 0:
            _qkv_rope_bhsd_kernel[(total_tokens, num_heads)](
                qkv_c,
                cos_c,
                sin_c,
                q,
                k,
                v,
                total_tokens,
                H=num_heads,
                D=head_dim,
                HALF=half,
            )
        else:
            _qkv_rope_bhsd_masked_kernel[(total_tokens,)](
                qkv_c,
                cos_c,
                sin_c,
                q,
                k,
                v,
                img_seq,
                num_heads,
                head_dim,
                half,
                triton.next_power_of_2(num_heads),
                triton.next_power_of_2(half),
                num_warps=4,
            )
    return q, k, v


@triton.jit
def _qkv_rmsnorm_rope_gqa_bhsd_kernel(
    QKV,
    QW,
    KW,
    COS,
    SIN,
    Q_OUT,
    K_OUT,
    V_OUT,
    SEQ,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    EPS: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    bt = tl.program_id(0)
    b = bt // SEQ
    t = bt % SEQ
    h = tl.program_id(1)
    offs = tl.arange(0, HALF)
    q_dim = HQ * D
    kv_dim = HKV * D
    row_stride = q_dim + 2 * kv_dim
    row_base = bt * row_stride

    c0 = tl.load(COS + (b * SEQ + t) * D + offs).to(tl.float32)
    c1 = tl.load(COS + (b * SEQ + t) * D + HALF + offs).to(tl.float32)
    s0 = tl.load(SIN + (b * SEQ + t) * D + offs).to(tl.float32)
    s1 = tl.load(SIN + (b * SEQ + t) * D + HALF + offs).to(tl.float32)

    qb = row_base + h * D
    q0 = tl.load(QKV + qb + offs).to(tl.float32)
    q1 = tl.load(QKV + qb + HALF + offs).to(tl.float32)
    q_ms = (tl.sum(q0 * q0, axis=0) + tl.sum(q1 * q1, axis=0)) / D
    q_inv = libdevice.rsqrt(q_ms + EPS) if ROUND_BF16 else tl.rsqrt(q_ms + EPS)
    qw0 = tl.load(QW + offs).to(tl.float32)
    qw1 = tl.load(QW + HALF + offs).to(tl.float32)
    q_out_off = ((b * HQ + h) * SEQ + t) * D
    if ROUND_BF16:
        q0 = (
            ((q0 * q_inv).to(tl.bfloat16).to(tl.float32) * qw0)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        q1 = (
            ((q1 * q_inv).to(tl.bfloat16).to(tl.float32) * qw1)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        qa0 = (q0 * c0).to(tl.bfloat16).to(tl.float32)
        qb0 = (-q1 * s0).to(tl.bfloat16).to(tl.float32)
        qa1 = (q1 * c1).to(tl.bfloat16).to(tl.float32)
        qb1 = (q0 * s1).to(tl.bfloat16).to(tl.float32)
        tl.store(Q_OUT + q_out_off + offs, (qa0 + qb0).to(tl.bfloat16))
        tl.store(Q_OUT + q_out_off + HALF + offs, (qa1 + qb1).to(tl.bfloat16))
    else:
        q0 = q0 * q_inv * qw0
        q1 = q1 * q_inv * qw1
        tl.store(Q_OUT + q_out_off + offs, (q0 * c0 - q1 * s0).to(tl.bfloat16))
        tl.store(Q_OUT + q_out_off + HALF + offs, (q1 * c1 + q0 * s1).to(tl.bfloat16))

    if h < HKV:
        kb = row_base + q_dim + h * D
        k0 = tl.load(QKV + kb + offs).to(tl.float32)
        k1 = tl.load(QKV + kb + HALF + offs).to(tl.float32)
        k_ms = (tl.sum(k0 * k0, axis=0) + tl.sum(k1 * k1, axis=0)) / D
        k_inv = libdevice.rsqrt(k_ms + EPS) if ROUND_BF16 else tl.rsqrt(k_ms + EPS)
        kw0 = tl.load(KW + offs).to(tl.float32)
        kw1 = tl.load(KW + HALF + offs).to(tl.float32)
        kv_out_off = ((b * HKV + h) * SEQ + t) * D
        if ROUND_BF16:
            k0 = (
                ((k0 * k_inv).to(tl.bfloat16).to(tl.float32) * kw0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            k1 = (
                ((k1 * k_inv).to(tl.bfloat16).to(tl.float32) * kw1)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            ka0 = (k0 * c0).to(tl.bfloat16).to(tl.float32)
            kb0 = (-k1 * s0).to(tl.bfloat16).to(tl.float32)
            ka1 = (k1 * c1).to(tl.bfloat16).to(tl.float32)
            kb1 = (k0 * s1).to(tl.bfloat16).to(tl.float32)
            tl.store(K_OUT + kv_out_off + offs, (ka0 + kb0).to(tl.bfloat16))
            tl.store(K_OUT + kv_out_off + HALF + offs, (ka1 + kb1).to(tl.bfloat16))
        else:
            k0 = k0 * k_inv * kw0
            k1 = k1 * k_inv * kw1
            tl.store(K_OUT + kv_out_off + offs, (k0 * c0 - k1 * s0).to(tl.bfloat16))
            tl.store(
                K_OUT + kv_out_off + HALF + offs, (k1 * c1 + k0 * s1).to(tl.bfloat16)
            )

        vb = row_base + q_dim + kv_dim + h * D
        tl.store(V_OUT + kv_out_off + offs, tl.load(QKV + vb + offs))
        tl.store(V_OUT + kv_out_off + HALF + offs, tl.load(QKV + vb + HALF + offs))


def fused_qkv_rmsnorm_rope_gqa_bhsd(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    *,
    eps: float = 1e-6,
    round_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-kernel QKV split + Q/K RMSNorm + RoPE -> contiguous GQA (B, H, S, D)."""
    qkv_c = qkv.contiguous()
    bsz, seq, _ = qkv_c.shape
    head_dim = q_weight.shape[0]
    q = torch.empty((bsz, num_heads, seq, head_dim), device=qkv.device, dtype=qkv.dtype)
    k = torch.empty(
        (bsz, num_kv_heads, seq, head_dim), device=qkv.device, dtype=qkv.dtype
    )
    v = torch.empty_like(k)
    with torch.cuda.device(qkv.device):
        _qkv_rmsnorm_rope_gqa_bhsd_kernel[(bsz * seq, num_heads)](
            qkv_c,
            q_weight.contiguous(),
            k_weight.contiguous(),
            cos.contiguous(),
            sin.contiguous(),
            q,
            k,
            v,
            seq,
            HQ=num_heads,
            HKV=num_kv_heads,
            D=head_dim,
            HALF=head_dim // 2,
            EPS=float(eps),
            ROUND_BF16=round_bf16,
        )
    return q, k, v


@triton.jit
def _qkv_bhsd_masked_kernel(
    QKV,
    Q_OUT,
    K_OUT,
    V_OUT,
    SEQ: tl.constexpr,
    H: tl.constexpr,
    HD: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    token = tl.program_id(0)
    head_part = tl.program_id(1)
    b = token // SEQ
    s = token % SEQ
    part = head_part // H
    h = head_part % H
    col = tl.arange(0, BLOCK_HD)
    mask = col < HD
    dim = H * HD
    v = tl.load(QKV + token * (3 * dim) + part * dim + h * HD + col, mask=mask)
    out_off = ((b * H + h) * SEQ + s) * HD + col
    if part == 0:
        tl.store(Q_OUT + out_off, v, mask=mask)
    elif part == 1:
        tl.store(K_OUT + out_off, v, mask=mask)
    else:
        tl.store(V_OUT + out_off, v, mask=mask)


def fused_qkv_split_bhsd(
    qkv: torch.Tensor, num_heads: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split packed `(B, S, 3*H*D)` QKV -> contiguous `(B, H, S, D)` for any head_dim."""
    bsz, seq_len, _ = qkv.shape
    q = torch.empty(
        (bsz, num_heads, seq_len, head_dim), dtype=qkv.dtype, device=qkv.device
    )
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    block_hd = triton.next_power_of_2(head_dim)
    with torch.cuda.device(qkv.device):
        _qkv_bhsd_masked_kernel[(bsz * seq_len, 3 * num_heads)](
            qkv.contiguous(),
            q,
            k,
            v,
            seq_len,
            num_heads,
            head_dim,
            block_hd,
            num_warps=2,
        )
    return q, k, v


@triton.jit
def _kv_bhsd_masked_kernel(
    KV,
    K_OUT,
    V_OUT,
    SEQ: tl.constexpr,
    H: tl.constexpr,
    HD: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    token = tl.program_id(0)
    head_part = tl.program_id(1)
    b = token // SEQ
    s = token % SEQ
    part = head_part // H
    h = head_part % H
    col = tl.arange(0, BLOCK_HD)
    mask = col < HD
    dim = H * HD
    v = tl.load(KV + token * (2 * dim) + part * dim + h * HD + col, mask=mask)
    out_off = ((b * H + h) * SEQ + s) * HD + col
    if part == 0:
        tl.store(K_OUT + out_off, v, mask=mask)
    else:
        tl.store(V_OUT + out_off, v, mask=mask)


def fused_kv_split_bhsd(
    kv: torch.Tensor, num_heads: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split packed `(B, S, 2*H*D)` KV -> contiguous `(B, H, S, D)` for any head_dim."""
    bsz, seq_len, _ = kv.shape
    k = torch.empty(
        (bsz, num_heads, seq_len, head_dim), dtype=kv.dtype, device=kv.device
    )
    v = torch.empty_like(k)
    block_hd = triton.next_power_of_2(head_dim)
    with torch.cuda.device(kv.device):
        _kv_bhsd_masked_kernel[(bsz * seq_len, 2 * num_heads)](
            kv.contiguous(), k, v, seq_len, num_heads, head_dim, block_hd, num_warps=2
        )
    return k, v
