"""Reusable Triton fused kernels eliminating layout copies, GQA repeats, and unfused norms.

Designed for Vision-Language-Action architectures (Qwen3-VL + dual-stream MMDiT /
SD3-style Action Transformer) and reusable across any Transformer / VLA model:
1. `fused_qkv_rope_bhsd`: flat `(seq, 3*H*D)` -> contiguous `(1, H, seq, D)` Q, K, V
   with in-register half-split 2D RoPE on Q & K.
2. `fused_qkv_rmsnorm_rope_gqa_bhsd`: packed `(B, seq, (Hq+2*Hkv)*D)` -> contiguous
   `(B, Hq, seq, D)` Q and `(B, Hkv, seq, D)` K, V with in-register per-head Q/K RMSNorm
   + half-split RoPE (ready for native `enable_gqa=True` SDPA, zero `repeat_interleave`).
3. `fused_swiglu`: packed `(..., 2*I)` -> `(..., I)` `SiLU(gate) * up` in one pass.
4. `fused_residual_rmsnorm`: `(x, delta)` -> `(x + delta, RMSNorm(x + delta))` in one pass.
5. `fused_joint_qkv_bhsd`: dual-stream packed Action QKV + Obs QKV/KV -> contiguous
   joint `(B, H, T_act + T_obs, D)` Q, K, V in one pass (zero `torch.cat` / transpose copies).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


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


def fused_qkv_rope_bhsd(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split `(seq, 3*H*D)` QKV, apply 2D RoPE to Q/K, and output `(1, H, seq, D)`."""
    qkv_c = qkv.contiguous()
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    seq = qkv_c.shape[0]
    dim = qkv_c.shape[1] // 3
    head_dim = dim // num_heads
    q = torch.empty((1, num_heads, seq, head_dim), device=qkv.device, dtype=qkv.dtype)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    with torch.cuda.device(qkv.device):
        _qkv_rope_bhsd_kernel[(seq, num_heads)](
            qkv_c,
            cos_c,
            sin_c,
            q,
            k,
            v,
            seq,
            H=num_heads,
            D=head_dim,
            HALF=head_dim // 2,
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

    # Q head (always 0..HQ-1)
    qb = row_base + h * D
    q0 = tl.load(QKV + qb + offs).to(tl.float32)
    q1 = tl.load(QKV + qb + HALF + offs).to(tl.float32)
    q_inv = tl.rsqrt((tl.sum(q0 * q0, axis=0) + tl.sum(q1 * q1, axis=0)) / D + EPS)
    qw0 = tl.load(QW + offs).to(tl.float32)
    qw1 = tl.load(QW + HALF + offs).to(tl.float32)
    q0 = (q0 * q_inv).to(tl.bfloat16).to(tl.float32) * qw0
    q1 = (q1 * q_inv).to(tl.bfloat16).to(tl.float32) * qw1
    q0 = q0.to(tl.bfloat16).to(tl.float32)
    q1 = q1.to(tl.bfloat16).to(tl.float32)
    q_out_off = ((b * HQ + h) * SEQ + t) * D
    tl.store(Q_OUT + q_out_off + offs, (q0 * c0 - q1 * s0).to(tl.bfloat16))
    tl.store(Q_OUT + q_out_off + HALF + offs, (q1 * c1 + q0 * s1).to(tl.bfloat16))

    # K and V heads (only 0..HKV-1)
    if h < HKV:
        kb = row_base + q_dim + h * D
        k0 = tl.load(QKV + kb + offs).to(tl.float32)
        k1 = tl.load(QKV + kb + HALF + offs).to(tl.float32)
        k_inv = tl.rsqrt((tl.sum(k0 * k0, axis=0) + tl.sum(k1 * k1, axis=0)) / D + EPS)
        kw0 = tl.load(KW + offs).to(tl.float32)
        kw1 = tl.load(KW + HALF + offs).to(tl.float32)
        k0 = (k0 * k_inv).to(tl.bfloat16).to(tl.float32) * kw0
        k1 = (k1 * k_inv).to(tl.bfloat16).to(tl.float32) * kw1
        k0 = k0.to(tl.bfloat16).to(tl.float32)
        k1 = k1.to(tl.bfloat16).to(tl.float32)
        kv_out_off = ((b * HKV + h) * SEQ + t) * D
        tl.store(K_OUT + kv_out_off + offs, (k0 * c0 - k1 * s0).to(tl.bfloat16))
        tl.store(K_OUT + kv_out_off + HALF + offs, (k1 * c1 + k0 * s1).to(tl.bfloat16))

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
        )
    return q, k, v


@triton.jit
def _swiglu_packed_kernel(
    GU,
    OUT,
    INTER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < INTER
    base = row * (2 * INTER)
    g = tl.load(GU + base + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU + base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)).to(tl.bfloat16).to(tl.float32) * u
    tl.store(OUT + row * INTER + offs, y.to(tl.bfloat16), mask=mask)


def fused_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Single-pass SwiGLU directly from packed `(..., 2*I)` gate+up projection."""
    gu = gate_up.contiguous()
    inter = gu.shape[-1] // 2
    rows = gu.numel() // (2 * inter)
    out = torch.empty((*gu.shape[:-1], inter), device=gu.device, dtype=gu.dtype)
    block = 512
    with torch.cuda.device(gu.device):
        _swiglu_packed_kernel[(rows, triton.cdiv(inter, block))](
            gu, out, INTER=inter, BLOCK=block
        )
    return out


@triton.jit
def _residual_rmsnorm_kernel(
    X,
    D,
    W,
    RES_OUT,
    NORM_OUT,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < K
    x = tl.load(X + row * K + cols, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(D + row * K + cols, mask=mask, other=0.0).to(tl.float32)
    res_bf16 = (x + d).to(tl.bfloat16)
    tl.store(RES_OUT + row * K + cols, res_bf16, mask=mask)
    rf = res_bf16.to(tl.float32)
    inv = tl.rsqrt(tl.sum(rf * rf, axis=0) / K + EPS)
    w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
    y = ((rf * inv).to(tl.bfloat16).to(tl.float32) * w).to(tl.bfloat16)
    tl.store(NORM_OUT + row * K + cols, y, mask=mask)


def fused_residual_rmsnorm(
    x: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass `(x + delta, RMSNorm(x + delta))` for BF16 Transformer layers."""
    x_c = x.contiguous()
    d_c = delta.contiguous()
    k = x_c.shape[-1]
    rows = x_c.numel() // k
    block = triton.next_power_of_2(k)
    res_out = torch.empty_like(x_c)
    norm_out = torch.empty_like(x_c)
    with torch.cuda.device(x_c.device):
        _residual_rmsnorm_kernel[(rows,)](
            x_c,
            d_c,
            weight.contiguous(),
            res_out,
            norm_out,
            K=k,
            BLOCK=block,
            EPS=float(eps),
            num_warps=4 if block <= 2048 else 8,
        )
    return res_out, norm_out


@triton.jit
def _joint_qkv_bhsd_kernel(
    AQ,
    OQ,
    Q_OUT,
    K_OUT,
    V_OUT,
    T_ACT,
    T_OBS,
    H: tl.constexpr,
    D: tl.constexpr,
    TRIM_OBS_Q: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    offs = tl.arange(0, D)
    dim = H * D
    t_total = T_ACT + T_OBS
    kv_off = (h * t_total + t) * D
    if t < T_ACT:
        base = t * (3 * dim) + h * D
        q_len = T_ACT if TRIM_OBS_Q else t_total
        q_off = (h * q_len + t) * D
        tl.store(Q_OUT + q_off + offs, tl.load(AQ + base + offs))
        tl.store(K_OUT + kv_off + offs, tl.load(AQ + base + dim + offs))
        tl.store(V_OUT + kv_off + offs, tl.load(AQ + base + 2 * dim + offs))
    else:
        to = t - T_ACT
        if TRIM_OBS_Q:
            base = to * (2 * dim) + h * D
            tl.store(K_OUT + kv_off + offs, tl.load(OQ + base + offs))
            tl.store(V_OUT + kv_off + offs, tl.load(OQ + base + dim + offs))
        else:
            base = to * (3 * dim) + h * D
            q_off = (h * t_total + t) * D
            tl.store(Q_OUT + q_off + offs, tl.load(OQ + base + offs))
            tl.store(K_OUT + kv_off + offs, tl.load(OQ + base + dim + offs))
            tl.store(V_OUT + kv_off + offs, tl.load(OQ + base + 2 * dim + offs))


def fused_joint_qkv_bhsd(
    aq: torch.Tensor,
    oq: torch.Tensor,
    num_heads: int,
    *,
    trim_obs_q: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack dual-stream Action QKV + Obs QKV/KV directly into `(1, H, T, D)` for SDPA."""
    aq_c = aq.contiguous()
    oq_c = oq.contiguous()
    bsz, t_act, _ = aq_c.shape
    if bsz != 1:
        raise ValueError("fused_joint_qkv_bhsd currently supports batch_size=1")
    t_obs = oq_c.shape[1]
    dim = aq_c.shape[2] // 3
    head_dim = dim // num_heads
    t_total = t_act + t_obs
    q_len = t_act if trim_obs_q else t_total
    q = torch.empty((1, num_heads, q_len, head_dim), device=aq.device, dtype=aq.dtype)
    k = torch.empty((1, num_heads, t_total, head_dim), device=aq.device, dtype=aq.dtype)
    v = torch.empty_like(k)
    with torch.cuda.device(aq.device):
        _joint_qkv_bhsd_kernel[(t_total, num_heads)](
            aq_c,
            oq_c,
            q,
            k,
            v,
            t_act,
            t_obs,
            H=num_heads,
            D=head_dim,
            TRIM_OBS_Q=trim_obs_q,
        )
    return q, k, v
