"""Portable single-pass Triton BF16 lossless kernels for piR2 (GR00T-N1.7-LIBERO).

Runs natively on Ampere, Ada, and Blackwell / Jetson AGX Thor without C++
compilation. Preserves standard BF16/FP32 semantics with zero quantization.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pir2_rmsnorm_kernel(
    X, W, Y, SX, SY, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < D
    x = tl.load(X + row * SX + col, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    rstd = libdevice.rsqrt(var + EPS)
    w = tl.load(W + col, mask=mask, other=0.0).to(tl.float32)
    y = (x * rstd).to(tl.bfloat16).to(tl.float32) * w
    tl.store(Y + row * SY + col, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _pir2_residual_rmsnorm_kernel(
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
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < D
    x = tl.load(X + row * SX + col, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(RES + row * SR + col, mask=mask, other=0.0).to(tl.float32)
    summed = (x + r).to(tl.bfloat16)
    tl.store(NEW_RES + row * D + col, summed, mask=mask)
    s_f32 = summed.to(tl.float32)
    var = tl.sum(s_f32 * s_f32, axis=0) / D
    rstd = libdevice.rsqrt(var + EPS)
    w = tl.load(W + col, mask=mask, other=0.0).to(tl.float32)
    y = (s_f32 * rstd).to(tl.bfloat16).to(tl.float32) * w
    tl.store(Y + row * D + col, y.to(tl.bfloat16), mask=mask)


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    d = x.shape[-1]
    rows = x.numel() // d
    x2 = x.view(rows, d) if x.stride(-1) == 1 else x.contiguous().view(rows, d)
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    y2 = y.view(rows, d)
    block = triton.next_power_of_2(d)
    _pir2_rmsnorm_kernel[(rows,)](
        x2,
        weight,
        y2,
        x2.stride(0),
        y2.stride(0),
        d,
        eps,
        block,
        num_warps=4 if block <= 2048 else 8,
    )
    return y


def fused_residual_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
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
    _pir2_residual_rmsnorm_kernel[(rows,)](
        x2,
        r2,
        weight,
        new_res.view(rows, d),
        y.view(rows, d),
        x2.stride(0),
        r2.stride(0),
        d,
        eps,
        block,
        num_warps=4 if block <= 2048 else 8,
    )
    return new_res, y


@triton.jit
def _qkv_qknorm_rope_bhsd_kernel(
    QKV,
    QW,
    KW,
    COS,
    SIN,
    Q_OUT,
    K_OUT,
    V_OUT,
    S_TOTAL: tl.constexpr,
    SEQ: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    HD: tl.constexpr,
    EPS: tl.constexpr,
    HALF: tl.constexpr,
):
    token = tl.program_id(0)
    h = tl.program_id(1)
    b = token // SEQ
    s = token % SEQ
    col = tl.arange(0, HD)
    partner = tl.where(col < HALF, col + HALF, col - HALF)
    sign = tl.where(col < HALF, -1.0, 1.0)
    q_width = HQ * HD
    k_width = HKV * HD
    row_base = token * S_TOTAL

    cos = tl.load(COS + (b * SEQ + s) * HD + col).to(tl.float32)
    sin = tl.load(SIN + (b * SEQ + s) * HD + col).to(tl.float32)

    src_q = QKV + row_base + h * HD
    x = tl.load(src_q + col).to(tl.float32)
    rstd = libdevice.rsqrt(tl.sum(x * x, axis=0) / HD + EPS)
    w = tl.load(QW + col).to(tl.float32)
    xn = ((x * rstd).to(tl.bfloat16).to(tl.float32) * w).to(tl.bfloat16)
    xp_raw = tl.load(src_q + partner).to(tl.float32)
    wp = tl.load(QW + partner).to(tl.float32)
    xp = ((xp_raw * rstd).to(tl.bfloat16).to(tl.float32) * wp).to(tl.bfloat16)
    a = (xn.to(tl.float32) * cos).to(tl.bfloat16).to(tl.float32)
    b_rot = (sign * xp.to(tl.float32) * sin).to(tl.bfloat16).to(tl.float32)
    tl.store(Q_OUT + ((b * HQ + h) * SEQ + s) * HD + col, (a + b_rot).to(tl.bfloat16))

    if h < HKV:
        src_k = QKV + row_base + q_width + h * HD
        kx = tl.load(src_k + col).to(tl.float32)
        krstd = libdevice.rsqrt(tl.sum(kx * kx, axis=0) / HD + EPS)
        kw = tl.load(KW + col).to(tl.float32)
        kxn = ((kx * krstd).to(tl.bfloat16).to(tl.float32) * kw).to(tl.bfloat16)
        kxp_raw = tl.load(src_k + partner).to(tl.float32)
        kwp = tl.load(KW + partner).to(tl.float32)
        kxp = ((kxp_raw * krstd).to(tl.bfloat16).to(tl.float32) * kwp).to(tl.bfloat16)
        ka = (kxn.to(tl.float32) * cos).to(tl.bfloat16).to(tl.float32)
        kb = (sign * kxp.to(tl.float32) * sin).to(tl.bfloat16).to(tl.float32)
        kv_off = ((b * HKV + h) * SEQ + s) * HD + col
        tl.store(K_OUT + kv_off, (ka + kb).to(tl.bfloat16))
        src_v = QKV + row_base + q_width + k_width + h * HD
        tl.store(V_OUT + kv_off, tl.load(src_v + col))


def fused_qkv_qknorm_rope_bhsd(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, total_w = qkv.shape
    q_out = torch.empty(
        (bsz, num_q_heads, seq_len, head_dim), dtype=qkv.dtype, device=qkv.device
    )
    k_out = torch.empty(
        (bsz, num_kv_heads, seq_len, head_dim), dtype=qkv.dtype, device=qkv.device
    )
    v_out = torch.empty(
        (bsz, num_kv_heads, seq_len, head_dim), dtype=qkv.dtype, device=qkv.device
    )
    _qkv_qknorm_rope_bhsd_kernel[(bsz * seq_len, num_q_heads)](
        qkv.contiguous(),
        q_weight,
        k_weight,
        cos.contiguous(),
        sin.contiguous(),
        q_out,
        k_out,
        v_out,
        total_w,
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
        head_dim // 2,
        num_warps=1,
    )
    return q_out, k_out, v_out


@triton.jit
def _vision_qkv_rope_bhsd_kernel(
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


def fused_vision_qkv_rope_bhsd(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
    num_images: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    total_tokens = qkv.shape[0]
    img_seq = total_tokens // num_images
    q_out = torch.empty(
        (num_images, num_heads, img_seq, head_dim), dtype=qkv.dtype, device=qkv.device
    )
    k_out = torch.empty_like(q_out)
    v_out = torch.empty_like(q_out)
    half = head_dim // 2
    h_pad = triton.next_power_of_2(num_heads)
    half_pad = triton.next_power_of_2(half)
    _vision_qkv_rope_bhsd_kernel[(total_tokens,)](
        qkv.contiguous(),
        cos.contiguous(),
        sin.contiguous(),
        q_out,
        k_out,
        v_out,
        img_seq,
        num_heads,
        head_dim,
        half,
        h_pad,
        half_pad,
        num_warps=4,
    )
    return q_out, k_out, v_out


@triton.jit
def _swiglu_merged_kernel(GU, Y, N: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    row = idx // H
    col = idx % H
    base = row * (2 * H) + col
    g = tl.load(GU + base, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU + base + H, mask=mask, other=0.0).to(tl.float32)
    silu = (g * tl.sigmoid(g)).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + idx, (silu * u).to(tl.bfloat16), mask=mask)


def fused_swiglu_merged(gate_up: torch.Tensor) -> torch.Tensor:
    h = gate_up.shape[-1] // 2
    out = torch.empty(
        (*gate_up.shape[:-1], h), dtype=gate_up.dtype, device=gate_up.device
    )
    n = out.numel()
    _swiglu_merged_kernel[(triton.cdiv(n, 256),)](
        gate_up.contiguous(), out, n, h, 256, num_warps=4
    )
    return out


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
    eps: float,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    d = x.shape[-1]
    rows = x.numel() // d
    new_res = torch.empty_like(x)
    y = torch.empty_like(x)
    has_affine = weight is not None and bias is not None
    block = triton.next_power_of_2(d)
    _residual_layernorm_kernel[(rows,)](
        x.contiguous(),
        residual.contiguous(),
        weight if has_affine else x,
        bias if has_affine else x,
        new_res,
        y,
        d,
        eps,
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
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float
) -> torch.Tensor:
    bsz, t_len, d = x.shape
    rows = bsz * t_len
    per_token = scale.ndim == 3 and scale.shape[1] == t_len
    s2 = scale.reshape(-1, d)
    sh2 = shift.reshape(-1, d)
    y = torch.empty_like(x)
    block = triton.next_power_of_2(d)
    _layernorm_modulation_kernel[(rows,)](
        x.contiguous(),
        s2,
        sh2,
        y,
        t_len,
        d,
        s2.stride(0),
        per_token,
        eps,
        block,
        num_warps=4 if block <= 2048 else 8,
    )
    return y


@triton.jit
def _gelu_tanh_kernel(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    y = 0.5 * x * (1.0 + libdevice.tanh(inner))
    tl.store(Y + idx, y.to(tl.bfloat16), mask=mask)


def fused_gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    n = x.numel()
    _gelu_tanh_kernel[(triton.cdiv(n, 256),)](x.contiguous(), y, n, 256, num_warps=4)
    return y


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


def fused_qkv_split_bhsd_any(
    qkv: torch.Tensor, num_heads: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, _ = qkv.shape
    q = torch.empty(
        (bsz, num_heads, seq_len, head_dim), dtype=qkv.dtype, device=qkv.device
    )
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    block_hd = triton.next_power_of_2(head_dim)
    _qkv_bhsd_masked_kernel[(bsz * seq_len, 3 * num_heads)](
        qkv.contiguous(), q, k, v, seq_len, num_heads, head_dim, block_hd, num_warps=2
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


def fused_kv_split_bhsd_any(
    kv: torch.Tensor, num_heads: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len, _ = kv.shape
    k = torch.empty(
        (bsz, num_heads, seq_len, head_dim), dtype=kv.dtype, device=kv.device
    )
    v = torch.empty_like(k)
    block_hd = triton.next_power_of_2(head_dim)
    _kv_bhsd_masked_kernel[(bsz * seq_len, 2 * num_heads)](
        kv.contiguous(), k, v, seq_len, num_heads, head_dim, block_hd, num_warps=2
    )
    return k, v
