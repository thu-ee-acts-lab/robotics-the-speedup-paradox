"""Unified Triton Rule-1 Pre-Quant kernels for Blackwell FP8 (E4M3 / MXFP8) & NVFP4 (W4A4).

Mirrors `ampere_ada/prequant.py` + `ampere_ada/modulation.py` with identical
call semantics so every model adapter (Cosmos, PI0.5, Psi0) can apply the same
4 universal fusion rules uniformly across INT8/INT4 (Ampere/Ada) and FP8/NVFP4
(Blackwell / Jetson AGX Thor SM110).

Binary formats match the repository-owned CUTLASS extensions byte-for-byte:
  - `fp8` (`robotics_cutlass_fp8`, per-tensor E4M3):
      data   : `torch.float8_e4m3fn` [rows, pad_k] (pad_k = ceil16(K))
      scales : `torch.float32` scalar () = max(amax / 448.0, 1e-12)
  - `mxfp8` (`robotics_mxfp8`, optional block-32 E4M3 + UE8M0):
      data   : `torch.float8_e4m3fn` [rows, pad_k] (pad_k = ceil32(K))
      scales : `torch.uint8` [scale_storage_size(rows, pad_k)] in Blackwell 128x4
               TMA swizzled `scale_offset` layout (single-pass, zero global reduction).
  - `fp4` (`robotics_cutlass_fp4`, NVFP4 W4A4 block-16):
      data   : `torch.uint8` [rows, pad_k // 2] (low nibble = even col, pad_k = ceil32(K))
      scales : `torch.uint8` [ceil128(rows), ceil4(pad_k // 16)] in Blackwell SM100
               128x4 TMA swizzled `sfa_offset` layout (unsigned E4M3 `max_abs / 6.0`).
      Uses Blackwell hardware `cvt.rn.satfinite.e2m1x2.f32` PTX in ONE single-pass
      kernel (zero intermediate BF16 HBM round-trip and zero global reduction).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

_FP8_MAX = 448.0
_FP8_MIN_SCALE = 1.0e-12
_SQRT_2_INV = 0.7071067811865476
_SQRT_2_OVER_PI = 0.7978845608028654


@dataclass
class PackedFpActivation:
    """Packed Blackwell FP8 / MXFP8 / NVFP4 activation mirroring `PackedActivation`."""

    data: torch.Tensor
    scales: torch.Tensor
    shape: tuple[int, ...]
    logical_k: int
    precision: str
    format_version: str

    def with_leading_shape(self, leading_shape: tuple[int, ...]) -> PackedFpActivation:
        return PackedFpActivation(
            self.data,
            self.scales,
            tuple(leading_shape),
            self.logical_k,
            self.precision,
            self.format_version,
        )


class PackedFpActivations:
    """Multi-precision container mirroring `ampere_ada.modulation.PackedActivations`."""

    _robotics_packed_input = True

    def __init__(self, packs: dict[str, PackedFpActivation]):
        if not packs:
            raise ValueError("PackedFpActivations requires at least one entry")
        self.packs = dict(packs)

    def for_precision(self, precision: str) -> PackedFpActivation:
        return self.packs[precision]

    @property
    def shape(self) -> tuple[int, ...]:
        first = next(iter(self.packs.values()))
        return (*first.shape, first.logical_k)

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    @property
    def device(self) -> torch.device:
        first = next(iter(self.packs.values()))
        return first.data.device

    def to(self, *args, **kwargs) -> PackedFpActivations:
        return self

    def with_leading_shape(self, leading_shape: tuple[int, ...]) -> PackedFpActivations:
        return PackedFpActivations(
            {k: v.with_leading_shape(leading_shape) for k, v in self.packs.items()}
        )


def _use_mxfp8_for_fp8(rows: int, k: int) -> bool:
    if rows < 128 or k % 32 != 0:
        return False
    from .fp8_linear import (
        SUPPORTED_PREFILL_MXFP8_ROLES,
        fp8_prefill_mxfp8_enabled,
        resolve_fp8_prefill_mxfp8_roles,
    )

    if not fp8_prefill_mxfp8_enabled():
        return False
    roles = resolve_fp8_prefill_mxfp8_roles()
    return roles == SUPPORTED_PREFILL_MXFP8_ROLES


def _pad_k_for_precision(k: int, precision: str, *, mxfp8: bool = False) -> int:
    if precision == "fp8":
        align = 32 if mxfp8 else 16
        return triton.cdiv(k, align) * align
    if precision == "fp4":
        return triton.cdiv(k, 32) * 32
    raise ValueError(f"Unsupported Blackwell FP precision: {precision!r}")


def _format_version(precision: str, *, mxfp8: bool = False) -> str:
    if precision == "fp8":
        return "cutlass-mxfp8-blk32-v1" if mxfp8 else "cutlass-e4m3-tensor-v1"
    if precision == "fp4":
        return "cutlass-nvfp4-blk16-v1"
    raise ValueError(f"Unsupported Blackwell FP precision: {precision!r}")


def _alloc_nvfp4(rows: int, pad_k: int, device: torch.device):
    packed_cols = pad_k // 2
    sf_per_row = pad_k // 16
    rounded_m = triton.cdiv(rows, 128) * 128
    rounded_sf_cols = triton.cdiv(sf_per_row, 4) * 4
    q = torch.empty((rows, packed_cols), device=device, dtype=torch.uint8)
    s = torch.empty((rounded_m, rounded_sf_cols), device=device, dtype=torch.uint8)
    return q, s, triton.cdiv(sf_per_row, 4)


def _alloc_mxfp8(rows: int, pad_k: int, device: torch.device):
    k_tiles = triton.cdiv(pad_k, 128)
    scale_elems = triton.cdiv(rows, 128) * k_tiles * 512
    q = torch.empty((rows, pad_k), device=device, dtype=torch.float8_e4m3fn)
    s = torch.zeros((scale_elems,), device=device, dtype=torch.uint8)
    return q, s, k_tiles


def _alloc_fp8_stage1(rows: int, pad_k: int, device: torch.device):
    tmp = torch.empty((rows, pad_k), device=device, dtype=torch.bfloat16)
    amax_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
    return tmp, amax_i32


# ---------------------------------------------------------------------------
# Device helpers: NVFP4 hardware PTX pack, MXFP8 single-pass pack, FP8 pack
# ---------------------------------------------------------------------------


@triton.jit
def _cvt_f32x2_to_e2m1x2(lo, hi):
    """Blackwell hardware 1-cycle FP32x2 -> packed E2M1x2 (low nibble=lo, high=hi)."""
    return tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[lo, hi],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)


@triton.jit
def _store_nvfp4_tile(
    value,
    row,
    col_start,
    Q,
    S,
    PAD: tl.constexpr,
    TILE: tl.constexpr,
    BLOCKS_K: tl.constexpr,
):
    """Single-pass NVFP4 block-16 quantize + TMA swizzled E4M3 scales + PTX pack."""
    groups = tl.reshape(value, (TILE // 16, 16))
    max_abs = tl.max(tl.abs(groups), axis=1)
    scale = tl.where(max_abs > 0.0, max_abs * (1.0 / 6.0), 1.0)
    scale_fp8 = scale.to(tl.float8e4nv)
    scale_deq = scale_fp8.to(tl.float32)
    scale_deq = tl.where(scale_deq > 0.0, scale_deq, scale)
    inv_scale = 1.0 / scale_deq

    sf_idx = (col_start // 16) + tl.arange(0, TILE // 16)
    sf_valid = sf_idx < (PAD // 16)
    row_i64 = row.to(tl.int64)
    sf_i64 = sf_idx.to(tl.int64)
    sf_off = (
        ((row_i64 >> 7) * BLOCKS_K << 9)
        + ((row_i64 & 0x1F) << 4)
        + (((row_i64 & 0x7F) >> 5) << 2)
        + ((sf_i64 >> 2) << 9)
        + (sf_i64 & 0x3)
    )
    tl.store(S + sf_off, scale_fp8.to(tl.uint8, bitcast=True), sf_valid)

    scaled = tl.reshape(groups * inv_scale[:, None], (TILE // 2, 2))
    lo, hi = tl.split(scaled)
    packed = _cvt_f32x2_to_e2m1x2(lo, hi)
    pair_idx = (col_start // 2) + tl.arange(0, TILE // 2)
    tl.store(Q + row * (PAD // 2) + pair_idx, packed, pair_idx < (PAD // 2))


@triton.jit
def _store_mxfp8_tile(
    value,
    row,
    col_start,
    Q,
    S,
    PAD: tl.constexpr,
    TILE: tl.constexpr,
    K_TILES: tl.constexpr,
):
    """Single-pass MXFP8 block-32 E4M3 + UE8M0 TMA swizzled scale pack."""
    groups = tl.reshape(value, (TILE // 32, 32))
    max_abs = tl.max(tl.abs(groups), axis=1)
    # Round-up to UE8M0 power-of-two exponent matching cutlass::float_ue8m0_t
    raw_scale = max_abs * (1.0 / 448.0)
    bits = raw_scale.to(tl.uint32, bitcast=True)
    # Handle zero / subnormal safely: clamp exponent into [1, 254]
    exp_ceil = ((bits + 0x7FFFFF) >> 23).to(tl.int32)
    exp_u8 = tl.where(raw_scale > 0.0, tl.minimum(tl.maximum(exp_ceil, 1), 254), 0)
    inv_exp = tl.where(exp_u8 > 0, 254 - exp_u8, 0)
    inv_scale = (inv_exp.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    inv_scale = tl.where(exp_u8 > 0, inv_scale, 0.0)

    grp_idx = (col_start // 32) + tl.arange(0, TILE // 32)
    grp_valid = grp_idx < (PAD // 32)
    row_i64 = row.to(tl.int64)
    grp_i64 = grp_idx.to(tl.int64)
    sf_off = (
        ((row_i64 // 128) * K_TILES + (grp_i64 // 4)) * 512
        + (row_i64 % 32) * 16
        + ((row_i64 % 128) // 32) * 4
        + (grp_i64 % 4)
    )
    tl.store(S + sf_off, exp_u8.to(tl.uint8), grp_valid)

    scaled = tl.reshape(groups * inv_scale[:, None], (TILE,))
    scaled = tl.minimum(tl.maximum(scaled, -448.0), 448.0)
    col_idx = col_start + tl.arange(0, TILE)
    tl.store(Q + row * PAD + col_idx, scaled.to(tl.float8e4nv), col_idx < PAD)


@triton.jit
def _store_fp8_stage1_tile(
    value,
    row,
    col_start,
    TMP,
    AMAX_I32,
    PAD: tl.constexpr,
    TILE: tl.constexpr,
):
    idx = col_start + tl.arange(0, TILE)
    valid = idx < PAD
    bf16_val = value.to(tl.bfloat16)
    tl.store(TMP + row * PAD + idx, bf16_val, valid)
    tile_max = tl.max(tl.abs(bf16_val.to(tl.float32)), 0)
    tile_max_i32 = tile_max.to(tl.int32, bitcast=True)
    tl.atomic_max(AMAX_I32, tile_max_i32)


@triton.jit
def _store_fp8_single_row(
    value,
    Q,
    S,
    PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.arange(0, BLOCK)
    valid = idx < PAD
    bf16_f32 = value.to(tl.bfloat16).to(tl.float32)
    row_max = tl.max(tl.abs(bf16_f32), 0)
    scale = tl.maximum(row_max * (1.0 / 448.0), 1.0e-12)
    tl.store(S, scale)
    scaled = tl.minimum(tl.maximum(bf16_f32 * (1.0 / scale), -448.0), 448.0)
    tl.store(Q + idx, scaled.to(tl.float8e4nv), valid)


@triton.jit
def _bf16_to_fp8_stage2_kernel(
    TMP,
    AMAX_I32,
    Q,
    S,
    N_ELEMS,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    amax = tl.load(AMAX_I32).to(tl.float32, bitcast=True)
    scale = tl.maximum(amax * (1.0 / 448.0), 1.0e-12)
    if pid == 0:
        tl.store(S, scale)
    inv_scale = 1.0 / scale
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEMS
    x = tl.load(TMP + offs, mask, 0.0).to(tl.float32)
    scaled = tl.minimum(tl.maximum(x * inv_scale, -448.0), 448.0)
    tl.store(Q + offs, scaled.to(tl.float8e4nv), mask)


def _finalize_fp8_stage2(
    tmp_bf16: torch.Tensor,
    amax_i32: torch.Tensor,
    leading_shape: tuple[int, ...],
    logical_k: int,
) -> PackedFpActivation:
    rows, pad_k = tmp_bf16.shape
    q = torch.empty((rows, pad_k), device=tmp_bf16.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((), device=tmp_bf16.device, dtype=torch.float32)
    n_elems = rows * pad_k
    block = 1024
    grid = (triton.cdiv(n_elems, block),)
    with torch.cuda.device(tmp_bf16.device):
        _bf16_to_fp8_stage2_kernel[grid](
            tmp_bf16,
            amax_i32,
            q,
            s,
            n_elems,
            BLOCK=block,
            num_warps=4,
        )
    return PackedFpActivation(
        q, s, tuple(leading_shape), logical_k, "fp8", _format_version("fp8")
    )


@triton.jit
def _emit_fp_tile(
    value,
    row,
    col_start,
    Q,
    S,
    PAD: tl.constexpr,
    TILE: tl.constexpr,
    BLOCKS_K: tl.constexpr,
    OUT_MODE: tl.constexpr,
):
    # OUT_MODE: 0=nvfp4, 1=fp8 multi-row stage1, 2=fp8 single-row, 3=mxfp8 single-pass
    if OUT_MODE == 0:
        _store_nvfp4_tile(value, row, col_start, Q, S, PAD, TILE, BLOCKS_K)
    elif OUT_MODE == 3:
        _store_mxfp8_tile(value, row, col_start, Q, S, PAD, TILE, BLOCKS_K)
    elif OUT_MODE == 1:
        _store_fp8_stage1_tile(value, row, col_start, Q, S, PAD, TILE)
    else:
        _store_fp8_single_row(value, Q, S, PAD, TILE)


def _dispatch_fp_alloc(
    rows: int,
    k: int,
    precision: str,
    device: torch.device,
    *,
    allow_single_row: bool = True,
):
    use_mx = precision == "fp8" and _use_mxfp8_for_fp8(rows, k)
    pad_k = _pad_k_for_precision(k, precision, mxfp8=use_mx)
    if precision == "fp4":
        q, s, blocks_k = _alloc_nvfp4(rows, pad_k, device)
        return 0, pad_k, q, s, blocks_k, False
    if use_mx:
        q, s, k_tiles = _alloc_mxfp8(rows, pad_k, device)
        return 3, pad_k, q, s, k_tiles, True
    if allow_single_row and rows == 1:
        q = torch.empty((1, pad_k), device=device, dtype=torch.float8_e4m3fn)
        s = torch.empty((), device=device, dtype=torch.float32)
        return 2, pad_k, q, s, 1, False
    tmp, amax_i32 = _alloc_fp8_stage1(rows, pad_k, device)
    return 1, pad_k, tmp, amax_i32, 1, False


def _dispatch_fp_finish(
    mode: int,
    q_or_tmp: torch.Tensor,
    s_or_amax: torch.Tensor,
    leading_shape: tuple[int, ...],
    logical_k: int,
    precision: str,
    use_mx: bool,
) -> PackedFpActivation:
    if mode == 1:
        return _finalize_fp8_stage2(q_or_tmp, s_or_amax, leading_shape, logical_k)
    return PackedFpActivation(
        q_or_tmp,
        s_or_amax,
        tuple(leading_shape),
        logical_k,
        precision,
        _format_version(precision, mxfp8=use_mx),
    )


# ---------------------------------------------------------------------------
# Inline ALU activations (zero 128 KB LUT random gathers!)
# ---------------------------------------------------------------------------


@triton.jit
def _gelu_exact(x):
    return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))


@triton.jit
def _gelu_tanh(x):
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
    return 0.5 * x * (1.0 + t)


# ---------------------------------------------------------------------------
# 1. 2D-Tiled Raw Activation / GELU / Gated GELU -> FP8 / MXFP8 / NVFP4
#    Zero register spilling even for K = 4304 / 6144 / 8192 / 16384!
# ---------------------------------------------------------------------------


@triton.jit
def _prepare_fp_act_tiled_kernel(
    X,
    UP,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    ACT_MODE: tl.constexpr,  # 0=raw, 1=gelu_none, 2=gelu_tanh, 3=gelu_none*up, 4=gelu_tanh*up
    OUT_MODE: tl.constexpr,
    TILE_K: tl.constexpr,
    BLOCKS_K: tl.constexpr,
    SX: tl.constexpr,
    SU: tl.constexpr,
):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * TILE_K
    idx = col_start + tl.arange(0, TILE_K)
    valid = idx < K
    x = tl.load(X + row * SX + idx, valid, 0)
    xf = x.to(tl.float32)
    if ACT_MODE == 0:
        val = tl.where(valid, xf, 0.0)
    elif ACT_MODE == 1:
        val = tl.where(valid, _gelu_exact(xf).to(x.dtype).to(tl.float32), 0.0)
    elif ACT_MODE == 2:
        val = tl.where(valid, _gelu_tanh(xf).to(x.dtype).to(tl.float32), 0.0)
    elif ACT_MODE == 3:
        up = tl.load(UP + row * SU + idx, valid, 0).to(tl.float32)
        g = _gelu_exact(xf).to(x.dtype).to(tl.float32)
        val = tl.where(valid, (g * up).to(x.dtype).to(tl.float32), 0.0)
    else:
        up = tl.load(UP + row * SU + idx, valid, 0).to(tl.float32)
        g = _gelu_tanh(xf).to(x.dtype).to(tl.float32)
        val = tl.where(valid, (g * up).to(x.dtype).to(tl.float32), 0.0)
    _emit_fp_tile(val, row, col_start, Q, S, PAD, TILE_K, BLOCKS_K, OUT_MODE)


def prepare_fp_activation(
    x: torch.Tensor,
    precision: str,
    *,
    up: torch.Tensor | None = None,
    gelu: str | None = None,
) -> PackedFpActivation:
    """Pack BF16 activations (or GELU / gated GELU) directly into FP8/MXFP8/NVFP4."""
    if (
        precision not in ("fp8", "fp4")
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.stride(-1) != 1
        or x.ndim < 2
    ):
        raise ValueError(
            "Expected CUDA BF16 rows with unit feature stride and precision in ('fp8', 'fp4')"
        )
    act_mode = 0
    if gelu is not None:
        if gelu not in ("tanh", "none"):
            raise ValueError("Unsupported GELU approximation")
        if up is not None:
            act_mode = 4 if gelu == "tanh" else 3
        else:
            act_mode = 2 if gelu == "tanh" else 1
    if up is not None and (
        gelu is None
        or up.shape != x.shape
        or up.device != x.device
        or up.dtype != x.dtype
        or up.stride(-1) != 1
    ):
        raise ValueError("Invalid gated activation input")
    k = x.shape[-1]
    rows = x.numel() // k
    try:
        matrix = x.view(rows, k)
    except RuntimeError:
        matrix = x.contiguous().view(rows, k)
    if up is not None:
        try:
            up_matrix = up.view(rows, k)
        except RuntimeError:
            up_matrix = up.contiguous().view(rows, k)
    else:
        up_matrix = matrix
    # Tiled K avoids register spilling; single-row fp8 falls back to stage1+2 when tiled
    out_mode, pad_k, q_or_tmp, s_or_amax, blocks_k, use_mx = _dispatch_fp_alloc(
        rows, k, precision, x.device, allow_single_row=False
    )
    tile_k = 512 if pad_k >= 512 else 256
    grid = (rows, triton.cdiv(pad_k, tile_k))
    with torch.cuda.device(x.device):
        _prepare_fp_act_tiled_kernel[grid](
            matrix,
            up_matrix,
            q_or_tmp,
            s_or_amax,
            K=k,
            PAD=pad_k,
            ACT_MODE=act_mode,
            OUT_MODE=out_mode,
            TILE_K=tile_k,
            BLOCKS_K=blocks_k,
            SX=matrix.stride(0),
            SU=up_matrix.stride(0),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return _dispatch_fp_finish(
        out_mode, q_or_tmp, s_or_amax, tuple(x.shape[:-1]), k, precision, use_mx
    )


# ---------------------------------------------------------------------------
# 2. RMSNorm (+ optional AdaRMS modulation) -> FP8 / MXFP8 / NVFP4
# ---------------------------------------------------------------------------


@triton.jit
def _rmsnorm_fp_kernel(
    X,
    W,
    SCALE,
    SHIFT,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    TOKENS: tl.constexpr,
    OUT_MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS_K: tl.constexpr,
    EPS: tl.constexpr,
    SCALE_OFFSET: tl.constexpr,
    HAS_MOD: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    valid = idx < K
    x = tl.load(X + row * K + idx, valid, 0)
    xf = tl.where(valid, x.to(tl.float32), 0.0)
    inv = tl.rsqrt(tl.sum(xf * xf, 0) / K + EPS)
    if HAS_MOD:
        normed = xf * inv
        off = (row // TOKENS) * K + idx
        sc = tl.load(SCALE + off, valid, 0).to(tl.float32)
        sh = tl.load(SHIFT + off, valid, 0).to(tl.float32)
        val = tl.where(
            valid,
            (normed * (1.0 + sc) + sh).to(tl.bfloat16).to(tl.float32),
            0.0,
        )
    else:
        w = tl.load(W + idx, valid, 0).to(tl.float32)
        val = tl.where(
            valid,
            ((xf * inv) * (SCALE_OFFSET + w)).to(tl.bfloat16).to(tl.float32),
            0.0,
        )
    _emit_fp_tile(val, row, 0, Q, S, PAD, BLOCK, BLOCKS_K, OUT_MODE)


def prepare_rmsnorm_quant(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    precision: str,
    *,
    eps: float = 1e-6,
    scale_offset: float = 0.0,
    cond_scale: torch.Tensor | None = None,
    cond_shift: torch.Tensor | None = None,
) -> PackedFpActivations:
    """Fuse RMSNorm (+ optional AdaRMS) directly into FP8/MXFP8/NVFP4."""
    x_c = x.contiguous()
    k = x_c.shape[-1]
    rows = x_c.numel() // k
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
    out_mode, pad_k, q_or_tmp, s_or_amax, blocks_k, use_mx = _dispatch_fp_alloc(
        rows, k, precision, x_c.device
    )
    block = max(128, triton.next_power_of_2(pad_k))
    with torch.cuda.device(x_c.device):
        _rmsnorm_fp_kernel[(rows,)](
            x_c,
            w_t,
            scale_t,
            shift_t,
            q_or_tmp,
            s_or_amax,
            K=k,
            PAD=pad_k,
            TOKENS=tokens,
            OUT_MODE=out_mode,
            BLOCK=block,
            BLOCKS_K=blocks_k,
            EPS=float(eps),
            SCALE_OFFSET=float(scale_offset),
            HAS_MOD=has_mod,
            num_warps=4 if pad_k <= 2048 else 8,
            enable_fp_fusion=False,
        )
    packed = _dispatch_fp_finish(
        out_mode, q_or_tmp, s_or_amax, tuple(x_c.shape[:-1]), k, precision, use_mx
    )
    return PackedFpActivations({precision: packed})


# ---------------------------------------------------------------------------
# 3. Residual Add + RMSNorm -> (new_residual, FP8 / MXFP8 / NVFP4)
# ---------------------------------------------------------------------------


@triton.jit
def _residual_rmsnorm_fp_kernel(
    RES,
    X,
    W,
    OUT_RES,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    OUT_MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS_K: tl.constexpr,
    EPS: tl.constexpr,
    SCALE_OFFSET: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    valid = idx < K
    r = tl.load(RES + row * K + idx, valid, 0).to(tl.float32)
    x = tl.load(X + row * K + idx, valid, 0).to(tl.float32)
    added_bf16 = (r + x).to(tl.bfloat16)
    tl.store(OUT_RES + row * K + idx, added_bf16, valid)
    af = tl.where(valid, added_bf16.to(tl.float32), 0.0)
    inv = tl.rsqrt(tl.sum(af * af, 0) / K + EPS)
    w = tl.load(W + idx, valid, 0).to(tl.float32)
    val = tl.where(
        valid,
        ((af * inv) * (SCALE_OFFSET + w)).to(tl.bfloat16).to(tl.float32),
        0.0,
    )
    _emit_fp_tile(val, row, 0, Q, S, PAD, BLOCK, BLOCKS_K, OUT_MODE)


def prepare_residual_rmsnorm_quant(
    residual: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    precision: str,
    *,
    eps: float = 1e-6,
    scale_offset: float = 0.0,
) -> tuple[torch.Tensor, PackedFpActivations]:
    """Fuse `new_res = residual + x` and `RMSNorm(new_res)` -> FP8/MXFP8/NVFP4."""
    r_c = residual.contiguous()
    x_c = x.contiguous()
    w_c = weight.contiguous()
    k = r_c.shape[-1]
    rows = r_c.numel() // k
    out_res = torch.empty_like(r_c)
    out_mode, pad_k, q_or_tmp, s_or_amax, blocks_k, use_mx = _dispatch_fp_alloc(
        rows, k, precision, r_c.device
    )
    block = max(128, triton.next_power_of_2(pad_k))
    with torch.cuda.device(r_c.device):
        _residual_rmsnorm_fp_kernel[(rows,)](
            r_c,
            x_c,
            w_c,
            out_res,
            q_or_tmp,
            s_or_amax,
            K=k,
            PAD=pad_k,
            OUT_MODE=out_mode,
            BLOCK=block,
            BLOCKS_K=blocks_k,
            EPS=float(eps),
            SCALE_OFFSET=float(scale_offset),
            num_warps=4 if pad_k <= 2048 else 8,
            enable_fp_fusion=False,
        )
    packed = _dispatch_fp_finish(
        out_mode, q_or_tmp, s_or_amax, tuple(r_c.shape[:-1]), k, precision, use_mx
    )
    return out_res, PackedFpActivations({precision: packed})


# ---------------------------------------------------------------------------
# 4. Affine LayerNorm -> FP8 / MXFP8 / NVFP4 (Vision 24L + 4 PatchMergers)
# ---------------------------------------------------------------------------


@triton.jit
def _layernorm_fp_kernel(
    X,
    W,
    B,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    OUT_MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS_K: tl.constexpr,
    EPS: tl.constexpr,
    HAS_AFFINE: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    valid = idx < K
    x = tl.load(X + row * K + idx, valid, 0).to(tl.float32)
    mean = tl.sum(tl.where(valid, x, 0.0), 0) / K
    centered = tl.where(valid, x - mean, 0.0)
    var = tl.sum(centered * centered, 0) / K
    normed = centered * tl.rsqrt(var + EPS)
    if HAS_AFFINE:
        w = tl.load(W + idx, valid, 0).to(tl.float32)
        b = tl.load(B + idx, valid, 0).to(tl.float32)
        val = tl.where(valid, (normed * w + b).to(tl.bfloat16).to(tl.float32), 0.0)
    else:
        val = tl.where(valid, normed.to(tl.bfloat16).to(tl.float32), 0.0)
    _emit_fp_tile(val, row, 0, Q, S, PAD, BLOCK, BLOCKS_K, OUT_MODE)


def prepare_layernorm_quant(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    precision: str,
    *,
    eps: float = 1e-6,
) -> PackedFpActivations:
    """Fuse LayerNorm (optional weight+bias) directly into FP8/MXFP8/NVFP4."""
    x_c = x.contiguous()
    k = x_c.shape[-1]
    rows = x_c.numel() // k
    has_affine = weight is not None and bias is not None
    w_c = weight.contiguous() if has_affine else x_c
    b_c = bias.contiguous() if has_affine else x_c
    out_mode, pad_k, q_or_tmp, s_or_amax, blocks_k, use_mx = _dispatch_fp_alloc(
        rows, k, precision, x_c.device
    )
    block = max(128, triton.next_power_of_2(pad_k))
    with torch.cuda.device(x_c.device):
        _layernorm_fp_kernel[(rows,)](
            x_c,
            w_c,
            b_c,
            q_or_tmp,
            s_or_amax,
            K=k,
            PAD=pad_k,
            OUT_MODE=out_mode,
            BLOCK=block,
            BLOCKS_K=blocks_k,
            EPS=float(eps),
            HAS_AFFINE=has_affine,
            num_warps=4 if pad_k <= 2048 else 8,
            enable_fp_fusion=False,
        )
    packed = _dispatch_fp_finish(
        out_mode, q_or_tmp, s_or_amax, tuple(x_c.shape[:-1]), k, precision, use_mx
    )
    return PackedFpActivations({precision: packed})


# ---------------------------------------------------------------------------
# 5. LayerNorm + AdaLN Modulation (+ optional Gated Residual) -> FP8/MXFP8/NVFP4
# ---------------------------------------------------------------------------


@triton.jit
def _norm_modulation_fp_kernel(
    X,
    SCALE,
    SHIFT,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    TOKENS: tl.constexpr,
    OUT_MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS_K: tl.constexpr,
    EPS: tl.constexpr,
    FUSE_NORM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    valid = idx < K
    x = tl.load(X + row * K + idx, valid, 0)
    if FUSE_NORM:
        xf = x.to(tl.float32)
        mean = tl.sum(tl.where(valid, xf, 0.0), 0) / K
        centered = tl.where(valid, xf - mean, 0.0)
        var = tl.sum(centered * centered, 0) / K
        x_in = (centered * tl.rsqrt(var + EPS)).to(x.dtype)
    else:
        x_in = x
    off = (row // TOKENS) * K + idx
    sc = tl.load(SCALE + off, valid, 0).to(tl.float32)
    sh = tl.load(SHIFT + off, valid, 0).to(tl.float32)
    factor = (1.0 + sc).to(x.dtype).to(tl.float32)
    product = (x_in.to(tl.float32) * factor).to(x.dtype).to(tl.float32)
    val = tl.where(valid, (product + sh).to(x.dtype).to(tl.float32), 0.0)
    _emit_fp_tile(val, row, 0, Q, S, PAD, BLOCK, BLOCKS_K, OUT_MODE)


def prepare_norm_modulation(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    precision: str,
    *,
    eps: float = 1e-6,
    fuse_norm: bool = True,
) -> PackedFpActivation:
    """Fuse (LayerNorm +) AdaLN modulation directly into FP8/MXFP8/NVFP4."""
    x_c = x.contiguous()
    k = x_c.shape[-1]
    rows = x_c.numel() // k
    scale_t = scale.reshape(-1, k).contiguous()
    shift_t = shift.reshape(-1, k).contiguous()
    tokens = rows // scale_t.shape[0]
    out_mode, pad_k, q_or_tmp, s_or_amax, blocks_k, use_mx = _dispatch_fp_alloc(
        rows, k, precision, x_c.device
    )
    block = max(128, triton.next_power_of_2(pad_k))
    with torch.cuda.device(x_c.device):
        _norm_modulation_fp_kernel[(rows,)](
            x_c,
            scale_t,
            shift_t,
            q_or_tmp,
            s_or_amax,
            K=k,
            PAD=pad_k,
            TOKENS=tokens,
            OUT_MODE=out_mode,
            BLOCK=block,
            BLOCKS_K=blocks_k,
            EPS=float(eps),
            FUSE_NORM=fuse_norm,
            num_warps=4 if pad_k <= 2048 else 8,
            enable_fp_fusion=False,
        )
    return _dispatch_fp_finish(
        out_mode, q_or_tmp, s_or_amax, tuple(x_c.shape[:-1]), k, precision, use_mx
    )


@triton.jit
def _residual_norm_modulation_fp_kernel(
    X,
    Y,
    GATE,
    SCALE,
    SHIFT,
    OUT_RES,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    TOKENS: tl.constexpr,
    OUT_MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS_K: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    valid = idx < K
    off = (row // TOKENS) * K + idx
    x = tl.load(X + row * K + idx, valid, 0)
    y = tl.load(Y + row * K + idx, valid, 0)
    g = tl.load(GATE + off, valid, 0)
    prod = (g.to(tl.float32) * y.to(tl.float32)).to(x.dtype)
    res_bf16 = (x.to(tl.float32) + prod.to(tl.float32)).to(x.dtype)
    tl.store(OUT_RES + row * K + idx, res_bf16, valid)

    rf = res_bf16.to(tl.float32)
    mean = tl.sum(tl.where(valid, rf, 0.0), 0) / K
    centered = tl.where(valid, rf - mean, 0.0)
    var = tl.sum(centered * centered, 0) / K
    normed = (centered * tl.rsqrt(var + EPS)).to(x.dtype)

    sc = tl.load(SCALE + off, valid, 0).to(tl.float32)
    sh = tl.load(SHIFT + off, valid, 0).to(tl.float32)
    factor = (1.0 + sc).to(x.dtype).to(tl.float32)
    mprod = (normed.to(tl.float32) * factor).to(x.dtype).to(tl.float32)
    val = tl.where(valid, (mprod + sh).to(x.dtype).to(tl.float32), 0.0)
    _emit_fp_tile(val, row, 0, Q, S, PAD, BLOCK, BLOCKS_K, OUT_MODE)


def prepare_residual_norm_modulation(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    precision: str,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, PackedFpActivation]:
    """Fuse Gated Residual + LayerNorm + AdaLN modulation directly into FP8/MXFP8/NVFP4."""
    x_c = x.contiguous()
    y_c = y.contiguous()
    k = x_c.shape[-1]
    rows = x_c.numel() // k
    gate_t = gate.reshape(-1, k).contiguous()
    scale_t = scale.reshape(-1, k).contiguous()
    shift_t = shift.reshape(-1, k).contiguous()
    tokens = rows // scale_t.shape[0]
    out_res = torch.empty_like(x_c)
    out_mode, pad_k, q_or_tmp, s_or_amax, blocks_k, use_mx = _dispatch_fp_alloc(
        rows, k, precision, x_c.device
    )
    block = max(128, triton.next_power_of_2(pad_k))
    with torch.cuda.device(x_c.device):
        _residual_norm_modulation_fp_kernel[(rows,)](
            x_c,
            y_c,
            gate_t,
            scale_t,
            shift_t,
            out_res,
            q_or_tmp,
            s_or_amax,
            K=k,
            PAD=pad_k,
            TOKENS=tokens,
            OUT_MODE=out_mode,
            BLOCK=block,
            BLOCKS_K=blocks_k,
            EPS=float(eps),
            num_warps=4 if pad_k <= 2048 else 8,
            enable_fp_fusion=False,
        )
    packed = _dispatch_fp_finish(
        out_mode, q_or_tmp, s_or_amax, tuple(x_c.shape[:-1]), k, precision, use_mx
    )
    return out_res, packed


# ---------------------------------------------------------------------------
# 6. 2D-Tiled SDPA Output [B, H, S, D] Transpose + Quant -> FP8/MXFP8/NVFP4
# ---------------------------------------------------------------------------


@triton.jit
def _bhsd_fp_tiled_kernel(
    Y,
    Q,
    S,
    T_START,
    T_LEN,
    SB,
    SH,
    SS,
    HEADS: tl.constexpr,
    HDIM: tl.constexpr,
    PAD: tl.constexpr,
    OUT_MODE: tl.constexpr,
    TILE_K: tl.constexpr,
    BLOCKS_K: tl.constexpr,
):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * TILE_K
    b = row // T_LEN
    t = row % T_LEN + T_START
    idx = col_start + tl.arange(0, TILE_K)
    K = HEADS * HDIM
    valid = idx < K
    h = idx // HDIM
    d = idx % HDIM
    y_val = tl.load(Y + b * SB + h * SH + t * SS + d, valid, 0)
    val = tl.where(valid, y_val.to(tl.float32), 0.0)
    _emit_fp_tile(val, row, col_start, Q, S, PAD, TILE_K, BLOCKS_K, OUT_MODE)


def prepare_bhsd_quant(
    y: torch.Tensor,
    precision: str,
    *,
    t_start: int = 0,
    t_len: int | None = None,
    squeeze_batch: bool = False,
) -> PackedFpActivation:
    """Fuse SDPA [B, H, S, D] transpose+reshape directly into FP8/MXFP8/NVFP4."""
    bsz, heads, seq_len, hdim = y.shape
    length = seq_len - t_start if t_len is None else t_len
    k = heads * hdim
    rows = bsz * length
    out_mode, pad_k, q_or_tmp, s_or_amax, blocks_k, use_mx = _dispatch_fp_alloc(
        rows, k, precision, y.device, allow_single_row=False
    )
    tile_k = 512 if pad_k >= 512 else 256
    grid = (rows, triton.cdiv(pad_k, tile_k))
    with torch.cuda.device(y.device):
        _bhsd_fp_tiled_kernel[grid](
            y,
            q_or_tmp,
            s_or_amax,
            t_start,
            length,
            y.stride(0),
            y.stride(1),
            y.stride(2),
            HEADS=heads,
            HDIM=hdim,
            PAD=pad_k,
            OUT_MODE=out_mode,
            TILE_K=tile_k,
            BLOCKS_K=blocks_k,
            num_warps=4,
            enable_fp_fusion=False,
        )
    leading = (length,) if squeeze_batch and bsz == 1 else (bsz, length)
    return _dispatch_fp_finish(
        out_mode, q_or_tmp, s_or_amax, leading, k, precision, use_mx
    )


# ---------------------------------------------------------------------------
# 7. 2D-Tiled SiLU(gate) * up -> FP8 / MXFP8 / NVFP4 (SwiGLU)
# ---------------------------------------------------------------------------


@triton.jit
def _silu_mul_fp_tiled_kernel(
    GATE,
    UP,
    Q,
    S,
    K: tl.constexpr,
    PAD: tl.constexpr,
    OUT_MODE: tl.constexpr,
    TILE_K: tl.constexpr,
    BLOCKS_K: tl.constexpr,
    SG: tl.constexpr,
    SU: tl.constexpr,
):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * TILE_K
    idx = col_start + tl.arange(0, TILE_K)
    valid = idx < K
    g = tl.load(GATE + row * SG + idx, valid, 0)
    u = tl.load(UP + row * SU + idx, valid, 0).to(tl.float32)
    gf = g.to(tl.float32)
    act = (gf * tl.sigmoid(gf)).to(g.dtype).to(tl.float32)
    val = tl.where(valid, (act * u).to(g.dtype).to(tl.float32), 0.0)
    _emit_fp_tile(val, row, col_start, Q, S, PAD, TILE_K, BLOCKS_K, OUT_MODE)


def prepare_silu_mul_quant(
    gate: torch.Tensor,
    up: torch.Tensor,
    precision: str,
) -> PackedFpActivation:
    """Fuse SiLU(gate) * up directly into FP8/MXFP8/NVFP4."""
    k = gate.shape[-1]
    rows = gate.numel() // k
    g2 = gate.view(rows, k) if gate.stride(-1) == 1 else gate.contiguous().view(rows, k)
    u2 = up.view(rows, k) if up.stride(-1) == 1 else up.contiguous().view(rows, k)
    out_mode, pad_k, q_or_tmp, s_or_amax, blocks_k, use_mx = _dispatch_fp_alloc(
        rows, k, precision, gate.device, allow_single_row=False
    )
    tile_k = 512 if pad_k >= 512 else 256
    grid = (rows, triton.cdiv(pad_k, tile_k))
    with torch.cuda.device(gate.device):
        _silu_mul_fp_tiled_kernel[grid](
            g2,
            u2,
            q_or_tmp,
            s_or_amax,
            K=k,
            PAD=pad_k,
            OUT_MODE=out_mode,
            TILE_K=tile_k,
            BLOCKS_K=blocks_k,
            SG=g2.stride(0),
            SU=u2.stride(0),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return _dispatch_fp_finish(
        out_mode, q_or_tmp, s_or_amax, tuple(gate.shape[:-1]), k, precision, use_mx
    )
