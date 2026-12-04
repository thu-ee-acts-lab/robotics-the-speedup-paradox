# Cross-Architecture Quantization Guide (Ampere/Ada INT vs Blackwell/Thor FP)

Design every quantization backend behind **one uniform upper-layer interface** while keeping numeric formats, scale layouts, and hardware backend identifiers completely explicit and never conflated.

---

## 1. Format & Hardware Backend Taxonomy

| Precision | Target Arch | Element & Scale Format | Quant Pass | Alignment |
| --- | --- | --- | --- | --- |
| `int8` | Ampere / Ada (`SM80–89`) | Signed INT8 W8A8, per-row FP32 act scale, per-out-channel FP32 weight scale, INT32 acc → BF16 | Single-pass per row | `K % 128 == 0`, `N % 8 == 0` |
| `int4` | Ampere / Ada (`SM80–89`) | Signed INT4 W4A4 (low nibble = even col), per-row FP32 act scale, per-out-channel FP32 weight scale, INT32 acc → BF16 | Single-pass per row | `K % 128 == 0`, `N % 8 == 0` |
| `fp8` (`cutlass_e4m3`) | Blackwell / Thor (`SM100/110`) | E4M3 (`float8_e4m3fn`) W8A8, per-tensor FP32 scale `max(amax / 448, 1e-12)`, FP32 acc → BF16 | 1-pass if `M==1`, **2-pass** if `M>1` | `K % 16 == 0`, `N % 16 == 0` |
| `mxfp8` (FP8 block-scaled) | Blackwell / Thor (`SM100/110`) | Block-32 E4M3 + unsigned E8M0 (`ue8m0`) TMA 128×4 swizzled scales, FP32 acc → BF16 | **Single-pass** per 32-elem block | `K % 32 == 0`, `N % 32 == 0` |
| `fp4` (`nvfp4` W4A4) | Blackwell / Thor (`SM100/110`) | Block-16 E2M1 (low nibble = even col) + unsigned E4M3 (`ue4m3`) TMA 128×4 swizzled scales, FP32 acc → BF16 | **Single-pass** per 16-elem block | `K % 32 == 0`, `N % 32 == 0` |

**Hard rule**: Never label `INT4` as `FP4`, never report fake quantization or enqueue-only calls as real speedup, and always record the real `backend` ID on every replaced module.

---

## 2. Uniform Python Interface Contract (1:1 Across INT and FP)

Every quantized Linear wrapper (`IntegerLinear`, `Fp8CutlassLinear`, `Fp4CutlassLinear`) and PreQuant producer MUST implement the exact same surface so model adapters stay architecture-agnostic across LLM, Diffusion/DiT, VLM, and VLA codebases:

1. **Packed activation carriers**:
   - `PackedActivation(data, scales, shape, logical_k, ..., format_version)`
   - `PackedActivations` container (`_is_packed_input = True`) exposing:
     - `.for_bits(bits)` or `.for_precision(precision)`
     - `@property def shape` -> `(*first.shape, first.logical_k)` *(critical for Transformer layers that inspect `hidden_states.shape[:-1]`!)*
     - `@property def dtype`, `@property def device`, `.to(*args, **kwargs) -> self`, `.with_leading_shape(shape)`
2. **Linear module lifecycle**:
   - `from_linear(linear, ...)` -> offline weight packing + transparent zero-padding to hardware alignment (`16` / `32` / `128`).
   - `weight` property -> return a zero-size BF16 `_weight_descriptor` buffer on the weight device so downstream `.weight.device` / `.weight.dtype` checks never raise `AttributeError`.
   - `pack_input(x)` -> packs BF16 input (with automatic tail zero-padding if `padded_in != in_features`).
   - `forward_packed(packed)` -> accepts a single `Packed*Activation` object (and slices output back to `out_features` if `padded_out != out_features`).
   - `forward(x)` -> accepts raw BF16, `Packed*Activation`, or `Packed*Activations`.
   - `forward_gelu(x, up=None, *, approximate="tanh"|"none")` and `forward_swiglu(gate, up)` -> fused activation + Quant/Pack + GEMM.
3. **Clean switch partitioning**:
   - **`LOW_PRECISION_SWITCHES`** (valid for `int8`, `int4`, `fp8`, `fp4`): `rmsnorm_quant`, `modulation_quant`, `norm_modulation_quant`, `residual_norm_modulation_quant`, `shared_quant`, `activation_quant_fusion`.
   - **`INTEGER_ONLY_SWITCHES`** (valid only for `int8`, `int4`): `integer_grouped`, `integer_pack_reuse`, `integer_qkv`, `integer_gate_up`, `integer_group_views`, `integer_biasless`.
   - `PRECISION_SWITCHES = LOW_PRECISION_SWITCHES | INTEGER_ONLY_SWITCHES` so any benchmark harness can cleanly strip all precision switches to construct the matched `lossless` anchor.

---

## 3. Non-Aligned Dimension Padding (Critical Gotcha!)

Many real Transformer/Vision/DiT MLPs use dimensions like `4304` (`4304 % 16 == 0`, **but `4304 % 32 == 16`**!), which triggers `TORCH_CHECK` crashes on 32-aligned NVFP4 / MXFP8 CUTLASS GEMMs unless padded:

- At `from_linear`: compute `padded_out = ceil_align(N, align)` and `padded_in = ceil_align(K, align)`, zero-pad weight (and bias if present) before packing.
- In Triton PreQuant: mask `valid = idx < K`, fill masked lanes with `0.0`, and pack up to `PAD = ceil_align(K, align)` so zero-padding costs **0 extra kernels**.
- After GEMM: reshape to `(*leading, padded_out)` and slice `[..., :out_features].contiguous()` only when `padded_out != out_features`.

---

## 4. Blackwell / Thor Kernel Engineering Playbook

### 4.1 TMA 128×4 Swizzled Scale-Factor Offsets
Both CUTLASS SM100 NVFP4 (`sf_vec=16`, `blocks_k = ceil(ceil(K/16)/4)`) and MXFP8 (`sf_vec=32`, `k_tiles = ceil(K/128)`) use the exact same 128×4 Blackwell TMA swizzle:

```python
# NVFP4 (row: int64, sf_idx: int64 in [0, PAD // 16))
sf_off = (
    ((row >> 7) * blocks_k << 9)
    + ((row & 0x1F) << 4)
    + (((row & 0x7F) >> 5) << 2)
    + ((sf_idx >> 2) << 9)
    + (sf_idx & 0x3)
)

# MXFP8 (row: int64, grp_idx: int64 in [0, PAD // 32))
# Zero-initialize the scale buffer so padding rows/groups stay 0!
sf_off = (
    ((row // 128) * k_tiles + (grp_idx // 4)) * 512
    + (row % 32) * 16
    + ((row % 128) // 32) * 4
    + (grp_idx % 4)
)
```

### 4.2 Hardware 1-Cycle Blackwell NVFP4 PTX Instruction
Replace software E2M1 threshold cascades (18+ vector ops) in Triton with Blackwell's native 1-cycle PTX instruction (verified bit-exact against CUTLASS CUDA `__nv_cvt_float2_to_fp4x2(..., __NV_E2M1, cudaRoundNearest)`):

```python
@triton.jit
def _cvt_f32x2_to_e2m1x2(lo, hi):
    # Operand order: $2 -> high nibble, $1 -> low nibble
    return tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[lo, hi],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
```

### 4.3 Avoid Register Spilling, LUT Thrashing & Hidden Copies
- **2D tiling on wide MLPs (`K = 4096–16384`)**: Never load an entire `K=8192` row into one CTA's registers (`BLOCK=8192` spills 32 KB to local memory!). Launch a 2D grid `(rows, cdiv(pad_k, TILE_K))` with `TILE_K = 256` or `512` (zero spilling).
- **Inline ALU activations**: Use `0.5 * x * (1 + tl.math.erf(x * 0.7071067811865476))` (exact GELU), `2.0 * tl.sigmoid(2.0 * inner) - 1.0` (tanh GELU), and `x * tl.sigmoid(x)` (SiLU) instead of random 128 KB LUT gathers.
- **Zero-copy strided views**: Never call `gate.contiguous(), up.contiguous()` or `x.reshape(rows, k)` on strided `ProjectionSlice` views (`stride(-1) == 1`); use `x.view(rows, k)` and pass `SX = matrix.stride(0)` directly into Triton PreQuant kernels.
- **Eliminate `FillFunctor` storms**: Avoid calling `torch.zeros((1,), dtype=torch.int32)` per Linear for global `amax`; prefer single-pass block-scaled `MXFP8` / `NVFP4` / per-row `INT`.

### 4.4 Per-Tensor FP8 vs Single-Pass MXFP8
- Per-tensor E4M3 (`cutlass_e4m3`) works well at small/medium `M`, but at large `M` (e.g., LLM prefill or video DiT `M >= 1024`) its 2-pass global `amax` + BF16 intermediate write/read saturates memory bandwidth.
- Switching large-`M` layers (`M >= 128`, `K,N % 32 == 0`) to **single-pass MXFP8 (block-32 UE8M0)** eliminates Stage-2 HBM traffic and global `atomic_max` contention while improving scale granularity (32 elements vs entire tensor).

### 4.5 Blackwell / Jetson AGX Thor (`sm_110a`) Toolchain Notes
- Build CUTLASS 4.x extensions with explicit target arch (e.g. `TORCH_CUDA_ARCH_LIST=11.0a` for Thor, `10.0a` for B200) and CUDA 13.x Toolkit.
- If Triton's bundled `ptxas-blackwell` fails with `Value 'sm_110a' is not defined for option 'gpu-name'`, explicitly export:
  ```bash
  export TRITON_PTXAS_PATH=$CUDA_HOME/bin/ptxas
  export TRITON_PTXAS_BLACKWELL_PATH=$CUDA_HOME/bin/ptxas
  ```
- Lock Jetson power/clock before benchmarking (`sudo nvpmodel -m 0 && sudo jetson_clocks`) and record `cur_freq` / `max_freq`.
