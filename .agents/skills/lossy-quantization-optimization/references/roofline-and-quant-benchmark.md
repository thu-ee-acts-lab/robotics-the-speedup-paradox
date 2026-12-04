# Roofline Diagnosis & Quantization Benchmark Protocol

Use this protocol to measure honest `vsLossless` speedups, classify quantized GPU kernels cleanly, and explain why the exact same quantized model behaves very differently across datacenter GPUs vs edge GPUs and across LLM, Diffusion/DiT, VLM, and VLA workloads.

---

## 1. Three-Protocol Anchoring (`original` / `lossless` / `lossy`)

Every quantization benchmark MUST run all three anchors on the same GPU, clock mode, and input shape (`warmup >= 3`, `repeats >= 10`, reporting **median + P95/P99** `torch.cuda.Event` GPU time, synchronized wall clock, and **peak GPU memory**):

1. **`original`**: Unmodified BF16/FP16 model.
2. **`lossless`**: Saturated lossless BF16/FP16 model (same shared fusions, layout, caches, CUDA Graph — zero precision reduction).
3. **`lossy`**: Quantized (or pruned/distilled) candidate layered on top of **`lossless`**.

Always report **both** ratios side by side:
- `vsOrig = original_gpu_ms / candidate_gpu_ms`
- **`vsLossless = lossless_gpu_ms / candidate_gpu_ms`** *(the ONLY honest metric for incremental quantization speedup)*

---

## 2. Quantized Operator-Category Profiler Classification

Bucket steady-state self-CUDA kernel time in strict priority order (low-precision GEMMs and PreQuant MUST be matched before generic `gemm_bf16` / `norm_rope` / `elementwise`):

| Priority & Bucket | Example Kernel Patterns |
| --- | --- |
| 1. `quant_pack` | `_prepare`, `_rmsnorm_quant`, `_layernorm_quant`, `_norm_modulation_fp`, `_bhsd_fp`, `_silu_mul_fp`, `_bf16_to_fp8`, `pack_matrix_fp4`, `pack_bf16_mxfp8`, `silu_mul_pack_fp4` |
| 2. `attention` | `fmha`, `flash_attn`, `flash_fwd`, `efficient_attention`, `cudnn_sdpa`, `sage_attn` |
| 3. `conv` | `xmma_fprop`, `implicit_convolve`, `cudnn`, `conv3d`, `conv2d` |
| 4. `gemm_fp4` | `e2m1`, `nvf4`, `nvfp4`, `fp4` |
| 5. `gemm_fp8` | `e4m3`, `mx_float8`, `mxfp8`, `mxf8f6f4`, `fp8` |
| 6. `gemm_int` | `integer_subbyte`, `defaultgemmwithvisitor`, `i16832`, `i16864`, `int4`, `int8`, `s8_s8`, `s4_s4` |
| 7. `gemm_bf16` | `nvjet` *(Blackwell cuBLASLt!)*, `gemm`, `gemv`, `cutlass`, `cublas`, `splitk`, `s16816`, `hmma` |
| 8. `norm_rope` | `layer_norm`, `rms_norm`, `_rope`, `rotary`, `qk_norm`, `_qkv_rope`, `_joint_qkv` |
| 9. `copy_mem` | `memcpy`, `memset`, `catarray`, `copy_kernel` |
| 10. `elementwise` | `elementwise`, `modulate`, `residual`, `gelu`, `silu`, `swiglu`, `softmax`, `fill` |
| 11. `other` | Everything else — **must be `< 1%`** of total kernel time! |

**Healthy quantized profile check**:
- Residual `gemm_bf16` matches the declared unquantized scope (`< 1%` for `all`-linear scope).
- `quant_pack` stays small relative to GEMM savings (e.g., `< 8–12%` of total time; if `quant_pack` approaches or exceeds GEMM savings, check for missing Producer Fusion, 2-pass `amax` overhead, or register spilling).
- `copy_mem` did **not** jump after quantization (if it jumped, look for `.contiguous()` / `.reshape()` on strided views or unpadded slicing copies).

---

## 3. Roofline Diagnosis: Datacenter GPU vs Edge Blackwell GPU

Why the exact same quantized model shows sharply different `vsLossless` gains on a high-SM datacenter GPU (e.g. 142-SM, ~960 GB/s) vs a compact edge Blackwell GPU (e.g. 20-SM, ~273 GB/s unified LPDDR5X):

1. **Wave Occupancy at Small `M` (`M = 1–110`, LLM decode / small heads)**:
   - On 142 SMs, a non-Split-K quantized tile (`64×64` or `128×128`) launches only `16–64` CTAs → leaving **55–88% of SMs idle**, while cuBLASLt BF16 uses Split-K to fill all 142 SMs. Result: W8A8/W4A4 can barely beat BF16 or even regress on tiny-`M` modules (consider W4A16/W8A16 weight-only GEMV kernels for `M=1` LLM decode on high-SM GPUs, or leave tiny heads in BF16).
   - On 20 SMs, even `M=30, N=2048` saturates all 20 SMs without Split-K, so low-precision GEMMs run at full wave efficiency.
2. **Memory-Bandwidth Amplification**:
   - At ~273 GB/s (~3.5× lower bandwidth than ~960 GB/s GDDR6), small/medium-`M` layers sit deeply in the **memory-bandwidth-bound** regime. Cutting weight bytes by 2× (FP8/MXFP8) or 4× (NVFP4) translates directly into ~1.8×–3.0× GEMM speedup.
3. **Amdahl Ceiling & Non-Linear Levers**:
   - Always check `GEMM_share` on `lossless`:
     - `GEMM_share >= 75%` → full-scope NVFP4 (`W4A4`) achieves `> 2.0× vsLossless` on edge Blackwell.
     - `GEMM_share <= 40%` (e.g. long-sequence video DiT with heavy FlashAttention, or Conv-heavy vision encoder) → linear quantization is bounded by Amdahl's Law; report GEMM speedup alongside end-to-end ceiling and pursue **FP8/INT8 Attention, KV quantization, token pruning, or step distillation**.

---

## 4. Lossy Verification & Quality Honesty Checklist

- [ ] **Operator GPU parity & L2-flush microbenchmarks**: Compare every fused quantized kernel against its unfused same-precision reference (`torch.equal` on exact packers; explicit `atol/rtol` on fused producers; test non-aligned dims like `4304`, `M=1`, multi-row, strided views, NaN/Inf). When microbenchmarking isolated kernels, **flush L2 cache** before each timed launch so small tensors do not report inflated L2-resident bandwidth.
- [ ] **Hardware-counter spot-check**: Run `ptxas --verbose` (zero/minimal register spill) and `ncu` on hot PreQuant / GEMM kernels contributing `> 5%` of total time.
- [ ] **Model rollback**: Context-manager exit restores the exact original BF16 modules cleanly.
- [ ] **Real execution evidence**: Record actual backend IDs, dtypes, alignment padding, and quantized profiler buckets (`Other < 1%`) — never present fake quant or enqueue-only calls as real speedup.
- [ ] **4D Pareto & Thermal Steady-State boundary**:
  - Tag synthetic timing runs explicitly as `random_init_timing_only`.
  - Evaluate trained checkpoints separately for numerical error (output deviation / PPL / FID / action L1) and downstream task success.
  - On edge devices, run a 3–5 min sustained load check alongside locked-clock burst benchmarks to verify thermal steady-state latency and power.
  - If an aggressive 4-bit configuration yields zero task success, report the latency and failure honestly and do **not** compute success-conditioned speedup.
- [ ] **Preserve failed/slower candidates**: Keep slower or accuracy-failed scopes (e.g., tiny-`M` heads on high-SM GPUs, 2-pass FP8 on large-`M` DiT, unsmoothed W4A4) in the experiment ledger with root-cause diagnosis.
