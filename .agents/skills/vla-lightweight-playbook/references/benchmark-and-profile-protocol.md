# Benchmark, Profiling & Hardware Roofline Protocol

Use this protocol to obtain reproducible, honest cross-device numbers and diagnose why quantization speedups differ drastically between datacenter GPUs and edge GPUs.

---

## 1. Zero-Checkpoint 3-Protocol Harness

Every model family should expose a self-contained synthetic benchmark runner with:
- **Inputs**: Random BF16 weights + production-shape synthetic inputs (`weights: random_init_timing_only`), zero checkpoint downloads, zero simulator/tokenizer dependency.
- **Timing discipline**:
  - `warmup >= 3`, `repeats >= 10` (median reported).
  - Record **both** `torch.cuda.Event(enable_timing=True)` pure GPU duration and synchronized wall clock (`torch.cuda.synchronize()` before start and after end).
  - For multi-stage pipelines (e.g. `Vision` / `Language` / `Action DiT`), record inter-stage CUDA events so every optimization's impact is visible per stage.
- **Direct anchors**:
  - `vsOrig = original_gpu_ms / candidate_gpu_ms`
  - `vsLossless = lossless_gpu_ms / candidate_gpu_ms` (mandatory for every quantized variant — never attribute lossless CUDA Graph / fusion gains to quantization!).

---

## 2. Operator-Category Profiler Classification

Run `torch.profiler.profile(activities=[ProfilerActivity.CUDA])` on one steady-state iteration (after warmup) and bucket self-CUDA kernel time into mutually exclusive categories:

| Bucket | Example Kernel Patterns |
| --- | --- |
| `quant_pack` | `_prepare`, `_rmsnorm_quant`, `_layernorm_quant`, `_norm_modulation_fp`, `_bhsd_fp`, `_silu_mul_fp`, `_bf16_to_fp8`, `pack_matrix_fp4`, `pack_bf16_mxfp8`, `silu_mul_pack_fp4` |
| `attention` | `fmha`, `flash_attn`, `flash_fwd`, `efficient_attention`, `cudnn_sdpa` |
| `conv` | `xmma_fprop`, `implicit_convolve`, `cudnn`, `conv3d`, `conv2d` |
| `gemm_fp4` | `e2m1`, `nvf4`, `nvfp4`, `fp4` *(must precede `gemm_fp8` and `gemm_bf16`)* |
| `gemm_fp8` | `e4m3`, `mx_float8`, `mxfp8`, `mxf8f6f4`, `fp8` *(must precede `gemm_bf16`)* |
| `gemm_int` | `integer_subbyte`, `defaultgemmwithvisitor`, `i16832`, `i16864`, `int4`, `int8`, `s8_s8`, `s4_s4` |
| `gemm_bf16` | `nvjet` *(Blackwell cuBLASLt!)*, `gemm`, `gemv`, `cutlass`, `cublas`, `splitk`, `s16816`, `hmma` |
| `norm_rope` | `layer_norm`, `rms_norm`, `_rope`, `rotary`, `qk_norm`, `_vae_norm`, `_qkv_rope`, `_joint_qkv` |
| `copy_mem` | `memcpy`, `memset`, `catarray`, `copy_kernel` |
| `elementwise` | `elementwise`, `modulate`, `residual`, `gelu`, `silu`, `swiglu`, `softmax`, `fill` |
| `other` | Everything else — **must be `< 1%` of total kernel time** on optimized runs; if higher, inspect `top_kernels` immediately! |

---

## 3. Roofline Diagnosis: Datacenter GPU vs Edge Blackwell GPU

Why the exact same model shows completely different `vsLossless` quantization speedups on a high-SM datacenter GPU (e.g. 142-SM, 960 GB/s) vs a compact edge Blackwell GPU (e.g. 20-SM, ~273 GB/s unified LPDDR5X):

1. **Wave Occupancy at Small `M` (`M = 30–110`)**:
   - On 142 SMs, a single-wave non-Split-K GEMM tile (`64×64` or `128×128`) launches only `24–64` CTAs → leaving **55–83% of SMs idle**, while cuBLASLt BF16 uses Split-K to fill all 142 SMs. Result: 8-bit GEMM barely beats BF16, and tiny-`M` Action Experts (`M=50`) can even regress.
   - On 20 SMs, even `M=30, N=2048` saturates all 20 SMs without Split-K, so low-precision GEMMs run at full wave efficiency.
2. **Bandwidth Amplification**:
   - At ~273 GB/s (~3.5× lower bandwidth than 960 GB/s GDDR6), small/medium-`M` layers sit deeply in the **memory-bandwidth-bound** regime. Cutting weight bytes by 2× (FP8/MXFP8) or 4× (NVFP4) directly cuts GEMM latency by ~1.8×–3.0×.
3. **Amdahl Ceiling Check**:
   - Always compute `GEMM_share = GEMM_ms / total_ms` on `lossless-bf16`.
   - If `GEMM_share >= 75%` (e.g. Vision+VLM+DiT policies), full-scope 4-bit quantization achieves `> 2.0× vsLossless` on edge Blackwell.
   - If `GEMM_share <= 40%` (e.g. video DiT with heavy `147 ms` FlashAttention, or lightweight VLA where a 512×512 Conv/ViT vision backbone takes `~78%`), linear quantization is bounded by Amdahl's Law — report the true GEMM speedup alongside the end-to-end ceiling and focus next on Attention / Vision / Conv.

---

## 4. Verification & Evidence Checklist Before Merging

- [ ] **Operator GPU tests**: exact `torch.equal` on lossless fusions & packers; tight `atol/rtol` on low-precision fused producers; explicit tests for non-aligned dims (e.g. `4304`), `M=1`, multi-row, and strided views.
- [ ] **Model parity & rollback**: fixed-seed forward output checked against baseline; context exit leaves zero residual monkey-patches or buffers.
- [ ] **CPU CI isolation**: zero top-level `torch` imports in CPU tests; zero `optimizations/` imports inside `models/`; linter, formatter, `compileall`, and `git diff --check` clean.
- [ ] **Security & hygiene**: zero hardcoded local paths, host IPs, usernames, or credentials anywhere in code, tests, docs, or skills.
- [ ] **Evidence honesty**: explicitly tag timing-only synthetic runs (`random_init_timing_only`), record exact GPU name, SM capability, SM count, power/clock mode, PyTorch/CUDA/CUTLASS versions, and never claim closed-loop task accuracy without trained-checkpoint evaluation.
