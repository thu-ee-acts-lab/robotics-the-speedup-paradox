# Lossless Profiling & Zero-Checkpoint Harness Protocol

Use this protocol to establish a clean, reproducible `original` vs `lossless` benchmark before touching any low-precision quantization.

---

## 1. Zero-Checkpoint Synthetic Timing Harness

Every model family should expose a self-contained synthetic benchmark runner with:
- **Inputs**: Random BF16 weights + exact production-shape synthetic inputs (`weights: random_init_timing_only`), zero checkpoint downloads, zero simulator/tokenizer dependency.
- **Timing discipline**:
  - `warmup >= 3`, `repeats >= 10` (report median; optionally p90/min/max).
  - Record **both** `torch.cuda.Event(enable_timing=True)` pure GPU duration and synchronized host wall clock (`torch.cuda.synchronize()` before start and after end).
  - For multi-stage pipelines (e.g. `Vision` / `Language` / `Action DiT` or `3D VAE` / `DiT`), record inter-stage CUDA events so every optimization's impact is visible per stage.
- **Direct lossless anchor**:
  - `vsOrig = original_gpu_ms / lossless_gpu_ms`
  - Record exact GPU name, SM capability, SM count, power/clock mode (e.g. `jetson_clocks` on edge devices), PyTorch, and CUDA versions.

---

## 2. Lossless Operator-Category Profiler Classification

Run `torch.profiler.profile(activities=[ProfilerActivity.CUDA])` on one steady-state iteration (after warmup) and bucket self-CUDA kernel time into mutually exclusive categories:

| Bucket | Example Kernel Patterns |
| --- | --- |
| `attention` | `fmha`, `flash_attn`, `flash_fwd`, `efficient_attention`, `cudnn_sdpa` |
| `conv` | `xmma_fprop`, `implicit_convolve`, `cudnn`, `conv3d`, `conv2d` |
| `gemm_bf16` | `nvjet` *(Blackwell cuBLASLt!)*, `gemm`, `gemv`, `cutlass`, `cublas`, `splitk`, `s16816`, `hmma` |
| `norm_rope` | `layer_norm`, `rms_norm`, `_rope`, `rotary`, `qk_norm`, `_vae_norm`, `_qkv_rope`, `_joint_qkv` |
| `copy_mem` | `memcpy`, `memset`, `catarray`, `copy_kernel`, `nhwc_to_nchw`, `nchw_to_nhwc`, `index_select` |
| `elementwise` | `elementwise`, `modulate`, `residual`, `gelu`, `silu`, `swiglu`, `softmax`, `fill` |
| `other` | Everything else — **must be `< 1%` of total kernel time** on optimized runs; if higher, inspect `top_kernels` immediately! |

> **Why `Other < 1%` is non-negotiable**: On new GPU generations (e.g. Blackwell `SM100/110`), cuBLASLt / cuDNN kernel symbol names change (e.g., `nvjet_*`). Leaving unclassified kernels in `Other` completely invalidates both bottleneck diagnosis and the Lossless Saturation Audit.

---

## 3. Lossless Verification Checklist

- [ ] **Operator GPU parity**: `torch.equal` on lossless fusions whose arithmetic/rounding order matches the reference; explicit tight BF16 tolerance on load-time merged GEMMs; test `M=1`, multi-row, and strided views.
- [ ] **Model parity & rollback**: Fixed-seed forward output checked against `original`; context exit leaves zero residual monkey-patches, hooks, or cached buffers.
- [ ] **Independent opt-in switches**: Every lossless optimization has its own flag (default off) so regressions can be isolated in one run.
- [ ] **CPU CI & portability**: Zero top-level `torch` imports in CPU tests; zero optimization imports inside model definitions; linter, formatter, and syntax checks clean.
- [ ] **Evidence honesty**: Explicitly tag timing-only runs (`random_init_timing_only`); never claim closed-loop task accuracy without trained-checkpoint evaluation.
