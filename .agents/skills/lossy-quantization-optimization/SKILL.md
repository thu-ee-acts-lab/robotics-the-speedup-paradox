---
name: lossy-quantization-optimization
description: >-
  Project-agnostic lossy inference optimization playbook covering low-precision
  quantization (Ampere/Ada INT8/INT4 and Blackwell/Thor FP8/MXFP8/NVFP4 W4A4)
  plus attention, pruning, and step-reduction levers for LLM (prefill & decode),
  Diffusion/Flow/DiT (image & video), VLM, and VLA models. Use after lossless
  BF16 optimization is saturated to design unified 4-rule quantized fusions,
  handle non-aligned dimensions and Blackwell TMA/PTX/2D-tiled kernels, choose
  hardware-aware quantization scopes via Roofline/Amdahl analysis, and validate
  honest vsLossless speedups alongside numerical and task quality.
---

# Lossy Inference & Quantization Optimization Playbook

A portable, model-agnostic methodology for breaking past the BF16/FP16 hardware roofline on **LLMs (prefill & decode), Diffusion/Flow/DiT models, VLMs, and VLAs** across both **Ampere/Ada (`INT8`/`INT4`)** and **Blackwell/Thor (`FP8`/`MXFP8`/`NVFP4 W4A4`)** GPUs — without leaking activation-packing overhead, hidden copies, or unverified accuracy regressions.

> **Mandatory prerequisite**: Always establish and saturate a **`lossless`** BF16/FP16 anchor first (see `lossless-inference-optimization`). Every lossy benchmark MUST report **both** `vsOrig = original / candidate` and **`vsLossless = lossless / candidate`** so lossless CUDA Graph / fusion wins are never misattributed to quantization.

## Core Workflow (5 Phases)

```text
Phase 1: Feasibility & Amdahl / Roofline Diagnosis (On Lossless Anchor)
   │  Check GEMM_share, Attention_share, SM count, memory BW, and active M regime.
   ▼
Phase 2: Unified 4-Rule Low-Precision Fusion (One Contract Across INT & FP)
   │  Producer PreQuant + Fan-Out Reuse + Epilogue/Zero-Copy Padding + CUDA-Graph Safe.
   ▼
Phase 3: Cross-Architecture Kernel Engineering
   │  INT8/INT4 (Ampere/Ada) vs FP8/MXFP8/NVFP4 (Blackwell TMA swizzle, PTX, 2D tiling).
   ▼
Phase 4: Hardware-Aware Scope Tuning & Beyond-Linear Levers
   │  Tiered scopes for datacenter vs edge; FP8/sparse Attn or step reduction if non-GEMM bound.
   ▼
Phase 5: Strict Verification & Honest Quality Boundary
      Unfused-same-precision GPU parity -> deviation logging -> trained/task quality gate.
```

---

## Phase 1 — Feasibility & Amdahl Ceiling Check

Before writing a single quantization kernel, read the `lossless` operator-category profile:

1. **Compute the Amdahl ceiling for linear quantization**:
   - `GEMM_share = gemm_bf16_ms / total_ms`.
   - Even an infinitely fast GEMM cannot exceed `1 / (1 - GEMM_share)`.
   - If `GEMM_share >= 65%` (e.g., LLM decode/prefill, VLM/VLA, MLP-heavy DiT): linear low-precision quantization is the primary lever.
   - If `GEMM_share <= 40%` (e.g., long-sequence video DiT dominated by FlashAttention, or Conv-heavy vision backbone): linear quantization alone has a low end-to-end ceiling — report the true GEMM speedup separately and target **Attention / Conv / Denoising Steps** (see Phase 4).
2. **Identify the hardware regime** (`M` = active token/row count):
   - **LLM decode / small-batch policies (`M = 1–64`)**: Deeply memory-bandwidth-bound. Reducing weight bytes (2× for 8-bit, 4× for 4-bit) drives latency, *provided* CTA wave occupancy and activation-packing overhead don't eat the win.
   - **LLM prefill / image & video DiT (`M = 128–4096+`)**: Compute-bound or mixed. Single-pass block-scaled quantization (`MXFP8` / `NVFP4`) beats 2-pass per-tensor quantization by eliminating global `amax` reductions and HBM round-trips.

---

## Phase 2 — Unified 4-Rule Low-Precision Fusion

Keep Ampere/Ada (`INT8`/`INT4`) and Blackwell/Thor (`FP8 E4M3`/`MXFP8`/`NVFP4 W4A4`) behind **one consistent Python & PreQuant interface** while keeping binary formats, scales, and backend IDs strictly explicit (never call INT4 "FP4" or vice versa):

- **Rule 1 — GEMM-In (Producer Fusion)**:
  - Every `RMSNorm`, `LayerNorm`, `Residual+Norm`, `LayerNorm+AdaLN`, `Residual+LayerNorm+AdaLN`, SDPA `[B, H, S, D]` transpose/slice output, `GELU`/`Gated-GELU`, and `SwiGLU` directly feeding a quantized Linear MUST fuse into Quant/Pack with zero BF16 round-trip and zero `.contiguous()` copy on regularly strided views (`stride(-1) == 1`).
- **Rule 2 — Fan-Out (Sibling Reuse)**:
  - When multiple quantized Linears share the same input (`Q/K/V`, `Gate/Up`, parallel heads), either pack activations once (`PackedActivations` / `ActivationCache`) or concatenate same-precision sibling weights at load time *before* quantization.
- **Rule 3 — GEMM-Out (Epilogue & Alignment Padding)**:
  - Fuse scale dequantization + bias (plus biasless specialization) in the GEMM epilogue.
  - Transparently zero-pad non-aligned `K`/`N` dimensions (e.g., `4304 -> 4320` for 32-aligned NVFP4/MXFP8) at weight-pack time and inside masked Triton PreQuant lanes (`valid = idx < K`), slicing output back to `out_features` with **0 extra padding kernels**.
- **Rule 4 — Cross-Step Reuse & CUDA-Graph Safety**:
  - Keep all quantized PreQuant and GEMM paths 100% CUDA-Graph-capture-safe (zero `.item()`, zero dynamic Python shape branching, zero hidden host syncs).

---

## Phase 3 — Cross-Architecture Kernel Engineering

1. **Ampere / Ada (`SM80–89`, INT8 / INT4 W4A4)**:
   - Single-pass per-row dynamic activation quantization + per-output-channel weight scales (`INT32` acc → `BF16`, `K % 128 == 0`, `N % 8 == 0`).
   - Use fused producer kernels and check `Split-K` / CTA occupancy on high-SM GPUs when `M` is small.
2. **Blackwell / Thor (`SM100/110`, FP8 / MXFP8 / NVFP4 W4A4)**:
   - **Per-tensor `FP8` (`cutlass_e4m3`)**: Good for small/medium `M`, but 2-pass global `amax` + HBM round-trip saturates bandwidth at large `M` (`>= 128–1024`).
   - **Single-pass `MXFP8` (block-32 `ue8m0`) & `NVFP4` (block-16 `e2m1` + `ue4m3`)**: Zero cross-row global reduction, TMA 128×4 swizzled scale factors, and superior dynamic range.
   - **Hardware 1-cycle PTX**: Use `cvt.rn.satfinite.e2m1x2.f32` via `tl.inline_asm_elementwise` instead of software E2M1 threshold cascades.
   - **Zero register spill on wide MLPs (`K = 4096–16384`)**: Use 2D-tiled grids `(rows, cdiv(pad_k, TILE_K))` with `TILE_K = 256/512` and inline ALU activations (never 128 KB LUT gathers).
   - **Zero hidden copies/fills**: Flatten strided views with `.view(rows, k)` (never `.reshape()`), pass `stride(0)` into Triton kernels, and eliminate per-Linear `torch.zeros((1,))` `FillFunctor` launches.

See [Cross-Architecture Quantization Guide](./references/cross-arch-quantization.md) for exact interfaces, TMA 128×4 swizzle formulas, PTX snippets, alignment padding, and `sm_110a` toolchain notes.

---

## Phase 4 — Hardware-Aware Scope Tuning & Beyond-Linear Levers

Never assume one quantization scope or format wins on every GPU or architecture:

| Workload / Hardware Regime | Typical Bottleneck | Recommended Lossy Strategy |
| --- | --- | --- |
| Small `M` (`1–64`, LLM decode / small heads) on high-SM datacenter GPU (e.g. 142-SM) | Low CTA occupancy vs cuBLASLt Split-K; dynamic quant overhead offsets GEMM gain | Benchmark tiered scopes (`backbone` vs `backbone+head` vs `all`); consider weight-only W4A16/W8A16 for `M=1` decode if W8A8/W4A4 occupancy lags; keep tiny-`M` heads in BF16 if they regress |
| Small/medium `M` (`1–308`) on compact edge Blackwell (e.g. 20-SM, ~273 GB/s) | Strictly memory-BW bound; 20 SMs saturate easily | Quantize **all** linear stages; single-pass **NVFP4 (`W4A4`)** typically yields **2×+ `vsLossless`** |
| Large `M` (`>= 128`, LLM prefill / image & video DiT `M = 1024–4096`) on Blackwell | Per-tensor FP8 2-pass `amax` + HBM traffic eats GEMM gain | Prefer single-pass **MXFP8** or **NVFP4** with 2D-tiled `TILE_K = 256/512` |
| Attention-dominant (`Attention >= 40%`, long-context LLM / video DiT) | Linear quantization hits Amdahl wall | Apply **FP8 / INT8 Attention** (e.g. SageAttention / FP8 FlashAttention), KV-cache quantization (FP8/INT4 KV), sparse/windowed attention, or token pruning/merging |
| Multi-step Diffusion / Flow (`N >= 8–50` steps) or Conv-dominant VAE | Per-step cost scales linearly with `N`, or Conv3D dominates | Combine quantization with **step distillation** (consistency/rectified flow), cross-step feature caching (e.g. TeaCache/TaylorSeer), or quantized Conv / distilled VAE |

See [Roofline & Quantization Benchmark Protocol](./references/roofline-and-quant-benchmark.md) for quantized profiler buckets (`Other < 1%`), wave-occupancy math, and datacenter-vs-edge diagnostics.

---

## Phase 5 — Strict Verification & Honest Quality Boundary

Verify in exact order before claiming any lossy speedup:

1. **Operator GPU parity**: Compare every fused quantized kernel against its **unfused same-precision reference** (`torch.equal` for exact packers; tight `atol`/`rtol` for fused producers; test non-aligned dims like `4304`, `M=1`, multi-row, strided views, and NaN/Inf).
2. **Real backend & coverage proof**: Verify `quant_pack`, `gemm_fp4` / `gemm_fp8` / `gemm_int` actually execute in profiler output (no silent BF16 fallback, no fake quant, no enqueue-only timing), and confirm residual `BF16 GEMM` matches the declared scope.
3. **Deviation & quality separation**:
   - Explicitly separate `random_init_timing_only` latency benchmarks from **trained-checkpoint numerical error** (cosine similarity / max-abs / perplexity / FID-CLIP / action L1) and **end-to-end task quality**.
   - High-deviation candidates (e.g., naive W4A4 without calibration/smoothing) may still be timed for latency ceiling analysis, but MUST log exact deviation, scope coverage, and task metrics — never compute task-conditional speedup if task success drops to zero.
   - Retain slower or degraded candidates in experiment ledgers with root-cause diagnosis.
