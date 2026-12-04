---
name: lossy-quantization-optimization
description: >-
  Project-agnostic lossy inference systems optimization playbook covering
  low-precision quantization (Ampere/Ada INT8/INT4 and Blackwell/Thor
  FP8/MXFP8/NVFP4 W4A4), quality preservation (outlier profiling, SmoothQuant/
  AWQ/Hadamard rotation, sensitivity-guided mixed precision, PTQ-to-QAT/LoRA
  redlines), and orthogonal lossy levers (KV-cache quantization, visual token
  pruning, Diffusion step reduction & feature caching) for LLM, Diffusion/Flow/
  DiT, VLM, and VLA models. Use after lossless BF16 optimization is saturated
  to balance Speed + Quality across 4D Pareto constraints (Latency/P99, Quality,
  Peak Memory, Power/Thermal) with honest vsLossless speedups.
---

# Lossy Inference & Quantization Systems Playbook

A portable, model-agnostic methodology for breaking past the BF16/FP16 hardware roofline on **LLMs (prefill & decode), Diffusion/Flow/DiT models, VLMs, and VLAs** across **Ampere/Ada (`INT8`/`INT4`)** and **Blackwell/Thor (`FP8`/`MXFP8`/`NVFP4 W4A4`)** — engineering **both speed and quality preservation** inside a 4D Pareto envelope (`Latency/P99`, `Quality`, `Peak Memory`, `Power/Thermal`).

> **Mandatory prerequisite**: Always establish and saturate a **`lossless`** BF16/FP16 anchor first (see `lossless-inference-optimization`). Every lossy benchmark MUST report **both** `vsOrig = original / candidate` and **`vsLossless = lossless / candidate`** so lossless CUDA Graph / fusion wins are never misattributed to lossy optimization.

## Core Workflow (5 Phases)

```text
Phase 1: Feasibility, Amdahl Ceiling & 4D Pareto Target
   │  Check GEMM/Attn/Conv shares, active M, and target (Latency/P99, Quality, Mem, Thermal).
   ▼
Phase 2: Quality Preservation Ladder (Stop Naive 4-Bit Collapse)
   │  Outlier profiling -> SmoothQuant/AWQ/Hadamard -> Sensitivity mixed-precision -> PTQ/LoRA redline.
   ▼
Phase 3: Unified 4-Rule Low-Precision Fusion & Cross-Arch Kernels
   │  Producer PreQuant + Fan-Out + Epilogue/Zero-Copy Padding + CUDA-Graph Safe (INT & FP).
   ▼
Phase 4: Hardware-Aware Scope Tuning & Orthogonal Lossy Levers
   │  Datacenter vs Edge scopes; stack KV quant / token pruning / Diffusion step & feature cache.
   ▼
Phase 5: Strict Verification, Thermal Steady-State & Honest Pareto Ledger
      Unfused-same-precision GPU parity -> L2-flush check -> trained quality & thermal steady-state.
```

---

## Phase 1 — Feasibility, Amdahl Ceiling & 4D Pareto Target

Read the saturated `lossless` operator-category profile and define your **4D Pareto budget** before modifying precision:
- **Latency (`median` & `P99`)**, **Quality redline** (e.g. PPL / FID-CLIP / action success rate), **Peak Memory**, and **Power/Thermal steady-state** (on edge devices).
- **Amdahl ceiling for linear quantization**: `GEMM_share = gemm_bf16_ms / total_ms`; even infinite GEMM speed caps end-to-end gain at `1 / (1 - GEMM_share)`.
  - `GEMM_share >= 65%` → linear quantization is the primary lever.
  - `GEMM_share <= 40%` (Attention/Conv/step-dominant) → report GEMM speedup separately and lead with **orthogonal lossy levers** (Phase 4).
- **Hardware regime (`M` = active tokens/rows)**:
  - Small `M` (`1–64`, LLM decode / small heads): strictly memory-BW bound; watch CTA wave occupancy on high-SM GPUs.
  - Large `M` (`128–4096+`, LLM prefill / image & video DiT): compute/mixed bound; single-pass block-scaled `MXFP8`/`NVFP4` beats 2-pass per-tensor quantization.

---

## Phase 2 — Quality Preservation Ladder (Precision Engineering)

Never jump straight to naive uniform W4A4 and declare "4-bit doesn't work". Follow this 4-step escalation ladder:

1. **Outlier & Dynamic-Range Profiling**: Measure per-layer activation/weight kurtosis and channel-wise `max/std` on a small calibration set (`32–128` samples). Flag classic outlier layers early (LLM `down_proj`, DiT first/last blocks & time/patch embeddings, VLM/VLA action heads).
2. **Zero/Low-Overhead Equivalence Transforms**:
   - **SmoothQuant / AWQ**: Migrate activation outlier scale into weights offline (folded into preceding RMSNorm/LayerNorm or adjacent linear with **0 extra runtime kernels**).
   - **Hadamard / QuaRot Rotation**: Apply orthogonal Walsh-Hadamard rotation to spread activation outliers across channels (critical for `W4A4` INT4/NVFP4 stability).
3. **Sensitivity-Guided Mixed Precision**:
   - Rank layers by calibration SQNR / output L2 / task-loss sensitivity.
   - Keep the **top 5–10% most sensitive layers** (typically first/last layers, embeddings, action heads) in `BF16` or `FP8` while quantizing the remaining 90–95% to `4-bit` — usually recovering ~95% of lost quality for `< 5%` latency cost.
4. **Calibration → Recovery Redline**:
   - Compare dynamic per-row/block scaling vs static calibrated scales; if PTQ + smoothing + mixed precision still breaches the quality redline, escalate explicitly to lightweight **QAT / LoRA recovery** rather than shipping broken accuracy.

See [Quality Preservation & Orthogonal Lossy Levers](./references/quality-and-orthogonal-levers.md).

---

## Phase 3 — Unified 4-Rule Low-Precision Fusion & Cross-Arch Kernels

Keep Ampere/Ada (`INT8`/`INT4`) and Blackwell/Thor (`FP8 E4M3`/`MXFP8`/`NVFP4 W4A4`) behind **one consistent Python & PreQuant interface** while keeping numeric formats, scales, and backend IDs strictly explicit (never call INT4 "FP4"):

- **Rule 1 (GEMM-In / Producer Fusion)**: Fuse `RMSNorm`, `LayerNorm`, `Residual+Norm`, `LayerNorm+AdaLN`, `Residual+Norm+AdaLN`, SDPA `[B, H, S, D]` transpose/slice, `GELU`/`Gated-GELU`, and `SwiGLU` directly into Quant/Pack with zero BF16 round-trip and zero `.contiguous()`/`.reshape()` copy on strided views (`.view(rows, k)` + `stride(0)`).
- **Rule 2 (Fan-Out / Sibling Reuse)**: Pack shared activations once (`PackedActivations`) or concatenate same-precision sibling weights (`Q/K/V`, `Gate/Up`) before quantization.
- **Rule 3 (GEMM-Out / Epilogue & Zero-Copy Alignment Padding)**: Fuse scale dequant + bias in GEMM epilogue; transparently zero-pad non-aligned `K`/`N` (e.g. `4304 -> 4320` for 32-aligned NVFP4/MXFP8) at pack time and in masked Triton lanes (`valid = idx < K`), slicing output back with **0 extra padding kernels**.
- **Rule 4 (CUDA-Graph Safety)**: Zero `.item()`, zero host syncs, zero per-Linear `FillFunctor` `torch.zeros((1,))` storms inside capture.
- **Blackwell/Thor Kernel Essentials**: TMA 128×4 swizzled scales, native 1-cycle hardware PTX `cvt.rn.satfinite.e2m1x2.f32`, 2D-tiled `TILE_K = 256/512` (zero register spilling on wide MLPs `K = 4096–16384`), single-pass `MXFP8` at large `M`, and `TRITON_PTXAS_BLACKWELL_PATH` for `sm_110a`.

See [Cross-Architecture Quantization Guide](./references/cross-arch-quantization.md).

---

## Phase 4 — Hardware-Aware Scope Tuning & Orthogonal Lossy Levers

| Workload / Hardware Regime | Typical Bottleneck | Recommended Lossy Strategy |
| --- | --- | --- |
| Small `M` (`1–64`, LLM decode / small heads) on high-SM datacenter GPU (e.g. 142-SM) | Low CTA occupancy vs cuBLASLt Split-K | Benchmark tiered scopes; consider weight-only W4A16/W8A16 for `M=1` decode; keep tiny-`M` heads in BF16 if they regress |
| Small/medium `M` (`1–308`) on compact edge Blackwell (e.g. 20-SM, ~273 GB/s) | Strictly memory-BW bound; 20 SMs saturate easily | Quantize **all** non-sensitive linear stages; single-pass **NVFP4 (`W4A4`)** delivers **2×+ `vsLossless`** |
| Large `M` (`>= 128`, LLM prefill / image & video DiT) on Blackwell | Per-tensor FP8 2-pass `amax` + HBM round-trip | Prefer single-pass **MXFP8** or **NVFP4** with 2D-tiled `TILE_K = 256/512` |
| Attention-dominant (`Attention >= 40%`, long-context LLM / video DiT) | Linear quantization hits Amdahl wall | Stack **FP8/INT8 Attention** (SageAttention / FP8 FlashAttn) + **KV-cache quantization** (FP8/INT4 KV) or sparse/eviction attention |
| Multi-step Diffusion / Flow (`N >= 8–50`) or VLM visual-token heavy | Linear cost scales with `N` steps or visual token count | Stack **step reduction** (rectified flow/consistency distillation) + **cross-step feature caching** (TeaCache/TaylorSeer) + **CFG pruning** / **visual token pruning** *orthogonally* with quantization |

See [Roofline & Quantization Benchmark Protocol](./references/roofline-and-quant-benchmark.md).

---

## Phase 5 — Strict Verification, Thermal Steady-State & Honest Pareto Ledger

1. **Operator GPU parity**: Compare every fused quantized kernel against its **unfused same-precision reference** (`torch.equal` on exact packers; tight `atol`/`rtol` on fused producers; test non-aligned dims like `4304`, `M=1`, multi-row, strided views, NaN/Inf; flush L2 on isolated kernel microbenchmarks).
2. **Real backend proof**: Verify `quant_pack` and `gemm_fp4`/`gemm_fp8`/`gemm_int` in profiler output with `Other < 1%` (no silent BF16 fallback, no fake quant, no enqueue-only timing).
3. **4D Pareto & Thermal Steady-State honesty**:
   - Separate `random_init_timing_only` latency from trained-checkpoint numerical error and end-to-end task quality; never compute success-conditioned speedup when task success is zero.
   - Report `median` + `P99` + `Peak Memory` + (on edge) **3–5 min thermal steady-state** latency; preserve slower or accuracy-failed candidates in the experiment ledger with root-cause diagnosis.
