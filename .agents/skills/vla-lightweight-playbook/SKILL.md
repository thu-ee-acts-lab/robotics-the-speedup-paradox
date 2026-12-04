---
name: vla-lightweight-playbook
description: >-
  Project-agnostic end-to-end lightweighting and inference optimization playbook
  for VLM, VLA, DiT, Diffusion/Flow policies, and 3D VAE pipelines across both
  Ampere/Ada (INT8/INT4) and Blackwell/Thor (FP8/MXFP8/NVFP4) GPUs. Use when
  profiling a new model, eliminating compute-unfriendly PyTorch patterns,
  squeezing lossless BF16 latency (layout, prefix pruning, fusion, CUDA Graphs),
  verifying whether a model has reached lossless optimization saturation,
  designing unified 4-rule quantized fusions, adapting FP8/MXFP8/NVFP4 kernels,
  or diagnosing why quantization speedups differ between datacenter and edge GPUs.
---

# VLA & Edge-Model Lightweighting Playbook

A portable, model-agnostic methodology for taking any multi-stage policy or multimodal architecture (Vision Encoder, 3D VAE, VLM/LLM, Action Expert, Diffusion/Flow DiT) from eager BF16 to fully fused lossless BF16 and cross-architecture low-precision (INT8/INT4 on Ampere/Ada; FP8/MXFP8/NVFP4 on Blackwell/Thor) without leaving blind spots or leaking hidden overhead.

## Core Workflow (6 Phases)

```text
Phase 0: Full-Pipeline Inventory & Zero-Checkpoint Harness
   │  Include EVERY stage required at inference (VAE/Vision/PatchMerger/LLM/DiT).
   ▼
Phase 1: 3-Protocol Baseline + Stage & Operator-Category Profiling
   │  Measure original / lossless / lossy; enforce profiler "Other < 1%".
   ▼
Phase 2: Zero-Blind-Spot Lossless Squeezing + Saturation Audit
   │  Layout (NDHWC) + prefix pruning + fusion + CUDA Graphs -> pass 5 Saturation Gates.
   ▼
Phase 3: Unified 4-Rule Low-Precision Fusion (INT8/INT4 & FP8/MXFP8/NVFP4)
   │  One shared Python/PreQuant contract; zero-copy strided views; alignment padding.
   ▼
Phase 4: Hardware-Aware Scope & Roofline Diagnosis
   │  Match quant scopes & formats to SM count, memory BW, M-sizes, and Amdahl ceiling.
   ▼
Phase 5: Strict Verification Ladder & Honest Delivery
      Bit-exact/tight GPU op tests -> model parity -> rollback -> CPU CI -> transparent ledger.
```

---

## Phase 0 — Full-Pipeline Inventory (Never Drop Sub-Networks)

1. **Audit every module executed on the inference critical path**:
   - Do not benchmark only the DiT/LLM while silently omitting Vision Encoders, 3D VAE Encoders, PatchMergers, state/action projectors, or multi-step denoising loops.
   - Explicitly separate inference-only stages from training/visualization-only stages (for example, action-only world-model policies require the **3D VAE Encoder** to encode observations, but may omit the **VAE Decoder** if video generation is unused).
2. **Build a zero-checkpoint synthetic timing harness** before touching kernels:
   - Instantiate the exact production architecture with random BF16 weights and production input shapes so any target GPU can be profiled immediately without downloading checkpoints, datasets, or simulators.
   - Tag every artifact explicitly as `weights: random_init_timing_only` so timing numbers are never conflated with trained-model accuracy or closed-loop task success.

---

## Phase 1 — Three-Protocol Baseline & Operator Breakdown

Always measure three explicit protocols in one run (same GPU, warmup excluded, `torch.cuda.Event` GPU time + synchronized wall clock):

1. **`original`**: Unmodified BF16 model, 0 optimizations.
2. **`lossless`**: Numerically equivalent BF16 optimizations only (fusions, caches, layout, CUDA Graph).
3. **`lossy`**: Low-precision quantization layered on top of **`lossless`**, reporting both **`vsOrig`** (`original / current`) and **`vsLossless`** (`lossless / current`).

Always collect **both** stage-level latency (e.g. `Vision` / `Language` / `DiT` or `VAE` / `DiT`) **and** operator-category kernel sums (`BF16 GEMM`, `INT/FP8/FP4 GEMM`, `Conv`, `Attention`, `Quant/Pack`, `Norm/RoPE`, `Elementwise`, `Copy/Mem`, `Other`).
- **Classifier rule**: If `Other > 1%` of kernel time, inspect `top_kernels` and fix bucket patterns (e.g. Blackwell cuBLASLt `nvjet_*` kernels) before making any optimization decision.

See [Benchmark & Profile Protocol](./references/benchmark-and-profile-protocol.md) for harness design, profiler buckets, and reporting conventions.

---

## Phase 2 — Exhaust Lossless Optimizations First

Eliminate every non-GEMM bottleneck before quantizing; otherwise quantization gains vanish behind copies, launches, and elementwise kernels:

1. **Exact redundancy & layout elimination** (especially 3D VAE / Conv3D / Vision):
   - Cache constant/invariant prefixes and truncate causally independent trailing frames using exact algebra (zero approximation on active outputs).
   - Keep 3D/2D conv paths end-to-end `channels_last_3d` (`NDHWC`) / `channels_last` with zero-copy spatial/temporal resampling and single-pass 2D-tiled `Norm + Activation` kernels.
2. **Eliminate compute-unfriendly PyTorch idioms** across Vision, LLM, and DiT:
   - Replace GQA `repeat_interleave` with native `F.scaled_dot_product_attention(..., enable_gqa=True)`.
   - Concatenate sibling weights at load time (`q/k/v_proj`, `gate/up_proj`) and trim dead branches (e.g. unused final-layer context Q projections).
   - Fuse `[split] + Q/K Norm + RoPE + transpose + [joint cat]` into a single Triton kernel writing SDPA-ready `[B, H, S, D]` tensors.
   - Hoist step-invariant computations out of Diffusion/Flow loops (timestep embeddings, AdaLN tables, static attention masks, cross-attention K/V caches).
3. **Capture steady-state stages in CUDA Graphs**:
   - Hoist host `.item()` calls and `torch.tensor(python_list, device="cuda")` out of capture regions.
   - Use per-stage CUDA Graphs when stage boundaries need independent timing or shape-isolated caching.

See [Anti-Patterns & Fusion Catalog](./references/anti-patterns-and-fusions.md) for the complete zero-blind-spot checklist.

### Lossless Saturation Gate (How to Confirm Zero Remaining Lossless Headroom)

Stop lossless optimization and move to quantization (or algorithmic changes) **only when all 5 quantitative & structural gates pass simultaneously** on the target GPU:

1. **Host/Dispatch Gate**: `wall_ms - gpu_ms < max(0.2 ms, 1% of gpu_ms)` AND steady-state compute runs inside **CUDA Graph** (zero CPU launch gaps or sync bubbles).
2. **Waste & Fusion Gate**: Profiler `Other < 1%`, `Copy/Mem < 2%`, every remaining `Norm/RoPE + Elementwise` boundary is **1-pass fused** (zero multi-pass HBM round-trips), and irreducible `Core = GEMM_BF16 + Conv + Attention` dominates (`>= 80–85%` on large models).
3. **Zero Structural Redundancy Gate**: Forward graph verified free of unpruned causal/trailing frames, recomputed constant inputs, unhoisted loop-invariant ops (timestep/AdaLN/mask/cross-KV), dead branches, and unmerged sibling linears (`Q/K/V`, `Gate/Up`). *(High GPU utilization on redundant frames/steps is a false saturation!)*
4. **Roofline & Backend Ceiling Gate**: `GEMM_BF16` hits native cuBLASLt/CUTLASS Tensor Cores near practical sustained bandwidth (~60–80% BW when memory-bound, or ~60–80% TFLOPS when compute-bound); `Conv` runs end-to-end `channels_last` cuDNN Tensor Cores; `Attention` runs Flash/cuDNN SDPA (`enable_gqa=True`, zero eager fallback).
5. **Amdahl Stop Rule**: Pure-waste upper bound `T / (T - (Copy + Other + HostGap)) < 1.03×` AND realistic remaining lossless ceiling `< 1.05×` → **lossless is formally saturated**; lock `lossless` as the anchor and target the dominant core bucket (Linear Quantization if `GEMM >= 65%`, FP8/sparse Attn if `Attention >= 40%`, step distillation/pruning if multi-step or `Conv`-bound).

See [Lossless Saturation Audit](./references/lossless-saturation-checklist.md) for exact formulas, roofline math, and "false vs true saturation" diagnostic examples.

---

## Phase 3 — Unified 4-Rule Low-Precision Fusion

Keep Ampere/Ada (`INT8`/`INT4`) and Blackwell/Thor (`FP8 E4M3`/`MXFP8`/`NVFP4 W4A4`) behind **one consistent Python & fusion contract** while keeping binary formats, scales, and backend IDs strictly explicit (never call INT4 "FP4" or vice versa):

- **Rule 1 (GEMM-In / Producer Fusion)**: Every `Norm`, `Residual+Norm`, `LayerNorm+AdaLN`, `Residual+LayerNorm+AdaLN`, SDPA `[B,H,S,D]` output, `GELU`/`Gated-GELU`, and `SwiGLU` immediately feeding a quantized Linear MUST fuse into Quant/Pack with zero redundant BF16 round-trip and zero `.contiguous()` copy on regularly strided slices.
- **Rule 2 (Fan-Out / Sibling Fusion)**: Share activation packing across siblings (`PackedActivations` / `ActivationCache`) or concatenate same-precision sibling weights at load time.
- **Rule 3 (GEMM-Out / Epilogue Fusion)**: Fuse scale dequantization and bias (plus biasless specialization) inside the CUTLASS epilogue; transparently zero-pad non-aligned `K`/`N` dimensions (e.g. `4304 -> 4320` for 32-aligned NVFP4/MXFP8) at pack time and slice outputs back.
- **Rule 4 (Cross-Step Reuse & Graphs)**: Keep all PreQuant allocations CUDA-Graph-capture-safe (no host syncs, no dynamic Python branching inside capture).

See [Cross-Architecture Quantization Guide](./references/cross-arch-quantization.md) for exact INT vs FP8/MXFP8/NVFP4 interfaces, TMA scale swizzles, Blackwell `cvt.rn.satfinite.e2m1x2.f32` PTX, 2D-tiled zero-spill kernels, and `sm_110a` toolchain notes.

---

## Phase 4 — Hardware-Aware Scope & Roofline Diagnosis

Never assume one quantization scope or format wins on every GPU. Diagnose using **SM count**, **memory bandwidth**, **active `M` (token/row count)**, and **non-quantizable Amdahl fraction**:

| Workload / Hardware Regime | Typical Bottleneck | Recommended Action |
| --- | --- | --- |
| Small `M` (`16–64`) on high-SM GPU (e.g. 142-SM Ada) | Low CTA occupancy vs cuBLASLt Split-K; dynamic quant overhead offsets GEMM gain | Benchmark tiered scopes (`vlm`, `vlm+obs`, `all` / `text` vs `text+expert`); keep tiny-`M` heads in BF16 if they regress |
| Small/medium `M` (`30–308`) on edge Blackwell (e.g. 20-SM Thor, ~273 GB/s) | Strictly memory-BW bound; 20 SMs saturate easily | Quantize **all** linear stages (including Action Expert/DiT); single-pass NVFP4 (`W4A4`) delivers 2×+ `vsLossless` |
| Large `M` (`>= 128`, e.g. video DiT `M=1764–2156`) on Blackwell | Per-tensor FP8 2-pass global `amax` + HBM round-trip eats GEMM gains | Switch FP8 to single-pass **MXFP8 (block-32 UE8M0)** or **NVFP4 (block-16)**; use 2D-tiled `BLOCK_K=256/512` to avoid register spills |
| Non-GEMM dominant (`Conv` / `Attention` / Vision > 60%) | Amdahl ceiling caps linear quantization gain | Report GEMM speedup vs end-to-end speedup honestly; attack Attention / Conv / Vision next |

---

## Phase 5 — Strict Verification Ladder & Stop Criteria

Verify in exact order before shipping or claiming any speedup:

1. **Operator GPU parity**: Compare every fused kernel against its unfused same-precision reference (`torch.equal` for lossless fusions and exact packers; explicit `atol`/`rtol` for low-precision; include non-aligned shapes like `4304`, `M=1`, multi-row, and NaN/Inf checks).
2. **Fixed-input model parity & rollback**: Verify complete-call output on fixed inputs/seed, and assert context-manager exit restores the original unmodified model cleanly.
3. **CPU CI & hygiene**: Keep CPU tests free of top-level `torch` imports (`pytest.importorskip("torch")`), keep `models/` free of `optimizations/` imports, keep all switches opt-in (default off), and run linter/formatter/syntax/contract checks.
4. **Honest evidence boundary**: Separate `random_init_timing_only` latency from trained-checkpoint numerical error and closed-loop task success rate; retain slower/failed candidates in experiment logs with root-cause diagnosis.
