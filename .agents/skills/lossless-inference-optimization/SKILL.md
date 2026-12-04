---
name: lossless-inference-optimization
description: >-
  Project-agnostic lossless BF16/FP16 inference optimization playbook for LLM
  (prefill & decode), Diffusion/Flow/DiT (image & video), VLM, VLA, and 2D/3D
  VAE pipelines. Use when profiling any PyTorch model from scratch, building a
  zero-checkpoint synthetic timing harness, eliminating compute-unfriendly
  patterns (KV-cache cat copies, NCDHW layout thrashing, GQA repeat_interleave,
  strided copies, redundant prefix/step compute), writing single-pass BF16
  Triton fusions, capturing CUDA Graphs, or running the 5-Gate Lossless
  Saturation Audit to confirm zero remaining lossless headroom before moving to
  lossy optimization.
---

# Lossless Inference Optimization Playbook (BF16 / FP16)

A portable, model-agnostic methodology for taking any neural inference pipeline (**LLM prefill/decode, Diffusion/Flow/DiT image & video generators, Vision/3D VAE, VLM, or VLA**) from unmodified eager BF16/FP16 to a **provably lossless-saturated** baseline — eliminating every launch bubble, layout copy, redundant computation, and unfused memory pass before touching lossy optimization.

> **Scope boundary**: This skill covers **strictly lossless** optimizations (mathematically equivalent / standard BF16 rounding). Once a model passes the **5-Gate Lossless Saturation Audit** below, freeze `lossless` as your permanent benchmark anchor and hand off to **`lossy-quantization-optimization`** (or algorithmic/architectural changes).

## Core Workflow (4 Phases)

```text
Phase 0: Full-Pipeline Inventory & Zero-Checkpoint Harness
   │  Include EVERY inference-critical stage (VAE/Vision/PatchMerger/LLM/DiT).
   ▼
Phase 1: Baseline Timing + Stage & Operator-Category Profiling
   │  Measure original vs lossless; enforce profiler "Other < 1%".
   ▼
Phase 2: Zero-Blind-Spot Lossless Squeezing
   │  Exact prefix pruning + NDHWC layout + GQA/RoPE/SwiGLU/Norm fusion + CUDA Graphs.
   ▼
Phase 3: 5-Gate Lossless Saturation Audit & Verification Ladder
      Prove remaining lossless headroom < 5% -> verify bit-exact/tight parity -> freeze anchor.
```

---

## Phase 0 — Full-Pipeline Inventory (Never Drop Sub-Networks)

1. **Audit every module on the inference critical path**:
   - Never optimize or benchmark only the main Transformer/DiT while silently dropping Vision Encoders, 2D/3D VAE Encoders/Decoders, text encoders, PatchMergers, or multi-step denoising/autoregressive decode loops.
   - Explicitly separate inference-required stages from training/optional stages (e.g., LLM prefill vs per-token decode; image/video Diffusion text encoder + N-step DiT + VAE decoder; action-only world-model policies needing VAE encoder but not decoder).
2. **Build a zero-checkpoint synthetic timing harness first**:
   - Instantiate the exact production architecture with random BF16 weights and production input shapes so any target GPU can be profiled immediately without checkpoints, datasets, or simulators.
   - Tag artifacts explicitly as `weights: random_init_timing_only` so latency benchmarks are never conflated with trained accuracy or closed-loop task success.

---

## Phase 1 — Baseline Timing & Operator-Category Profiling

Measure **`original`** (unmodified BF16, 0 optimizations) and **`lossless`** (numerically equivalent BF16 optimizations only) on the exact same GPU:

- Record `warmup >= 3`, `repeats >= 10` (median), capturing **both** `torch.cuda.Event` pure GPU duration and synchronized host wall clock, plus inter-stage CUDA events.
- Run `torch.profiler` on one steady-state iteration and bucket self-CUDA kernel time into:
  `BF16 GEMM`, `Conv`, `Attention`, `Norm/RoPE`, `Elementwise`, `Copy/Mem`, `Other`.
- **Hard classifier rule**: If `Other > 1%` of total kernel time, inspect `top_kernels` and fix missing regexes (such as Blackwell cuBLASLt `nvjet_*` GEMM kernels) before making any optimization decision.

See [Profiling & Harness Protocol](./references/profiling-and-harness.md) for harness structure and kernel classification patterns.

---

## Phase 2 — Zero-Blind-Spot Lossless Squeezing

Eliminate bottlenecks in order of largest end-to-end impact:

1. **Structural & Algebraic Redundancy Elimination** (often the single largest lossless win):
   - **Exact causal prefix truncation & invariant caching**: Cache constant placeholder frames (e.g., black padding frames) once and encode only the exact active causal prefix required by downstream conditioning latents.
   - **KV-cache & loop-invariant hoisting**: Use preallocated static/paged KV caches for LLM decode (never `torch.cat` KV tensors per token); precompute timestep embeddings, AdaLN modulation tables, static masks, and text/cross-attention K/V once outside multi-step Diffusion/Flow loops.
   - **Dead-branch pruning**: Trim discarded projections (e.g., final-layer `context_pre_only` Q projection).
2. **Layout & Native Attention Fixes**:
   - Keep 3D/2D Conv pipelines end-to-end **`channels_last_3d` (`NDHWC`) / `channels_last` (`NHWC`)** with zero-copy spatial/temporal resampling and single-pass 2D-tiled `Norm + Activation` kernels.
   - Replace GQA `repeat_interleave` with native **`F.scaled_dot_product_attention(..., enable_gqa=True)`**.
   - Concatenate same-input sibling projections at load time (`q/k/v_proj`, `gate/up_proj`) where merged GEMMs improve occupancy/bandwidth.
3. **Single-Pass BF16 Operator Fusions**:
   - Fuse `[split] + Q/K Norm + RoPE + transpose + [joint cat]` into one Triton kernel writing SDPA-ready `[B, H, S, D]` tensors directly (eliminating `torch.cat` joint QKV `catarray` copies).
   - Fuse `Residual + Norm`, `Residual + LayerNorm + AdaLN Modulation`, and `SwiGLU` into single-pass Triton kernels.
   - Eliminate hidden copy traps: avoid `.contiguous()` or `.reshape()` on regularly strided views (`stride(-1) == 1`); use `.view(rows, k)` + strided Triton kernels.
4. **CUDA Graph Capture**:
   - Hoist host `.item()` calls and `torch.tensor(python_list, device="cuda")` out of hot paths.
   - Capture steady-state stages in per-stage or end-to-end CUDA Graphs to collapse CPU dispatch overhead and inter-kernel GPU idle bubbles.

See [Lossless Anti-Patterns & Fusion Catalog](./references/anti-patterns-and-fusions.md) for the full architecture checklist.

---

## Phase 3 — 5-Gate Lossless Saturation Audit (When to Stop)

Stop lossless optimization and transition to lossy optimization **only when ALL 5 quantitative & structural gates pass simultaneously** on the target GPU:

1. **Host/Dispatch Gate**: `wall_ms - gpu_ms < max(0.2 ms, 1% of gpu_ms)` AND steady-state compute runs inside **CUDA Graph**.
2. **Waste & 1-Pass Fusion Gate**: `Other < 1%`, `Copy/Mem < 2%`, every remaining `Norm/RoPE + Elementwise` boundary is **1-pass fused**, and irreducible `Core = GEMM_BF16 + Conv + Attention` dominates (`>= 80–85%` on large models).
3. **Zero Structural Redundancy Gate**: Forward graph verified free of unpruned causal/trailing frames, recomputed constant inputs, unhoisted loop-invariant ops, dead branches, and unmerged sibling linears. *(High GPU utilization on redundant frames/steps is a false saturation!)*
4. **Roofline & Backend Ceiling Gate**: `GEMM_BF16` hits native cuBLASLt/CUTLASS Tensor Cores near sustained practical bandwidth (~60–80% BW when memory-bound) or compute (~60–80% TFLOPS when compute-bound); `Conv` runs end-to-end `channels_last` cuDNN Tensor Cores; `Attention` runs Flash/cuDNN SDPA (`enable_gqa=True`).
5. **Amdahl Stop Rule**: Pure-waste upper bound `T / (T - (Copy + Other + HostGap)) < 1.03×` AND realistic remaining lossless ceiling `< 1.05×` → **lossless is formally saturated**. Freeze `lossless` as your permanent benchmark anchor and hand off based on the dominant core bucket (`GEMM >= 65%` → **`lossy-quantization-optimization`**; `Attention >= 40%` → FP8/sparse attention or KV compression; `Conv`/multi-step → pruning or step distillation).

See [Lossless Saturation Audit](./references/lossless-saturation-checklist.md) for exact formulas, roofline math, and "false vs true saturation" diagnostic examples.

---

## Phase 4 — Lossless Verification Ladder

Verify in exact order before freezing the `lossless` anchor:

1. **Operator GPU parity**: Compare every fused lossless kernel against its unfused BF16 reference (`torch.equal` for layout-preserving/exact-rounding fusions; explicit tight tolerance when GEMM reduction order changes after weight merging).
2. **Fixed-input model parity & rollback**: Verify complete-call output on fixed inputs/seed, and assert context-manager exit restores the original unmodified model cleanly.
3. **Hygiene & opt-in switches**: Keep every optimization switch independent and default-off, keep model definitions decoupled from optimization adapters, keep CPU tests free of top-level `torch` imports, and keep all timing-only synthetic numbers honestly labeled.
