---
name: lossless-inference-optimization
description: >-
  Project-agnostic lossless BF16/FP16 inference systems optimization playbook
  for LLM (prefill & decode), Diffusion/Flow/DiT (image & video), VLM, VLA, and
  2D/3D VAE pipelines. Use when profiling any PyTorch pipeline end-to-end
  (including Host/I/O waterfall, TTFT/TPOT, P99 tail latency, peak memory),
  evaluating compiler-first baselines (torch.compile/TRT), eliminating
  compute-unfriendly patterns (KV-cache cat copies, NCDHW layout thrashing, GQA
  repeat_interleave, strided copies, allocator churn, redundant prefix/step
  compute), capturing shape-bucketed CUDA Graphs, or running the 5-Gate
  Lossless Saturation Audit (with calibrated roofline & ptxas/ncu checks)
  before moving to lossy optimization.
---

# Lossless Inference Systems Optimization Playbook (BF16 / FP16)

A portable, model-agnostic systems methodology for taking any inference pipeline (**LLM prefill/decode, Diffusion/Flow/DiT image & video generators, Vision/3D VAE, VLM, or VLA**) from unmodified eager BF16/FP16 to a **provably lossless-saturated** baseline — covering Host/I/O overlap, memory/tail-latency governance, compiler baselines, GPU fusions, and hardware-calibrated saturation checks before touching lossy optimization.

> **Scope boundary**: This skill covers **strictly lossless** optimizations (mathematically equivalent outputs / standard BF16 rounding, including distribution-preserving speculative decoding). Once a pipeline passes the **5-Gate Lossless Saturation Audit**, freeze `lossless` as your permanent anchor and hand off to **`lossy-quantization-optimization`**.

## Core Workflow (4 Phases)

```text
Phase 0: Full-Pipeline Wall-Clock Waterfall & Compiler-First Probe
   │  Account for Host/I/O + EVERY GPU stage; benchmark compiler baseline first.
   ▼
Phase 1: Workload-Aware Baseline & Operator Profiling (Other < 1%)
   │  Measure median + P95/P99 + Peak Mem (+ TTFT/TPOT for LLM); enforce Other < 1%.
   ▼
Phase 2: Zero-Blind-Spot Lossless Squeezing (System -> Graph -> Kernel)
   │  Host/I/O overlap + dynamic-shape memory + redundancy pruning + 1-pass fusions + CUDA Graphs.
   ▼
Phase 3: 5-Gate Lossless Saturation Audit & Verification Ladder
      Calibrated Roofline + ptxas/ncu + Amdahl stop rule (< 5%) -> parity -> freeze anchor.
```

---

## Phase 0 — End-to-End Wall-Clock Waterfall & Compiler-First Probe

1. **Map the complete wall-clock waterfall before touching GPU kernels**:
   - Measure **every stage from input arrival to final output**: CPU preprocessing (image decode/resize/normalize, tokenizer), H2D transfer, every GPU model stage (Vision / 2D-3D VAE / Text Encoder / LLM / DiT / Action Head), D2H transfer, and CPU postprocessing.
   - Confirm what fraction of total wall time is actually GPU compute vs Host/I/O; never spend a week optimizing a GPU block that is only 40% of request latency.
2. **Build a zero-checkpoint synthetic timing harness**:
   - Instantiate the exact production architecture with random BF16 weights and production input shapes (`weights: random_init_timing_only`) so target GPUs can be profiled immediately without checkpoints or simulators.
3. **Run a Compiler-First Probe before hand-writing kernels**:
   - Test `torch.compile` (e.g. `mode="reduce-overhead"` or `max-autotune-no-cudagraphs`) or TensorRT/ONNX-RT on unmodified submodules first.
   - Hand-write Triton/CUDA only where compilers leave proven headroom (custom cross-block fusions, non-standard layout preservation, hardware-specific PTX/TMA, or dynamic graph breaks).

---

## Phase 1 — Workload-Aware Baseline & Operator Profiling

Measure **`original`** vs **`lossless`** on the exact same GPU and locked clock/power state:

- **Metrics by workload**:
  - Always capture **median + P95/P99** (`torch.cuda.Event` GPU time + synchronized wall clock), **peak GPU memory**, and **inter-stage events**.
  - **LLM**: split **TTFT** (prefill, compute-bound) vs **TPOT / ITL** (decode, bandwidth-bound).
  - **Edge / Real-Time**: distinguish short-burst latency from **thermal steady-state** latency (3–5 min continuous load).
- **Operator-Category Profiler (`Other < 1%` rule)**:
  - Bucket steady-state self-CUDA time into `BF16 GEMM`, `Conv`, `Attention`, `Norm/RoPE`, `Elementwise`, `Copy/Mem`, `Other`.
  - If `Other > 1%`, inspect `top_kernels` and fix missing regexes (e.g. Blackwell cuBLASLt `nvjet_*`) before deciding anything.

See [Profiling & Harness Protocol](./references/profiling-and-harness.md) for harness design and kernel classification patterns.

---

## Phase 2 — Zero-Blind-Spot Lossless Squeezing (System → Graph → Kernel)

Attack bottlenecks top-down (largest end-to-end lever first):

1. **Host, I/O, Memory & Serving System Levers**:
   - Overlap CPU preprocessing + pinned-memory non-blocking H2D/D2H with GPU compute on separate CUDA streams; move image resize/normalize onto GPU when CPU-bound.
   - Eliminate **tail-latency spikes (P95/P99)**: preallocate static workspaces/KV caches, disable mid-request allocator churn (`cudaMalloc`/fragmentation) and Python GC pauses, and use **Shape Bucketing + shared CUDA Graph memory pools** for dynamic shapes.
   - Apply **serving/system lossless levers** when relevant: LLM Prefix Caching (shared system/vision KV), Continuous Batching / Chunked Prefill, distribution-exact **Speculative Decoding**, and Multi-GPU TP/SP **communication-computation overlap**.
   - See [System, Memory & Serving Playbook](./references/system-memory-and-serving.md).
2. **Structural & Algebraic Redundancy Elimination**:
   - **Exact causal prefix truncation & invariant caching**: cache constant inputs (padding frames, static prompts/masks) and skip causally unreachable frames/tokens.
   - **KV-cache & loop-invariant hoisting**: preallocate static/paged KV caches (never `torch.cat` per token); hoist timestep embeddings, AdaLN tables, static masks, and cross-attention K/V outside multi-step Diffusion/Flow loops.
   - **Dead-branch pruning**: trim unused projections (e.g. final-layer `context_pre_only` Q projection, unused decoder heads).
3. **Layout, Native Attention & Single-Pass BF16 Fusions**:
   - Keep Conv2D/3D paths end-to-end `channels_last` (`NHWC`) / `channels_last_3d` (`NDHWC`) with zero-copy resampling and 1-pass `Norm + Activation`.
   - Use native `F.scaled_dot_product_attention(..., enable_gqa=True)` (zero `repeat_interleave`).
   - Concatenate sibling weights at load time (`q/k/v`, `gate/up`); fuse `split + QK-Norm + RoPE + transpose + [joint cat]`, `Residual + Norm [+ Modulation]`, and `SwiGLU`; eliminate `.contiguous()` / `.reshape()` on strided views (`.view()` + strided Triton kernels).
4. **CUDA Graph Capture**:
   - Hoist `.item()` and host-list `torch.tensor(..., device="cuda")` out of hot paths; capture steady-state stages (or bucketed shapes) in CUDA Graphs.
   - See [Lossless Anti-Patterns & Fusion Catalog](./references/anti-patterns-and-fusions.md).

---

## Phase 3 — 5-Gate Lossless Saturation Audit (When to Stop)

Stop lossless optimization and move to lossy optimization **only when ALL 5 quantitative & structural gates pass simultaneously**:

1. **Host, I/O & Tail-Latency Gate**: Host/I/O waterfall accounted for; `wall_ms - gpu_ms < max(0.2 ms, 1% of gpu_ms)`; steady-state runs inside **CUDA Graph**; P99 has zero allocator/GC/sync spikes.
2. **Waste & 1-Pass Fusion Gate**: `Other < 1%`, `Copy/Mem < 2%`, remaining `Norm/RoPE + Elementwise` boundaries are **1-pass fused**, and irreducible `Core = GEMM_BF16 + Conv + Attention` dominates (`>= 80–85%` on large models).
3. **Zero Structural Redundancy Gate**: Forward graph verified free of unpruned causal/trailing frames, recomputed constant inputs, unhoisted loop-invariant ops, dead branches, and unmerged sibling linears. *(High GPU utilization on redundant work is a false saturation!)*
4. **Calibrated Roofline & Hardware-Counter Gate**: Measure **practical sustained BW & BF16 TFLOPS** via microbenchmark on the target GPU (never use datasheet peaks!); verify `GEMM_BF16` / `Conv` / `Attention` hit native Tensor Core backends near ~60–80% practical roofline, and check hot hand-written kernels with `ptxas --verbose` (no severe register spill) and `ncu` (DRAM/SM/stalls) + L2-flushed microbenchmarks.
5. **Amdahl Stop Rule**: Pure-waste upper bound `T / (T - (Copy + Other + HostGap)) < 1.03×` AND realistic remaining lossless ceiling `< 1.05×` → **lossless is formally saturated**. Freeze `lossless` as your permanent anchor and hand off based on the dominant core bucket (`GEMM >= 65%` → **`lossy-quantization-optimization`**).

See [Lossless Saturation Audit](./references/lossless-saturation-checklist.md) for exact formulas, roofline calibration, and "false vs true saturation" examples.

---

## Phase 4 — Lossless Verification Ladder

1. **Operator GPU parity**: `torch.equal` on exact-rounding lossless fusions; tight BF16 tolerance on merged GEMMs; test `M=1`, multi-row, non-aligned shapes, and strided views.
2. **Fixed-input model parity & rollback**: Verify end-to-end output on fixed seed/inputs and assert context-manager exit restores the unmodified model cleanly.
3. **Hygiene & honest boundaries**: Keep every switch independent and default-off, keep model definitions decoupled from optimizations, keep CPU tests `torch`-free, and separate `random_init_timing_only` latency from trained accuracy.
