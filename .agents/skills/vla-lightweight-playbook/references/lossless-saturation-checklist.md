# Lossless Saturation Audit: How to Prove a Model Has No Remaining Lossless Headroom

Before investing days squeezing another 1% out of BF16/FP16 — or prematurely jumping to lossy quantization while leaving 2× of free lossless speedup on the table — run this **5-Gate Lossless Saturation Audit**.

A model is **formally lossless-saturated** on a target GPU **if and only if ALL 5 gates pass simultaneously** with profiler evidence.

---

## Quick Decision Summary (The 5 Gates)

| Gate | What It Proves | Quantitative Pass Condition | If Failed → Do This First |
| --- | --- | --- | --- |
| **1. Host & Dispatch** | Zero Python/CPU launch or sync bubbles | `wall_ms - gpu_ms < max(0.2 ms, 1% of gpu_ms)` AND steady-state runs inside **CUDA Graph** | Remove `.item()` / H2D syncs; capture per-stage or end-to-end CUDA Graphs |
| **2. Waste & Composition** | No hidden copies, layout thrashing, or multi-pass elementwise chains | `Other < 1%`, `Copy/Mem < 2%`, remaining `Norm/RoPE + Elem` are **1-pass fused**, `Core (GEMM+Conv+Attn) >= 80–85%` | Fix profiler buckets first (`Other < 1%`), then eliminate `Copy/Mem` & fuse multi-pass chains |
| **3. Structural Redundancy** | Zero mathematically unnecessary compute | Exact causal/prefix pruning, constant caching, loop-invariant hoisting, dead-branch removal, sibling weight packing all verified | Audit forward graph — high GPU utilization on redundant frames/steps is a **false saturation**! |
| **4. Roofline & Backend** | Core ops already hit native Tensor Cores near hardware peak | GEMM hits cuBLASLt/CUTLASS Tensor Cores (~60–80% sustained BW or TFLOPS); Conv is end-to-end `channels_last` cuDNN TC; Attn is Flash/cuDNN SDPA (native GQA) | Fix layout (`NDHWC`/`NHWC`), enable Flash/cuDNN SDPA (`enable_gqa=True`), merge tiny sibling GEMMs |
| **5. Amdahl Stop Rule** | Remaining optimizable fraction cannot move end-to-end latency | `MaxWasteGain = T / (T - T_waste) < 1.03×` AND `MaxRealisticLosslessGain < 1.05×` | **STOP lossless work** → move to low-precision quantization or algorithmic changes |

---

## Detailed Gate-by-Gate Audit Protocol

### Gate 1 — Host / Dispatch / Sync Overhead Eliminated

Measure `wall_median_ms` (synchronized host wall clock) and `gpu_median_ms` (`torch.cuda.Event`) over `>= 10` post-warmup iterations:

```text
host_gap_ms  = wall_median_ms - gpu_median_ms
host_gap_pct = host_gap_ms / gpu_median_ms
```

- **Pass**: `host_gap_ms < 0.2 ms` (or `host_gap_pct < 1%`), **and** steady-state compute stages execute inside captured CUDA Graphs.
- **Hidden trap**: Even when `wall_ms ≈ gpu_ms`, eager execution can still leave **microsecond idle bubbles between kernels inside GPU time** (making `gpu_ms` artificially inflated on small-batch or multi-step denoising loops). Always confirm CUDA Graph replay vs eager delta has been captured.

---

### Gate 2 — Profile Composition & Zero-Waste Gate

Run `torch.profiler` on one steady-state iteration and bucket self-CUDA kernel time (see [Benchmark & Profile Protocol](./benchmark-and-profile-protocol.md)):

1. **Visibility check (`Other < 1%`)**:
   - Never declare saturation while `Other >= 1%`. Unclassified kernels frequently hide unoptimized indexing, layout copies, or fallback GEMMs.
2. **Pure waste check (`Copy/Mem < 2%`)**:
   - Any `Copy/Mem >= 2%` almost always signals fixable lossless waste: `nhwc_to_nchw` / `nchw_to_nhwc`, `repeat_interleave` GQA copies, `torch.cat` joint QKV buffers, or `.contiguous()` on strided views.
3. **1-Pass Fusion check (`Norm/RoPE + Elementwise`)**:
   - Inspect the top 15 kernels in `Norm/RoPE` and `Elementwise`.
   - Ask for every kernel: *"Does this read a tensor that was just written by the immediately preceding elementwise/norm kernel, or write a tensor only read by the immediately next one?"*
   - If **no** (every `Residual+Norm`, `QKV-split+QKNorm+RoPE+transpose`, `Modulation`, `SwiGLU` is already 1-pass fused), then `Norm/RoPE + Elementwise` has hit its lossless memory-bandwidth floor (1 read + 1 write per fused boundary).
4. **Core dominance check**:
   - Compute `Core_share = (GEMM_BF16 + Conv + Attention) / total_gpu_kernel_ms`.
   - On large Vision/VLM/DiT/VAE pipelines, truly lossless-saturated models typically sit at **`Core_share >= 80–90%`**.
   - *(Exception: very narrow/shallow networks with small `hidden_size` have a structurally higher `Norm/RoPE` ratio because `O(D)` norms shrink slower than `O(D²)` GEMMs. In that case, rely on the 1-pass fusion check + Gate 5 rather than forcing an artificial `85%` threshold.)*

---

### Gate 3 — Structural & Algebraic Redundancy Audit (The #1 False-Saturation Trap)

> **Warning**: A model can show **95% cuDNN Conv3D / cuBLAS GEMM time, 0% Copy, and 0.05 ms host gap** — and still have **2×–3× lossless speedup left** if it is computing mathematically unnecessary work!

Verify every item below directly against the model's forward graph:

- [ ] **Exact causal / active-prefix pruning**: Are any frames, tokens, or spatial regions computed whose outputs are subsequently sliced away or causally disconnected from active outputs? *(Example: truncating a 41-frame 3D VAE input to the exact 12-frame causal prefix needed for conditioning latents.)*
- [ ] **Constant / invariant caching**: Are constant placeholder inputs (black padding frames, fixed system prompts, static positional encodings, fixed attention masks) recomputed every inference step instead of cached once?
- [ ] **Loop-invariant hoisting**: Inside multi-step Diffusion/Flow/autoregressive loops, have all step-invariant tensors (timestep embeddings, AdaLN tables, cross-attention K/V projections, static masks) been hoisted outside the loop?
- [ ] **Dead-branch pruning**: Are unused projections skipped (e.g., final-layer `context_pre_only` Q projection, unused decoder heads during action-only inference)?
- [ ] **Sibling linear packing**: Have same-input projections (`Q/K/V`, `Gate/Up`) been concatenated at load time where merged GEMMs improve occupancy/bandwidth?

If **any** box above is unchecked, the model is **NOT** lossless-saturated regardless of how clean the GPU profiler looks.

---

### Gate 4 — Hardware Roofline & Backend Ceiling Check

Once all remaining GPU time is irreducible `GEMM_BF16 + Conv + Attention`, confirm each core operator is near the hardware speed-of-light for 16-bit precision:

1. **GEMM (`BF16`)**:
   - Inspect `top_kernels`: confirm native cuBLASLt / CUTLASS Tensor Core kernels (`nvjet_*`, `hmma`, `s16816`, with Split-K on small-`M` high-SM GPUs) — zero fallback or slow strided kernels.
   - Compute rough **arithmetic intensity** (`AI`) for dominant linear layers (`[M, K] × [K, N]` in BF16):
     ```text
     FLOPs = 2 * M * N * K
     Bytes = 2 * (M*K + K*N + M*N)
     AI    = FLOPs / Bytes   (FLOPs/byte)
     Ridge = Peak_BF16_TFLOPS / Peak_Memory_TB_s
     ```
   - **If `AI < Ridge` (memory-BW bound — typical for small-`M` edge policies)**:
     - Compute `Achieved_BW = sum(Bytes) / GEMM_time`.
     - If `Achieved_BW` is already **~60–80%+ of sustained practical device bandwidth** (measured via a simple vector copy/triad microbenchmark, not marketing peak), BF16 GEMMs are physically bounded by reading 2 bytes per weight. No lossless software trick can break that wall!
   - **If `AI >= Ridge` (compute bound — large `M` prefill/video DiT)**:
     - Compute `Achieved_TFLOPS = sum(FLOPs) / GEMM_time`.
     - If `Achieved_TFLOPS` is **~60–80%+ of sustained practical BF16 Tensor Core TFLOPS**, BF16 GEMMs are compute-saturated.
2. **Conv (`2D / 3D`)**:
   - Confirm end-to-end `channels_last` / `channels_last_3d` (`NHWC`/`NDHWC`), cuDNN Tensor Core `xmma` / `cutlass3x` kernels, and `torch.backends.cudnn.benchmark` evaluated on fixed production shapes.
3. **Attention**:
   - Confirm FlashAttention / cuDNN SDPA / Memory-Efficient SDPA (with native `enable_gqa=True`). Zero eager `Q @ K^T -> softmax -> @ V` materialization in HBM.

---

### Gate 5 — Amdahl Upper-Bound Stop Rule

Compute two explicit upper bounds from the profiled kernel breakdown (`total_ms`):

```text
# 1. Pure-waste ceiling (Copy + Other + Host Gap -> 0 ms)
T_waste      = copy_ms + other_ms + max(0, wall_ms - gpu_ms)
MaxWasteGain = total_ms / (total_ms - T_waste)

# 2. Absolute non-core ceiling (even if ALL Norm + Elem + Copy + Other magically vanished to 0 ms)
T_non_core        = total_ms - (gemm_bf16_ms + conv_ms + attention_ms)
AbsoluteNonCoreUB = total_ms / (total_ms - T_non_core)

# 3. Realistic remaining lossless ceiling (assume unfused overhead can drop by at most ~50% after 1-pass fusion)
T_realistic_save = T_waste + 0.5 * unfused_norm_elem_ms
RealisticGainUB  = total_ms / (total_ms - T_realistic_save)
```

**Formal Stop Criterion**:
- `MaxWasteGain < 1.03×` (< 3% possible gain from remaining waste), **AND**
- `RealisticGainUB < 1.05×` (< 5% realistic end-to-end lossless gain remaining), **AND**
- Gates 1–4 all pass.

When these hold, **declare lossless BF16/FP16 optimization formally saturated**, freeze the `lossless` protocol as your permanent benchmark anchor, and decide the next step directly from the dominant core bucket:

| Dominant Core Bucket at Lossless Saturation | Next Lever That Actually Breaks the Ceiling |
| --- | --- |
| **`GEMM_BF16 >= 65%`** | **Low-precision linear quantization** (`FP8`/`MXFP8`/`NVFP4` on Blackwell; `INT8`/`INT4` on Ampere/Ada) with 4-rule producer/epilogue fusion |
| **`Attention >= 40%`** | **Low-precision Attention** (FP8/SageAttention/FlashAttention-3/4), KV-cache compression, sparse/windowed attention, or token pruning/merging |
| **`Conv >= 50%`** | **FP8/INT8 Conv** (if backend supports Tensor Core quantized conv), channel pruning/distillation, lower input resolution, or architecture replacement |
| **Multi-step denoising loop (`N >= 5–10` steps)** | **Algorithmic step reduction** (consistency/flow distillation, better ODE/SDE solver, feature caching across adjacent steps) |

---

## Concrete Diagnostic Examples: "False Saturation" vs "True Saturation"

| Case | Observed Profile | Saturated? | Why / Next Action |
| --- | --- | --- | --- |
| **A. Unpruned 3D VAE** | `Conv3D = 88%`, `Copy = 1%`, `Other = 0.2%`, `Wall-GPU = 0.1 ms` | **NO (Fails Gate 3)** | Computing 41 frames when only 12 causal frames affect active latents → exact prefix truncation + invariant cache gives **> 2× lossless**! |
| **B. Eager Small-Batch Policy** | `GEMM = 75%`, `Copy = 1%`, `Wall = 48 ms`, `GPU = 29 ms` | **NO (Fails Gate 1)** | `Wall - GPU = 19 ms` (65% host/launch overhead) → CUDA Graph capture gives **~1.6× lossless** immediately |
| **C. Strided View Leak** | `GEMM = 62%`, `Copy = 18%`, `Other = 0.4%`, CUDA Graph on | **NO (Fails Gate 2 & 5)** | `MaxWasteGain = 1.22×`; `.contiguous()` / `torch.cat` / `repeat_interleave` leaking copies → strided Triton kernels + native GQA |
| **D. Mystery Profiler Bucket** | `GEMM = 45%`, `Other = 38%` | **UNKNOWN (Fails Gate 2)** | Classifier missing kernel regex (e.g. Blackwell `nvjet_*` GEMM) → fix classifier before making *any* decision |
| **E. Fully Fused Edge Policy** | `GEMM = 81.7%`, `Attn = 4.1%`, `Conv = 1.1%` (`Core = 86.8%`), `Norm/RoPE + Elem = 11.7%` (all 1-pass fused), `Copy = 1.1%`, `Other = 0.4%`, `Wall - GPU = 0.08 ms` (CUDA Graph), achieved GEMM BW ~70% practical peak | **YES (All 5 Gates Pass)** | `MaxWasteGain = 1.015×`, `RealisticGainUB < 1.03×` → **lossless saturated!** Moving to fused NVFP4 (`W4A4`) broke the BW wall for **2.37× `vsLossless`** |
