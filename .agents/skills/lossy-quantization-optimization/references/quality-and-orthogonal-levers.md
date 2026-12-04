# Quality Preservation Ladder, Orthogonal Lossy Levers & 4D Pareto Governance

Speed without quality preservation produces unusable benchmarks, and linear quantization alone stalls whenever Attention, KV cache, visual tokens, or denoising steps dominate runtime. Use this guide to engineer **quality-preserving, multi-lever lossy optimization**.

---

## 1. The 4-Step Quality Preservation Ladder (Stop Naive 4-Bit Collapse)

Before concluding that `INT8`/`FP8`/`INT4`/`NVFP4` "destroys accuracy", walk through this ordered, low-cost escalation ladder on a representative calibration set (`32–128` real samples):

### Step 1 — Outlier & Dynamic-Range Profiling
- Record per-layer activation and weight statistics: channel-wise `max`, `99.9th percentile`, `std`, and kurtosis.
- Identify **structural outlier hotspots** known across architectures:
  - **LLMs**: `mlp.down_proj` (massive channel spikes after SwiGLU), `lm_head`, first and last Transformer layers.
  - **Diffusion / Flow DiT**: patch/time embeddings, first and final DiT blocks, cross-attention output projections.
  - **VLM / VLA**: vision patch embed / projector, action readout heads, low-dimensional proprioceptive encoders.

### Step 2 — Zero/Low-Overhead Equivalence Transforms
- **SmoothQuant / AWQ (Channel Scaling Migration)**:
  - Mathematically exact pre-quantization transform `Y = (X * diag(s)^-1) @ (diag(s) * W)`.
  - Fold `s^-1` offline into the preceding `RMSNorm`/`LayerNorm` weight (or preceding linear output) and `s` offline into `W` → **0 extra runtime kernels**, dramatically shrinking activation dynamic range for `W8A8` (`INT8`/`FP8`).
- **Hadamard / QuaRot Orthogonal Rotation**:
  - For aggressive **`W4A4` (`INT4` / `NVFP4`)**, channel-wise scaling alone is often insufficient; orthogonal Walsh-Hadamard rotations spread outlier energy uniformly across channels (`O(D log D)` online or folded offline where invariant), preventing block-16 / per-row clipping collapse.

### Step 3 — Sensitivity-Guided Mixed Precision (The 90/10 Pareto Sweet Spot)
- Measure layer-wise sensitivity by quantizing one layer (or block) at a time on the calibration set and recording SQNR / output L2 drift / KL divergence (or downstream action/logit drift).
- Keep the **top 5–10% most sensitive layers** in `BF16` or `FP8` (e.g., first/last block, `down_proj` outliers, action/LM head) while quantizing the remaining **90–95%** of weights/FLOPs to `4-bit`.
- Typical result: retains **> 95% of full-precision task quality** at **< 5% latency overhead** relative to uniform 4-bit.

### Step 4 — Calibration & Recovery Escalation Redline
- Decide upfront a **hard quality redline** (e.g., `<= 0.5%` perplexity increase, `<= 1%` task success drop, or FID/CLIP within tolerance).
- If **PTQ + Smoothing/Rotation + Mixed Precision** stays inside the redline → ship PTQ.
- If it breaches the redline → escalate explicitly to **lightweight QAT / LoRA recovery** (fine-tuning low-rank BF16 adapters or quantized weights on a small calibration/training set) rather than shipping a degraded model.

---

## 2. Orthogonal Non-Linear Lossy Levers & Stacking Order

When the saturated `lossless` profile shows `GEMM_share < 65%`, combine orthogonal lossy levers in the order that yields maximum multiplicative speedup with minimal quality loss:

| Model Family | Dominant Non-GEMM Bottleneck | Orthogonal Lossy Levers (Recommended Stacking Order) |
| --- | --- | --- |
| **Diffusion / Flow / DiT** (Image & Video) | Multi-step loop (`N = 10–50`), long-seq Attention, CFG 2× batch | 1. **Step Reduction** (Rectified Flow / Consistency distillation, DPM-Solver++ / UniPC)<br>2. **CFG Optimization** (CFG distillation or skipping unconditional branch on late low-noise steps)<br>3. **Cross-Step Feature Caching** (TeaCache / DeepCache / TaylorSeer skipping redundant DiT blocks on slowly changing timesteps)<br>4. **FP8/INT8 Attention** (SageAttention / FP8 FlashAttn) + **Linear Quantization** (`MXFP8`/`NVFP4`) |
| **LLM** (Long Context / Serving) | KV-Cache memory BW & Attention at long `S` | 1. **KV-Cache Quantization** (`FP8` / `INT4` KV cache — cuts decode Attention BW by 2–4× and expands max batch size)<br>2. **Sparse / Eviction Attention** (sink + sliding window + top-k heavy-hitter blocks)<br>3. **Weight/Act Quantization** (`W4A16` / `W8A8` / `NVFP4`) |
| **VLM / VLA** (Multi-Camera / High-Res Vision) | Visual tokens (`70–90%` of sequence length) or Vision/VAE backbone | 1. **Visual Token Pruning / Merging** (drop low-salience background patches before LLM/DiT)<br>2. **Input Resolution / Frame-Rate Tuning** (verify task sensitivity first)<br>3. **Linear & Attention Quantization** across Vision + VLM + Action DiT |

> **Stacking discipline**: Always ablate each orthogonal lever **independently first** on the same `lossless` anchor (measuring both latency and quality delta), then combine only levers that stay on the Pareto frontier.

---

## 3. Four-Dimensional Pareto Governance & Thermal Steady-State

Never judge a lossy candidate by a single `median ms` number. Record every candidate in a **4D Pareto Ledger**:

| Dimension | Required Measurement | Common Trap to Avoid |
| --- | --- | --- |
| **1. Latency** | `median` **and** `P95 / P99` (`vsOrig` & `vsLossless`) | Reporting only `median` while dynamic fallback/allocator stalls ruin `P99` |
| **2. Quality** | Trained-checkpoint numerical error **and** end-to-end task metric (PPL / FID / Task Success Rate) | Claiming quality from `random_init_timing_only` weights or single-input cosine similarity |
| **3. Memory** | `peak_allocated_MB`, `peak_reserved_MB`, weight footprint | Quantized weights shrink footprint, while unshared pack buffers silently inflate peak activation memory |
| **4. Power & Thermal** | Locked-clock A/B **plus** 3–5 min continuous **thermal steady-state** latency & power (W) on edge SoCs | Short 10-iter burst benchmarks on Jetson/mobile GPUs mask 15–35% thermal throttling under sustained load |
