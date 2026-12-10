---
name: quantized-fusion-templates
description: Model-agnostic 4-rule quantized operator fusion playbook and declarative FusionSpec workflow for any Transformer, DiT, VLM, or VLA architecture.
---

# Quantized Fusion Templates

Use this skill whenever quantizing or accelerating **any** neural architecture (DiT, VLM, VLA, LLM, Diffusion/Flow Policy). Instead of writing model-specific ad-hoc patches, decompose every quantized Linear boundary into **four universal fusion rules** and bind them declaratively via a `ModelFusionSpec`.

---

## The 4 Universal Fusion Rules

```text
[Rule 1: GEMM-In / Producer Fusion]   [Rule 2: Fan-Out / Sibling Fusion]   [Rule 3: GEMM-Out / Epilogue Fusion]
[Residual] → [Norm] → [Mod/Act]   ──► Shared Single-Pass Quant/Pack    ──► INT GEMM + EVT Epilogue
(1 row kernel, BF16 read once,        (multi-bit output in 1 pass;         (row_scale * col_scale + bias
 never materialize intermediate)       same-bit siblings concat GEMM)       + optional residual in registers)
                                                     │
                                      [Rule 4: Cross-Step / Structural Reuse]
                       Hoist step-invariant branches (text KV, prefix, masks) + CUDA Graph
```

### Rule 1 — GEMM-In / Producer Fusion (`RowWisePreQuant`)
Any memory-bound row-wise chain immediately feeding a quantized Linear MUST fuse into the activation quantization & packing kernel so the BF16/FP16 tensor is read once and never written back before GEMM:
- **Norm boundary**: `[Residual] → LayerNorm | RMSNorm → [AdaLN | AdaRMS] → Quant/Pack(bits)`
  - Examples: DiT `LayerNorm + AdaLN → QKV/MLP`, Gemma/Qwen2/Llama `RMSNorm → QKV/MLP`, Action Expert `AdaRMSNorm → QKV/MLP`.
  - When a Norm feeds siblings with **mixed bit-widths** (e.g. progressive W4A4 + W8A8), emit **both** packed buffers in a **single kernel pass** (one HBM read, one `max(|x|)` reduction).
- **Activation boundary**: `Act(x) → Quant/Pack(bits)` or `Act(gate) * up → Quant/Pack(bits)`
  - Examples: `GELU → layer2` (GPT2/DiT FFN), `GELU(gate) * up → down_proj` (Gemma), `SiLU(gate) * up → down_proj` (Qwen2/Llama/DynamicVLA).
  - Compute activations inline in FP32 ALU (`silu = x * tl.sigmoid(x)`, exact GELU via `tl.math.erf`, tanh GELU via `2 * tl.sigmoid(2 * inner) - 1`) and round to BF16/FP16 before quantization; avoid 65536-entry (128 KB) 16-bit LUT random gathers.

### Rule 2 — Fan-Out / Sibling Fusion (`SiblingLinearGroup`)
Whenever one activation tensor feeds multiple sibling quantized Linears (`q/k/v_proj`, `gate/up_proj`):
1. **Always share activation quantization** (`ActivationCache` / `PackedActivations`): quantize and pack once per fan-out boundary.
2. **Concatenate same-bit sibling weights** into one wider GEMM (`IntegerProjectionGroup`) when hardware utilization benefits, returning zero-copy slice views (`group_views`) to avoid `.contiguous()` copies.
3. Keep mixed-bit siblings separate in GEMM while still sharing the single-pass multi-bit producer from Rule 1.

### Rule 3 — GEMM-Out / Epilogue Fusion (`CUTLASS EVT`)
Any elementwise work immediately following INT32 Tensor Core accumulation MUST stay inside the GEMM epilogue before global-memory store:
- Mandatory: `acc_int32 * row_scale_fp32 * col_scale_fp32 → bf16`
- Optional compile-time specializations: `biasless` (skip bias load when `bias is None`), `bias`, and `residual` / `gated_residual` where supported.

### Rule 4 — Cross-Step / Structural Reuse & Graph Capture
For multi-step iterative policies (Diffusion / Flow Matching / Autoregressive Decode):
1. Hoist step-invariant projections out of the denoising/decoding loop (e.g., text cross-attention K/V cache, vision/prefix KV cache, static attention masks).
2. Capture the steady-state step with CUDA Graph once workspace addresses and shapes are fixed; fall back explicitly on dynamic shapes.

---

## How to Apply to ANY New Model Architecture

Never copy-paste another model's patching file. Follow this 4-step recipe:

1. **Inventory Linear sites & boundaries** (5 minutes):
   - List candidate `nn.Linear` modules and group them into scopes (`text`, `expert`, `vision`, `dit`, etc.).
   - Identify every `NormQuantBoundary(norm_module, consumers, norm_kind, has_modulation)`.
   - Identify every `ActQuantBoundary(parent_module, act_kind, producer_names, consumer_name)`.
   - Identify every `SiblingLinearGroup(parent_module, member_names)`.
2. **Write a declarative `ModelFusionSpec`** (~30–60 lines):
   - Describe only the model's module structure using `robotics_bench.optimizations.fusion_template` (`ModelFusionSpec`, `NormQuantBoundary`, `ActQuantBoundary`, `SiblingLinearGroup`).
   - Do **not** import `optimizations` from `models/`; keep dependency strictly unidirectional (`optimizations → models`).
3. **Apply through `apply_fusion_spec(model, spec, config)`**:
   - The shared engine automatically handles: quantized Linear replacement, sibling weight grouping or shared `ActivationCache`, single-pass multi-bit Norm→Quant binding, inline-ALU Act→Quant binding, and full coverage reporting.
   - All optimization switches remain explicit and disabled by default; restore every patch cleanly on context exit.
4. **Verify in strict order before claiming speedup**:
   1. **Operator parity (GPU)**: compare each fused kernel against its unfused same-precision reference (`max_abs_diff`, `atol/rtol`, non-aligned shapes, NaN/Inf).
   2. **Fixed-input model parity**: compare complete-call output actions on identical observation/seed against (a) unoptimized BF16 baseline and (b) unfused same-precision quantized reference.
   3. **Complete-call GPU timing**: measure full `predict()` wall/CUDA-event latency (warmup excluded, explicit `torch.cuda.synchronize()`) on an isolated GPU; report both `vs_unoptimized_bf16` and `vs_unfused_same_precision` speedups.
   4. **Rollback**: verify context exit restores the original unmodified model cleanly.
