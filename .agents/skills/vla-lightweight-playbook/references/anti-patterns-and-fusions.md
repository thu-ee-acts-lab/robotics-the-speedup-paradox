# Anti-Patterns & Zero-Blind-Spot Fusion Catalog

Use this checklist when auditing any Vision, 3D VAE, VLM/LLM, or Diffusion/Flow DiT model. Every item below was caught by profiler `top_kernels` and eliminated in production architectures.

---

## 1. 3D VAE / Conv3D Pipelines (Video-Action World Models)

| Compute-Unfriendly Pattern | Profiler Symptom | Fix | Numerical Contract |
| --- | --- | --- | --- |
| Encoding constant/zero placeholder frames or causally unreachable trailing frames | 3D Conv dominates wall time (`200+ ms`) | **Exact causal prefix truncation + invariant frame cache**: cache constant black/padding frame latents (e.g. frames `0..4`) once; encode only the exact active frame prefix needed for conditioning latents | Mathematically exact on active conditioning latents |
| Default PyTorch `NCDHW` layout for 3D Conv + `Resample` | Huge `nhwc_to_nchw` / `nchw_to_nhwc` transpose kernels around cuDNN 3D Conv | Convert Conv3D weights & activations end-to-end to **`channels_last_3d` (`NDHWC`)**; patch `Resample` (zero-copy spatial views/upsample/downsample) so tensors never bounce back to `NCDHW` | Lossless (standard cuDNN BF16 rounding) |
| Multi-pass `RMS_norm` (`x.norm(p=2)` + `div` + `mul gamma` + `SiLU`) | High `Norm` + `Elem` HBM traffic on 5D tensors | Write a **single-pass 2D-tiled Triton kernel** (`channel_norm_affine_channels_last`) reading `NDHWC` once and fusing norm + affine + optional SiLU | Preserve BF16 rounding of `norm` (`norm.to(tl.bfloat16).to(tl.float32)`) for bit-exact `torch.equal` parity |
| Uncaptured VAE eager launches | CPU launch overhead between Conv3D/Norm layers | Capture the fixed-shape active-prefix VAE encoder in a **CUDA Graph** | Bit-exact vs eager |

---

## 2. Vision & VLM/LLM Transformer Blocks

| Compute-Unfriendly Pattern | Profiler Symptom | Fix | Numerical Contract |
| --- | --- | --- | --- |
| `k.repeat_interleave(num_kv_groups, dim=1)` for GQA | Dozens of `index_select` / `copy_kernel` launches in `Copy/Mem` | Use PyTorch native **`F.scaled_dot_product_attention(q, k, v, ..., enable_gqa=True)`** | Exact SDPA equivalence |
| Separate `q_proj`, `k_proj`, `v_proj` or `gate_proj`, `up_proj` calls | 3× / 2× small-N GEMM launches & duplicate input reads | **Load-time weight concatenation** (`merged_qkv`, `merged_gate_up`, or `ProjectionGroup`), applied *before* quantization so the merged GEMM is quantized once | BF16 GEMM rounding may shift by ~1 ULP; verify model parity |
| Separate `split -> Q/K RMSNorm -> RoPE -> transpose(1,2)` | 6–8 small Triton/ATen launches + intermediate buffers per attention layer | **Single fused Triton kernel** reading merged QKV `[B, S, Q+K+V]` and writing SDPA-ready `[B, H, S, D]` Q, K, V directly (including GQA head counts and Q/K RMSNorm) | Bit-exact / tight BF16 parity |
| Separate `x = x + attn_out` followed by `RMSNorm(x)` | Extra full-tensor HBM write+read between residual and norm | Fuse **`fused_residual_rmsnorm`** (BF16 lossless) or **`prepare_residual_rmsnorm_quant`** (quantized, returning both exact BF16 residual and packed quantized input) | Exact BF16 residual (`torch.equal`) |
| Separate `gate, up = gu.chunk(2)` + `F.silu(gate) * up` | Extra elementwise launch + intermediate activation write | Fuse **`fused_swiglu`** (BF16) or **`prepare_silu_mul_quant` / `forward_swiglu`** (quantized) | Exact BF16 LUT or inline ALU match |
| Overlooked projection blocks (e.g. Vision PatchMergers / DeepStack mergers) | Leftover BF16 GEMMs showing up in `lossy-all` profile | Inventory *every* `nn.Linear` in every submodule (`visual.merger`, `deepstack_merger_list`, etc.); fuse `LayerNorm -> Quant` and `GELU -> Quant` on them too | 100% linear coverage (residual `BF16 GEMM < 1%`) |

---

## 3. Dual-Stream / Diffusion / Flow Action DiT Blocks

| Compute-Unfriendly Pattern | Profiler Symptom | Fix | Numerical Contract |
| --- | --- | --- | --- |
| Recomputing timestep embeddings, AdaLN modulation MLPs, attention masks, or cross-attention K/V on every denoising step | Repeated small GEMMs and mask builds (`10×` or `5×`) | **Hoist & precompute once** outside the denoising loop (`condition_cache` time table, `adaln_batch`, `mask_cache`, `cross_kv_cache`) | Exact (bit-identical) |
| Computing unused context Q projection on the final `context_pre_only` block | Wasted GEMM width + wasted memory copy on block `L-1` | Trim `add_q_proj` when packing the last block (`merged_obs_kv` instead of `merged_obs_qkv`) | Exact (discarded output never computed) |
| `torch.cat((q_act, q_obs), dim=2)` for joint attention | 3× `catarray` copies per DiT block per denoising step (`180+` copies!) | **Single fused `fused_joint_qkv_bhsd` Triton kernel** reading `aq` and `oq` directly into contiguous joint `[B, H, T_act + T_obs, D]` buffers | Bit-exact (`torch.equal`) |
| 4-op chain: `x + gate * y` -> `LayerNorm` -> `y * (1 + scale) + shift` -> `Quant/Pack` | 4 separate HBM passes on every sub-block boundary | Fuse all 4 into **`prepare_residual_norm_modulation`** (1 single-pass Triton kernel emitting exact BF16 residual + packed quantized input) | Exact BF16 residual; verify fused norm reduction order |
| SDPA `[B, H, S, D]` -> `.transpose(1,2).reshape(...).contiguous()` -> `Quant/Pack` (and split back into `act` / `obs` slices) | Extra transpose + contiguous copy before every `o_proj` / `to_out` / `to_add_out` | Fuse **`prepare_bhsd_quant(out, ..., t_start=..., t_len=...)`** reading `[B, H, S, D]` directly into packed quantized rows | Bit-exact vs unfused transpose + pack |

---

## 4. Hidden Memory-Copy Traps (Catch These With `--profile`!)

1. **`.contiguous()` on strided `ProjectionSlice` views**:
   - When `ProjectionGroup` merges `gate_proj` + `up_proj`, `.narrow(-1, ...)` returns regularly strided non-contiguous views with `stride(-1) == 1` and `stride(-2) == 2 * K`.
   - Calling `gate.contiguous(), up.contiguous()` before a fused Triton `forward_gelu` or `prepare_silu_mul_quant` wastes tens of milliseconds of pure `direct_copy_kernel` traffic!
   - **Fix**: In Triton PreQuant kernels, accept `stride(-1) == 1` directly using `try: x.view(rows, k)` (NOT `x.reshape(rows, k)`, which silently copies non-contiguous tensors!) and pass `SX = matrix.stride(0)` into the kernel.
2. **Host-to-device sync inside CUDA Graph capture**:
   - `torch.tensor([1, 0, ...], device="cuda")` or `.item()` inside a forward path triggers host sync/H2D transfer and breaks CUDA Graph capture.
   - **Fix**: Build constant masks on device (`torch.ones`/`torch.zeros`/`torch.cat`) and precompute scalar `dt` / timestep tables before graph capture.
3. **Hidden `FillFunctor` kernels inside multi-pass quantizers**:
   - Calling `torch.zeros((1,), dtype=torch.int32)` before every quantized Linear adds hundreds of tiny fill kernel launches; prefer single-pass block-scaled formats (NVFP4 / MXFP8 / row-wise INT) where no cross-row global reduction exists.
