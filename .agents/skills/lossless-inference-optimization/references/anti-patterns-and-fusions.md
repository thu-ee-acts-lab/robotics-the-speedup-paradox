# Lossless Anti-Patterns & Fusion Catalog (BF16 / FP16)

Use this checklist when auditing any Vision, 3D VAE, VLM/LLM, or Diffusion/Flow DiT model for strictly lossless latency wins. Every item below was caught by profiler `top_kernels` and eliminated without modifying model weights or numerical precision.

---

## 1. 3D VAE / Conv3D Pipelines (Video-Action World Models)

| Compute-Unfriendly Pattern | Profiler Symptom | Lossless Fix | Numerical Contract |
| --- | --- | --- | --- |
| Encoding constant/zero placeholder frames or causally unreachable trailing frames | 3D Conv dominates wall time (`200+ ms`) | **Exact causal prefix truncation + invariant frame cache**: cache constant black/padding frame latents (e.g. frames `0..4`) once; encode only the exact active frame prefix needed for conditioning latents | Mathematically exact on active conditioning latents |
| Default PyTorch `NCDHW` layout for 3D Conv + `Resample` | Large `nhwc_to_nchw` / `nchw_to_nhwc` transpose kernels around cuDNN 3D Conv | Convert Conv3D weights & activations end-to-end to **`channels_last_3d` (`NDHWC`)**; patch `Resample` (zero-copy spatial views/upsample/downsample) so tensors never bounce back to `NCDHW` | Lossless (standard cuDNN BF16 rounding) |
| Multi-pass `RMS_norm` (`x.norm(p=2)` + `div` + `mul gamma` + `SiLU`) | High `Norm` + `Elem` HBM traffic on 5D tensors | **Single-pass 2D-tiled Triton kernel** (`channel_norm_affine_channels_last`) reading `NDHWC` once and fusing norm + affine + optional SiLU | Preserve BF16 rounding of `norm` (`norm.to(tl.bfloat16).to(tl.float32)`) for bit-exact `torch.equal` parity |
| Uncaptured VAE eager launches | CPU launch overhead between Conv3D/Norm layers | Capture the fixed-shape active-prefix VAE encoder in a **CUDA Graph** | Bit-exact vs eager |

---

## 2. Vision & VLM/LLM Transformer Blocks

| Compute-Unfriendly Pattern | Profiler Symptom | Lossless Fix | Numerical Contract |
| --- | --- | --- | --- |
| `k.repeat_interleave(num_kv_groups, dim=1)` for GQA | Dozens of `index_select` / `copy_kernel` launches in `Copy/Mem` | Use PyTorch native **`F.scaled_dot_product_attention(q, k, v, ..., enable_gqa=True)`** | Exact SDPA equivalence |
| Dynamic `torch.cat([past_k, k], dim=2)` per LLM decode token | Growing `catarray` / `memcpy` traffic and shape changes breaking CUDA Graph | **Static / paged KV-cache preallocation** with in-place slot write (`index_copy_` / fused RoPE+KV-write kernel) | Bit-exact (`torch.equal`) |
| Separate `q_proj`, `k_proj`, `v_proj` or `gate_proj`, `up_proj` calls | 3× / 2× small-N GEMM launches & duplicate input reads | **Load-time weight concatenation** (`merged_qkv`, `merged_gate_up`, or `ProjectionGroup`) | BF16 GEMM reduction order may shift by ~1 ULP; verify model parity |
| Separate `split -> Q/K RMSNorm -> RoPE -> transpose(1,2)` | 6–8 small Triton/ATen launches + intermediate buffers per attention layer | **Single fused Triton kernel** reading merged QKV `[B, S, Q+K+V]` and writing SDPA-ready `[B, H, S, D]` Q, K, V directly (supporting GQA head counts and Q/K RMSNorm) | Bit-exact / tight BF16 parity |
| Separate `x = x + attn_out` followed by `RMSNorm(x)` | Extra full-tensor HBM write+read between residual and norm | Fuse **`fused_residual_rmsnorm`** returning both exact BF16 residual and normalized BF16 output | Exact BF16 residual (`torch.equal`) |
| Separate `gate, up = gu.chunk(2)` + `F.silu(gate) * up` | Extra elementwise launch + intermediate activation write | Fuse **`fused_swiglu`** reading merged `[B, S, 2*H]` or strided `(gate, up)` views in 1 pass | Exact BF16 ALU match |
| Overlooked sub-blocks (e.g., Vision PatchMergers / DeepStack mergers) | Unfused `LayerNorm` / `GELU` / eager launches outside main blocks | Audit *every* submodule executed on the critical path (`visual.merger`, `deepstack_merger_list`, action heads) | Complete pipeline coverage |

---

## 3. Dual-Stream / Diffusion / Flow Action DiT Blocks

| Compute-Unfriendly Pattern | Profiler Symptom | Lossless Fix | Numerical Contract |
| --- | --- | --- | --- |
| Recomputing timestep embeddings, AdaLN modulation MLPs, attention masks, or cross-attention K/V on every denoising step | Repeated small GEMMs and mask builds (`5×`–`10×`) | **Hoist & precompute once** outside the denoising loop (`condition_cache`, `adaln_batch`, `mask_cache`, `cross_kv_cache`) | Bit-identical |
| Computing unused context Q projection on the final `context_pre_only` block | Wasted GEMM width + wasted memory copy on block `L-1` | Trim `add_q_proj` when packing the last block (`merged_obs_kv` instead of `merged_obs_qkv`) | Exact (discarded output never computed) |
| `torch.cat((q_act, q_obs), dim=2)` for joint attention | 3× `catarray` copies per DiT block per denoising step (`180+` copies!) | **Single fused `fused_joint_qkv_bhsd` Triton kernel** writing `act` and `obs` Q/K/V directly into contiguous joint `[B, H, T_act + T_obs, D]` buffers | Bit-exact (`torch.equal`) |
| 3-op chain: `x + gate * y` -> `LayerNorm` -> `y * (1 + scale) + shift` | 3 separate HBM passes on every sub-block boundary | Fuse all 3 into **`fused_residual_norm_modulation`** (1 single-pass Triton kernel emitting exact BF16 residual + modulated BF16 input) | Exact BF16 residual; verify fused norm reduction order |
| SDPA `[B, H, S, D]` -> `.transpose(1,2).reshape(...).contiguous()` + split into `act` / `obs` slices | Extra transpose + contiguous copy before every `o_proj` / `to_out` | Fuse transpose + slice into a single strided Triton kernel or fused downstream consumer | Bit-exact vs unfused transpose |

---

## 4. Hidden Memory-Copy & CUDA Graph Traps

1. **`.contiguous()` / `.reshape()` on strided `ProjectionSlice` views**:
   - When `ProjectionGroup` merges `gate_proj` + `up_proj`, `.narrow(-1, ...)` returns regularly strided non-contiguous views (`stride(-1) == 1`, `stride(-2) == 2 * K`).
   - Calling `gate.contiguous()` or `x.reshape(rows, k)` silently invokes `direct_copy_kernel` and wastes tens of milliseconds!
   - **Fix**: Flatten strided 2D+ views with `x.view(rows, k)` (never `.reshape()`) and pass `SX = matrix.stride(0)` directly into Triton kernels.
2. **Host-to-device sync inside CUDA Graph capture**:
   - `torch.tensor([1, 0, ...], device="cuda")`, `.item()`, or `bool(tensor)` inside a forward path triggers host sync/H2D transfer and breaks or stalls CUDA Graph capture.
   - **Fix**: Build constant masks on device (`torch.ones`/`torch.zeros`/`torch.cat`) and precompute scalar `dt` / timestep tables before graph capture.
3. **Eager tiny-op launch storms on multi-step loops**:
   - Even when `wall_ms ≈ gpu_ms`, eager loops with hundreds of tiny kernels leave microsecond inter-kernel idle gaps inside GPU time. Always benchmark CUDA Graph replay against eager on the full multi-step loop.
