# πR²（GR00T-N1.7-LIBERO）无损与多精度算子优化交接文档

- **目标受众**：接手 πR² 流式策略跨设备（RTX 6000 Ada / Jetson AGX Thor）推理优化与算子 Profile 的工程师
- **模型覆盖**：
  - `pir2`（完整 1-VLM + 1-DiT 流式拍）：Qwen3-VL-2B（24 层 ViT `2×256×256 → 512 patches → 128 visual tokens` + 16 层 Language `156 tokens`）+ `vlln` + 4 层 `vl_self_attention` + 32 层 `AlternateVLDiT`（`D=1536, H=32, head_dim=48`, 16 Cross + 16 Self, `H=40`, `slide_steps=1`, 1-step streaming）+ 多具身 `state_encoder`/`action_encoder`/`action_decoder`（共 458 个核心线性层）。
  - `pir2_dit_hit`（解耦稳态 S1 控制拍）：复用常驻 VLM 特征与 `DerivedVLContextCache`（`vlln` + 4 层 `vl_self_attention` + 16 层 Cross-KV + 掩码），仅执行单步流式 DiT 前向。
- **验证口径边界**：`bench_synthetic.py` 使用**同架构随机初始化 BF16 权重 + 生产形状合成输入**（`weights: random_init_timing_only`），零权重下载、零仿真器依赖，可直接用于 Ada 与 Jetson AGX Thor 横向延迟与算子对比；真实权重数值精度与 LIBERO 闭环质量须在真实检查点上独立验证。

---

## 一、核心代码完整路径地图

| 完整路径 | 角色与职责 | 关键符号 |
| --- | --- | --- |
| [`src/robotics_bench/models/pir2/modeling_pir2.py`](../src/robotics_bench/models/pir2/modeling_pir2.py) | **独立纯 PyTorch 原版 πR² 模型定义**（零优化代码耦合） | `PiR2Config.libero_spatial`、`PiR2Model`、`encode_vlm`、`step_streaming_dit` |
| [`src/robotics_kernels/common/pir2_fused.py`](../src/robotics_kernels/common/pir2_fused.py) | **可移植单趟 Triton BF16 无损算子库**（支持 Ampere / Ada / Blackwell Thor） | `fused_vision_qkv_rope_bhsd`、`fused_qkv_qknorm_rope_bhsd`、`fused_rmsnorm`、`fused_residual_rmsnorm`、`fused_residual_layernorm`、`fused_layernorm_modulation`、`fused_swiglu_merged`、`fused_gelu_tanh`、`fused_qkv_split_bhsd_any`、`fused_kv_split_bhsd_any` |
| [`src/robotics_bench/optimizations/pir2.py`](../src/robotics_bench/optimizations/pir2.py) | **三协议优化适配入口**（`Patches` 动态注入，退出自动回滚） | `optimize_pir2`（支持 `bf16` 无损 + `int8`/`int4`/`fp8`/`fp4` 分范围量化） |
| [`src/robotics_bench/optimizations/config.py`](../src/robotics_bench/optimizations/config.py) | **开关与预设契约**（纯 CPU，无 torch 顶层依赖） | `PIR2_SWITCHES`、`MODEL_SWITCHES["pir2"]`、`PRESETS["pir2-bf16"]` |
| [`benchmarks/inference/bench_synthetic.py`](../benchmarks/inference/bench_synthetic.py) | **三协议合成基准与 `--profile` 算子分类入口** | `PIR2_MODELS`、`_build_pir2`、`build_variant_plan` |
| [`tests/test_pir2_synthetic.py`](../tests/test_pir2_synthetic.py) | **CPU 契约、线性层计数、无损一致性与逐位回滚单测** | `test_pir2_small_forward_lossless_parity_and_rollback_cpu` |

---

## 二、优化粒度与开关组合（三协议）

| 协议 | 启用开关与精度 | 优化范围 |
| --- | --- | --- |
| **`original`** | 无优化 BF16 | 原生逐相机 Vision SDPA、手动 `repeat_interleave` GQA、每拍重算 `vlln`+4L `vl_self_attention`+16L Cross-KV、`W[cat_ids]` 动态索引 |
| **`lossless`** | `bf16` + `projection_fusion`, `condition_cache`, `modulation`, `rope`, `cuda_graph` | 兄弟投影合并、单趟 Triton Vision/Text/DiT 融合、原生 `enable_gqa=True` SDPA、连续切片 DeepStack、`DerivedVLContextCache`、B=1 具身权重预切片、分阶段 CUDA Graph（`Vision` / `Lang` / `Derived-VL` / `DiT`） |
| **`lossy`** | 在 `lossless` 基础上叠加 `int8`/`int4`（Ada）或 `fp8`/`fp4`（Blackwell/Thor）+ `rmsnorm_quant`, `modulation_quant`, `activation_quant_fusion` | 分范围消融：`vlm`（`vision+text`）、`dit`（`vl_self_attention + AlternateVLDiT`）、`all`（全模型）；`pir2_dit_hit` 专测 `dit` 范围 |

---

## 三、复现与 Profile 命令

### 3.1 Ampere / Ada（`SM8.0–8.9`，`INT8 / INT4`）

```bash
# 完整 1-VLM + 1-DiT（三协议 + 算子 breakdown）
TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4 PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model pir2 --gpu 0 --protocols original lossless lossy --bits 8 4 --tactics 2 \
  --warmup 3 --repeats 10 --profile --output-dir runs/hw-bench/ada-pir2

# 解耦稳态 DiT Cache-HIT 控制拍（三协议 + 算子 breakdown）
TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4 PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model pir2_dit_hit --gpu 0 --protocols original lossless lossy --bits 8 4 --tactics 2 \
  --warmup 3 --repeats 10 --profile --output-dir runs/hw-bench/ada-pir2-dit-hit
```

### 3.2 Jetson AGX Thor（`SM11.0`，`FP8 / MXFP8 / NVFP4`）

先按 [`docs/cross-device-inference-benchmarks.md`](./cross-device-inference-benchmarks.md#22-blackwell--jetson-agx-thor-sm100110fp8-e4m3--mxfp8--nvfp4-w4a4) 构建 `--backend core` 并配置 `TRITON_PTXAS_BLACKWELL_PATH`，然后直接运行：

```bash
# 仅测无损 BF16（零 C++ 扩展依赖，直接跑便携 Triton 核）
PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model pir2 --protocols original lossless --warmup 3 --repeats 10 --profile \
  --output-dir runs/hw-bench/thor-pir2-lossless

# 完整三协议：原版 BF16 vs 无损 BF16 vs FP8/NVFP4（完整 1V+1D 与 DiT Cache-HIT）
PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model pir2 --protocols original lossless lossy --precisions fp8 fp4 \
  --warmup 3 --repeats 10 --profile --output-dir runs/hw-bench/thor-pir2

PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model pir2_dit_hit --protocols original lossless lossy --precisions fp8 fp4 \
  --warmup 3 --repeats 10 --profile --output-dir runs/hw-bench/thor-pir2-dit-hit
```

---

## 四、RTX 6000 Ada 实测摘要（空闲 GPU 0，2026-12-04）

- **`pir2`（1-VLM + 1-DiT）**：
  - `original-bf16`：**`56.37 ms`**（Vision `17.49` + Lang `18.34` + DiT `20.54`）
  - `lossless-bf16`：**`18.98 ms`**（**`2.970×` `vsOrig`**；Vision `7.58` + Lang `5.60` + DiT `5.57`；Core `85.5%`，`Other = 0.02 ms`）
  - `lossy-int4-vlm`：**`13.11 ms`**（**`4.300×` `vsOrig` / `1.448×` `vsLL`**；Vision `5.04` + Lang `2.54` + DiT `5.40`）
  - `lossy-int4-all`：**`13.09 ms`**（**`4.307×` `vsOrig` / `1.450×` `vsLL`**）
- **`pir2_dit_hit`（缓存 VLM 下的单步流式 DiT 控制拍）**：
  - `original-bf16`：`21.25 ms` → `lossless-bf16`：**`5.44 ms`（`3.908×`）** → `lossy-int8-dit`：`6.76 ms`（`0.805×` `vsLL`，142-SM Ada 上 `M=41` 小矩阵 INT8 量化开销大于 GEMM 收益）→ `lossy-int4-dit`：**`5.24 ms`（`4.056×` `vsOrig` / `1.038×` `vsLL`**）。
- **结论**：在 142-SM RTX 6000 Ada 上，πR² 的最佳实践是 **VLM 用 INT4（`1.45× vsLL`）+ 流式 DiT 保持无损 BF16 或 INT4**；在 20-SM 带宽受限的 **Jetson AGX Thor** 上，DiT（`M=41`）与 VLM 均有望从 `FP8 / NVFP4` 权重压缩获得显著 `vsLossless` 收益，待 Thor 实机运行上述命令后补入 [`docs/cross-device-inference-benchmarks.md`](./cross-device-inference-benchmarks.md)。
