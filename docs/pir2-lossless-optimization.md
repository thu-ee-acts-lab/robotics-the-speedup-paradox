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
| [`src/robotics_kernels/common/attention.py`](../src/robotics_kernels/common/attention.py) / [`fused.py`](../src/robotics_kernels/common/fused.py) | **可移植单趟 Triton BF16 通用算子库**（支持 Ampere / Ada / Blackwell Thor） | `fused_qkv_rope_bhsd`、`fused_qkv_rmsnorm_rope_gqa_bhsd`、`fused_qkv_split_bhsd`、`fused_kv_split_bhsd`、`fused_rmsnorm`、`fused_residual_rmsnorm`、`fused_residual_layernorm`、`fused_layernorm_modulation`、`fused_swiglu`、`fused_gelu_tanh` |
| [`src/robotics_bench/optimizations/pir2/adapter.py`](../src/robotics_bench/optimizations/pir2/adapter.py) | **三协议优化适配入口**（`Patches` 动态注入，退出自动回滚） | `optimize_pir2`（支持 `bf16` 无损 + `int8`/`int4`/`fp8`/`fp4` 分范围量化） |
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

# 单遍 MXFP8 消融（需先完成 --backend core 构建）
ROBOTICS_FP8_PREFILL_MXFP8_ROLES=all PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model pir2 --protocols lossy --precisions fp8 \
  --warmup 3 --repeats 10 --profile --output-dir runs/hw-bench/thor-pir2-mxfp8
```

---

## 四、三卡实测摘要（RTX 6000 Ada vs Jetson AGX Thor vs Jetson AGX Orin，2026-12-04）

### 4.1 RTX 6000 Ada（`SM8.9`, 142 SMs, `INT8 / INT4 t2`）

- **`pir2`（1-VLM + 1-DiT）**：
  - `original-bf16`：**`54.47 ms`**（Vision `16.66` + Lang `17.45` + DiT `20.07`）
  - `lossless-bf16`：**`18.39 ms`**（**`2.964×` `vsOrig`**；Vision `7.01` + Lang `5.55` + DiT `5.57`；Core `88.4%`，`Other = 0.02 ms`）
  - `lossy-int8-vlm`：`14.47 ms`（`3.766× / 1.271× vsLL`）｜`lossy-int8-all`：`15.44 ms`（`3.534× / 1.192× vsLL`）
  - `lossy-int4-vlm`：`12.29 ms`（`4.444× / 1.499× vsLL`）｜**`lossy-int4-all`：`11.38 ms`（`4.798× vsOrig / 1.619× vsLL`，87.9 Hz，残余 BF16 仅 `0.11 ms`）**
- **`pir2_dit_hit`（缓存 VLM 下的单步流式 DiT 控制拍）**：
  - `original-bf16`：`14.07 ms` → `lossless-bf16`：**`5.69 ms`（`2.481×`）** → `lossy-int8-dit`：`6.61 ms`（`0.861× vsLL`，142-SM Ada 上 `M=41` 小矩阵 INT8 量化开销大于 GEMM 收益）→ **`lossy-int4-dit`：`5.03 ms`（`2.811× vsOrig / 1.133× vsLL`，199 Hz）**。

### 4.2 Jetson AGX Thor（`SM11.0`, 20 SMs, `MAXN 1575 MHz`, `FP8 / MXFP8 / NVFP4`, torch 2.10+cu130）

- **无损 BF16 数值校验**：`cos = 0.9999974`、`max_abs = 0.015625`（与原版 BF16 严格一致）。
- **`pir2`（1-VLM + 1-DiT）**：
  - `original-bf16`：**`37.69 ms`**（Vision `11.50` + Lang `11.96` + DiT `14.16`）
  - `lossless-bf16`：**`26.80 ms`**（**`1.407×` `vsOrig`**；Vision `7.78` + Lang `8.47` + DiT `10.41`；Core `87.9%`，`Other = 0.03 ms`）
  - `lossy-fp8-all`（e4m3）：`19.86 ms`（`1.899× / 1.350× vsLL`）→ **`+mxfp8`：`19.17 ms`（`1.966× vsOrig / 1.398× vsLL`，残余 BF16 `0.18 ms`）**
  - **`lossy-fp4-all`（NVFP4 W4A4）**：**`14.27 ms`（`2.643× vsOrig / 1.879× vsLL`，70.1 Hz；Vision `5.58` + Lang `3.86` + DiT `4.73`，`Other = 0.02 ms`）**
- **`pir2_dit_hit`（缓存 VLM 下的单步流式 DiT 控制拍）**：
  - `original-bf16`：`14.32 ms` → `lossless-bf16`：**`10.37 ms`（`1.381×`，Core `93.0%`，`Other = 0.01 ms`）**
  - `lossy-fp8-dit`：e4m3 `7.34 ms`（`1.952× / 1.414× vsLL`）｜`+mxfp8` `7.24 ms`（`1.978× / 1.432× vsLL`）
  - **`lossy-fp4-dit`（NVFP4 W4A4）**：**`4.76 ms`（`3.014× vsOrig / 2.183× vsLL`，210 Hz；DiT GEMM 由 `9.15 → 3.14 ms`，Quant 仅 `0.34 ms`，在边缘端反超 142-SM Ada 的 `5.03 ms`）**。

### 4.3 Jetson AGX Orin（`SM8.7`, 16 SMs, `MAXN 1300.5 MHz`, `INT8 / INT4`, torch 2.8.0+cu126）

- **`pir2`（1-VLM + 1-DiT，`t0` 全面优于 `t2`）**：
  - `original-bf16`：**`118.79 ms`**（Vision `37.31` + Lang `41.05` + DiT `40.22`）
  - `lossless-bf16`：**`51.51 ms`**（**`2.306×` `vsOrig`**；Vision `18.38` + Lang `17.80` + DiT `15.16`；`BF16 GEMM = 41.73 ms`，`Other = 0.05 ms`）
  - `lossy-int8-all`（`t0`）：**`34.19 ms`**（`3.475× vsOrig / 1.507× vsLL`；`INT8 GEMM = 23.92 ms`，`Quant = 4.01 ms`，残余 BF16 `0.26 ms`）
  - **`lossy-int4-all`（`t0`）**：**`23.71 ms`（`5.010× vsOrig / 2.173× vsLL`，42.2 Hz；Vision `10.95` + Lang `5.62` + DiT `6.96`；`INT4 GEMM = 13.79 ms`，纯 GEMM 提速 `3.03×`，`Other = 0.06 ms`）**
- **`pir2_dit_hit`（缓存 VLM 下的单步流式 DiT 控制拍，`t2`）**：
  - `original-bf16`：`41.58 ms` → `lossless-bf16`：**`15.24 ms`（`2.727×`，`BF16 GEMM = 13.29 ms` 占 88.5%，`Other = 0.02 ms`）**
  - `lossy-int8-dit`：**`10.16 ms`（`4.094× vsOrig / 1.501× vsLL`）**
  - **`lossy-int4-dit`**：**`7.01 ms`（`5.932× vsOrig / 2.175× vsLL`，142.7 Hz；DiT GEMM 由 `13.29 → 4.15 ms`，提速 `3.20×`，`Quant = 0.87 ms`）**。

### 4.4 结论与验证边界

- **跨设备结论**：142-SM Ada 上 `lossless` CUDA Graph 与算子融合收益极大（`2.96×`），`INT4` 进一步压至 `11.38 ms / 5.03 ms`；20-SM Jetson AGX Thor 上 `MXFP8 / NVFP4` 带来 `1.40×–2.18×` `vsLossless` 增量（完整拍 `70.1 Hz`、DiT 缓存命中拍 `210 Hz`）；16-SM 带宽受限的 Jetson AGX Orin 上 `INT8 / INT4` 带来 `1.50×–2.18×` `vsLossless` 增量（完整拍 `23.71 ms / 42.2 Hz`、DiT 缓存命中拍 `7.01 ms / 142.7 Hz`），验证了边缘低 SM 硬件下小 `M` 线性量化可充分兑现带宽压缩收益。完整跨模型汇总见 [`docs/cross-device-inference-benchmarks.md`](./cross-device-inference-benchmarks.md)。
- **验证边界**：以上均为 `weights=random_init_timing_only` 合成基准时延与算子归因；有损量化（`INT8/INT4/FP8/MXFP8/NVFP4`）的真实权重动作误差与 LIBERO 闭环成功率须在真实检查点环境下另行验收。
