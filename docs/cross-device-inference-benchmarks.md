# 跨设备端到端推理延迟基准档案 / Cross-Device End-to-End Inference Benchmarks

本文档记录使用零权重、零仿真器入口 [bench_synthetic.py](../benchmarks/inference/bench_synthetic.py) 在不同 GPU 硬件上实测的**端到端模型前向推理延迟与加速比**，供跨设备横向对比与持续填表。

> **测量口径说明**：
> - 所有表项均采用**同架构随机初始化 BF16 权重 + 生产形状合成输入**（`weights: random_init_timing_only`），走本仓真实优化与融合算子代码（`optimize_cosmos` / `optimize_pi05`），只代表计算/访存延迟，**不代表已训练权重的动作数值精度或闭环任务成功率**。
> - 同时记录同步墙钟（`Wall`）与 `torch.cuda.Event` 纯 GPU 耗时（`GPU`）；`vsOrig` = `original / current`，`vsLossless` = `lossless / current`（基于 `GPU` 中位数）。
> - **`cosmos_robocasa` / `cosmos_libero`**（推荐主表）：完整动作推理路径 = **Wan2.1 3D VAE Encoder**（224×224，41 帧 / 33 帧；纯动作不跑 VAE Decoder）+ **28 层 2B DiT 5 步去噪**，零外部依赖（内置同架构纯 PyTorch [synthetic_wan_vae.py](../benchmarks/inference/synthetic_wan_vae.py)）。
> - **`cosmos_dit_robocasa` / `cosmos_dit_libero`**（DiT 消融对照）：仅 28 层 2B DiT 5 步去噪，不含 3D VAE，用于剥离 3D VAE 占比做 Amdahl 对照。
> - **`pi05`**：完整 PaliGemma-2B + Gemma-300M Action Expert 的 10 步去噪前向。

---

## 一、统一三协议定义

| 协议 (`--protocols`) | 含义 | Cosmos 完整动作策略 (`cosmos_*`) 开关 | π0.5 (`pi05`) 开关 |
| --- | --- | --- | --- |
| **`original`** | 完全原版 BF16，0 优化 | 无（完整 41/33 帧 3D VAE Encoder + 原版 DiT） | 无 |
| **`lossless`** | 仅有无损优化（BF16 融合 + CUDA Graph） | `vae_exact_prefix`（常量黑帧 0–4 缓存 + 精确 12/8 帧）, `vae_channels_last`（NDHWC + 零拷贝 `Resample` + 单遍 2D `RMS_norm+SiLU`）, `vae_spatial_padding`, `vae_norm_fusion`, `vae_silu_fusion`, `vae_cuda_graph`, `modulation`, `gated_residual`, `cuda_graph`, `adaln_batch`, `qk_norm_rope` | `flow_loop`, `mask_cache`, `rope`, `gated_residual`, `gelu_mul`, `norm`, `cuda_graph` |
| **`lossy`** | 无损基础上叠加不同挡位有损量化 | `INT8`（全 280 层）、渐进混合 `W4-T3 / W4-T6 / W4-T8`、`INT4`（全 280 层） + 量化融合（3D VAE 保持 BF16） | `INT8 text`、`INT8 text+expert`、`INT4 text` + `rmsnorm_quant` / 共享量化融合 |

---

## 二、标准复现与填表命令

在新设备上克隆本仓（仅需 `PyTorch + Triton + nvcc`，无需权重、`cosmos_policy`、`lerobot` 或仿真器），按架构设置 `TORCH_CUDA_ARCH_LIST`（A100=`8.0`、RTX 3090=`8.6`、AGX Orin=`8.7`、RTX 4090 / 6000 Ada=`8.9`、H100=`9.0`；Jetson AGX 请先执行 `sudo nvpmodel -m 0 && sudo jetson_clocks`）：

```bash
# 1. Cosmos-RoboCasa 完整动作策略（Wan2.1 3D VAE Encoder T=41 + DiT-2B 5 steps）
TORCH_CUDA_ARCH_LIST=<CC> MAX_JOBS=4 PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model cosmos_robocasa --gpu 0 --tactics 0 1 --tiers 3 6 8 \
  --warmup 3 --repeats 10 --output-dir runs/hw-bench/<device>-cosmos-robocasa

# 2. Cosmos-LIBERO 完整动作策略（Wan2.1 3D VAE Encoder T=33 + DiT-2B 5 steps）
TORCH_CUDA_ARCH_LIST=<CC> MAX_JOBS=4 PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model cosmos_libero --gpu 0 --tactics 0 1 --tiers 3 6 8 \
  --warmup 3 --repeats 10 --output-dir runs/hw-bench/<device>-cosmos-libero

# 3. PI0.5（PaliGemma-2B + Gemma-300M Expert, chunk=50, 10 steps）
TORCH_CUDA_ARCH_LIST=<CC> MAX_JOBS=4 PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model pi05 --gpu 0 --tactics 0 --warmup 3 --repeats 10 \
  --output-dir runs/hw-bench/<device>-pi05
```

> 如需额外做纯 DiT 消融对照（不含 3D VAE），将 `--model` 改为 `cosmos_dit_robocasa` 或 `cosmos_dit_libero` 即可。

跑完后直接将输出目录中 `summary.csv` / 终端表格填入下方对应硬件行即可。

---

## 三、跨设备横向对比总表（持续填表）

### 3.1 Cosmos-RoboCasa 完整动作策略（Wan2.1 3D VAE Encoder `T=41` + DiT-2B `T=11`, `5 steps`, `--attn-backend torch`）

| 设备 (SM / SMs) | 环境与备注 | `original` (ms) | `lossless` (ms / vsOrig) | `lossy-int8` (ms / vsOrig / vsLL) | `lossy-w4-t3` (ms / vsOrig) | `lossy-w4-t6` (ms / vsOrig) | `lossy-w4-t8` (ms / vsOrig) | `lossy-int4` (ms / vsOrig / vsLL) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 6000 Ada** (`SM8.9`, 142 SMs) | `tactic=1`, torch 2.7.0+cu128, 2026-12-03 *(见注1、注2)* | 689.71 | 493.60 (1.397×) | 331.92 (2.078× / 1.487×) | 321.68 (2.144×) | 308.21 (2.238×) | 275.15 (2.507×) | 260.20 (2.651× / 1.897×) |
| **Jetson AGX Orin** (`SM8.7`, 16 SMs) | *待测* | — | — | — | — | — | — | — |
| **RTX 3090** (`SM8.6`, 82 SMs) | *待测* | — | — | — | — | — | — | — |
| **RTX 4090** (`SM8.9`, 128 SMs) | *待测* | — | — | — | — | — | — | — |
| **A100** (`SM8.0`, 108 SMs) | *待测* | — | — | — | — | — | — | — |

### 3.2 Cosmos-LIBERO 完整动作策略（Wan2.1 3D VAE Encoder `T=33` + DiT-2B `T=9`, `5 steps`, `--attn-backend torch`）

| 设备 (SM / SMs) | 环境与备注 | `original` (ms) | `lossless` (ms / vsOrig) | `lossy-int8` (ms / vsOrig / vsLL) | `lossy-w4-t3` (ms / vsOrig) | `lossy-w4-t6` (ms / vsOrig) | `lossy-w4-t8` (ms / vsOrig) | `lossy-int4` (ms / vsOrig / vsLL) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 6000 Ada** (`SM8.9`, 142 SMs) | `tactic=1`, torch 2.7.0+cu128, 2026-12-03 *(见注1、注2)* | 616.51 | 452.46 (1.363×) | 296.70 (2.078× / 1.525×) | 287.65 (2.143×) | 275.00 (2.242×) | 242.46 (2.543×) | 227.46 (2.710× / 1.989×) |
| **Jetson AGX Orin** (`SM8.7`, 16 SMs) | *待测* | — | — | — | — | — | — | — |
| **RTX 3090** (`SM8.6`, 82 SMs) | *待测* | — | — | — | — | — | — | — |
| **RTX 4090** (`SM8.9`, 128 SMs) | *待测* | — | — | — | — | — | — | — |
| **A100** (`SM8.0`, 108 SMs) | *待测* | — | — | — | — | — | — | — |

### 3.3 π0.5（PaliGemma-2B + Gemma-300M Action Expert, `chunk=50`, `200 text tokens`, `10 steps`）

| 设备 (SM / SMs) | 环境与备注 | `original` (ms) | `lossless` (ms / vsOrig) | `lossy-int8-text` (ms / vsOrig / vsLL) | `lossy-int8-text+expert` (ms / vsOrig / vsLL) | `lossy-int4-text` (ms / vsOrig / vsLL) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **RTX 6000 Ada** (`SM8.9`, 142 SMs) | `tactic=0`, torch 2.7.1+cu126, 2026-12-03 *(见注1)* | 356.35 | 115.90 (3.075×) | 95.34 (3.738× / 1.216×) | 98.87 (3.604× / 1.172×) | 86.57 (4.116× / 1.339×) |
| **Jetson AGX Orin** (`SM8.7`, 16 SMs) | *待测* | — | — | — | — | — |
| **RTX 3090** (`SM8.6`, 82 SMs) | *待测* | — | — | — | — | — |
| **RTX 4090** (`SM8.9`, 128 SMs) | *待测* | — | — | — | — | — |
| **A100** (`SM8.0`, 108 SMs) | *待测* | — | — | — | — | — |

### 3.4 附录对照：Cosmos 纯 DiT 消融（不含 3D VAE，`--attn-backend torch`）

| 模型 / 设备 | 环境与备注 | `original` (ms) | `lossless` (ms / vsOrig) | `lossy-int8` (ms / vsOrig / vsLL) | `lossy-w4-t3` (ms / vsOrig) | `lossy-w4-t6` (ms / vsOrig) | `lossy-w4-t8` (ms / vsOrig) | `lossy-int4` (ms / vsOrig / vsLL) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RoboCasa DiT** (`T=11`) / **RTX 6000 Ada** | `tactic=1`, torch 2.7.0+cu128, 2026-12-03 | 485.38 | 446.68 (1.087×) | 284.35 (1.707× / 1.571×) | 274.17 (1.770×) | 260.04 (1.867×) | 227.52 (2.133×) | 212.61 (2.283× / 2.101×) |
| **LIBERO DiT** (`T=9`) / **RTX 6000 Ada** | `tactic=1`, torch 2.7.0+cu128, 2026-12-03 | 455.65 | 418.85 (1.088×) | 262.99 (1.733× / 1.593×) | 253.80 (1.795×) | 241.28 (1.888×) | 208.57 (2.185×) | 193.85 (2.351× / 2.161×) |

---

## 四、备注与测量说明

1. **注 1（2026-12-03 RTX 6000 Ada 记录条件）**：上述完整 Cosmos 实测使用 `--warmup 3 --repeats 10`（纯 DiT 与 π0.5 对照行使用 `--warmup 2 --repeats 5`），所有表项 `Wall` 与 `GPU` 偏差均 `< 0.1 ms`（完全消除 CPU 调度抖动）；测试期间 GPU 0 未锁频且同卡存在后台共享负载，故绝对毫秒值高于静载满频快照，但同一进程内的 `vsOrig` / `vsLossless` 相对加速比严格一致；后续在独享空卡或锁频条件下可补充新行对比。
2. **3D VAE Encoder 深度无损榨取实测（RTX 6000 Ada）**：
   - 对比主表（3.1 / 3.2）与纯 DiT 消融（3.4）可见：原版 41 帧（RoboCasa）/ 33 帧（LIBERO）3D VAE Encoder 分别耗时约 **204.5 ms / 161.0 ms**；
   - 第一代 17 帧前缀方案（`vae_condition_prefix` + 双遍 `vae_norm/silu`）将 VAE Encoder 降至约 **~81–83 ms**（完整策略 INT4 为 `295.80 ms / 274.89 ms`）；
   - 本版深度无损组合（`vae_exact_prefix` 缓存帧 0–4 恒定黑帧并精确截断至 RoboCasa 12 帧 / LIBERO 8 帧 + `vae_channels_last` 端到端 NDHWC 与零拷贝 `Resample` + 单遍 2D-tiled Triton `RMS_norm+SiLU` + `vae_spatial_padding` + `vae_cuda_graph`）将 VAE Encoder 进一步压降至约 **~47 ms（RoboCasa）/ ~33.6 ms（LIBERO）**（开启 `cudnn.benchmark=True` 独立测速可达 **38.07 ms / 26.27 ms**，其中 ~79% 为纯 cuDNN BF16 Tensor Core 3D 卷积），推动完整策略 `lossless` 达到 **`1.397× / 1.363×`**、`INT8` 突破 **`2.078× / 2.078×`**、`INT4` 达到 **`2.651× / 2.710×`**（相对 `lossless` 增量 **`1.897× / 1.989×`**）。
3. **关于 `lossy-int8-text+expert`**：在 142 SM 的 RTX 6000 Ada 上，π0.5 Action Expert（`M=50` 小矩阵）量化后略慢于保持 BF16（`98.87 ms` vs `95.34 ms`）；在显存带宽更窄的边缘端（如 Jetson AGX Orin）上该项预期表现不同，值得重点实测对比。
