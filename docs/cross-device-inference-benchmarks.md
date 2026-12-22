# 跨设备端到端推理延迟基准档案 / Cross-Device End-to-End Inference Benchmarks

本文档记录使用零权重、零仿真器入口 [bench_synthetic.py](../benchmarks/inference/bench_synthetic.py) 在不同 GPU 硬件上实测的**端到端模型前向推理延迟与加速比**，供跨设备横向对比与持续填表。

> **测量口径说明**：
> - 所有表项均采用**同架构随机初始化 BF16 权重 + 生产形状合成输入**（`weights: random_init_timing_only`），走本仓真实优化与融合算子代码（`optimize_cosmos` / `optimize_pi05` / `optimize_psi0` / `optimize_dynamicvla`），只代表计算/访存延迟，**不代表已训练权重的动作数值精度或闭环任务成功率**。
> - 同时记录同步墙钟（`Wall`）与 `torch.cuda.Event` 纯 GPU 耗时（`GPU`）；`vsOrig` = `original / current`，`vsLossless` = `lossless / current`（基于 `GPU` 中位数）。
> - **格式与硬件后端显式区分**：Ampere / Ada (`SM8.0–8.9`) 使用仓内 `ampere_ada` CUTLASS 对称整数后端（`INT8` / `INT4`，`cutlass_sm80_int{8,4}_s32_bf16`）；Blackwell / Jetson AGX Thor (`SM10.0–11.0`) 使用仓内 `blackwell` CUTLASS 浮点低精度后端（`FP8 E4M3` per-tensor、`MXFP8` block-32 UE8M0 与 `NVFP4 W4A4` block-16 E2M1），二者编码、scale 与硬件 Tensor Core 指令独立，不混称。
> - **`cosmos_dit_robocasa` / `cosmos_dit_libero`**：28 层 2B DiT 5 步去噪基准（完整含真实 Wan2.1 3D VAE 的实测见对应 checkpoint 入口）。
> - **`pi05`**：完整 PaliGemma-2B + Gemma-300M Action Expert 的 10 步去噪前向。
> - **`psi0` / `psi0_sonic`**：完整 Ψ₀（Qwen3-VL-2B Vision 24L + Language 28L + 6 层双流 Flow-Matching Action DiT 10 步去噪，36-D Decoupled-WBC 与 78-D SONIC 两档），内置纯 PyTorch [modeling_psi0.py](../src/robotics_bench/models/psi0/modeling_psi0.py)，零外部依赖；支持三阶段计时（`Vision` / `Lang` / `DiT`）与 `--profile` 算子分类 breakdown。
- **`pir2` / `pir2_dit_hit`**：完整 πR²（GR00T-N1.7-LIBERO：Qwen3-VL 24L Vision + 16L Language + 4L `vl_self_attention` + 32L `AlternateVLDiT` 1-step 流式策略，以及缓存 VLM 的 `pir2_dit_hit` 稳态控制拍），内置纯 PyTorch [modeling_pir2.py](../src/robotics_bench/models/pir2/modeling_pir2.py)，零外部依赖；详细代码地图见 [pir2-lossless-optimization.md](./pir2-lossless-optimization.md)。
> - **`dynamicvla`**：完整 DynamicVLA（FastViT 512×512 + Qwen2-0.5B 16L + 16L Action Expert，chunk=50，10 步去噪）。

---

## 一、统一三协议定义

| 协议 (`--protocols`) | 含义 | Cosmos 完整动作策略 (`cosmos_*`) 开关 | π0.5 (`pi05`) 开关 | Ψ₀ (`psi0` / `psi0_sonic`) 开关 | DynamicVLA (`dynamicvla`) 开关 |
| --- | --- | --- | --- | --- | --- |
| **`original`** | 完全原版 BF16，0 优化 | 无（完整 41/33 帧 3D VAE Encoder + 原版 DiT） | 无 | 无（原生 Vision 24L + GQA Language 28L + 6L 双流 DiT 10 步） | 无 |
| **`lossless`** | 仅有无损优化（BF16 融合 + CUDA Graph） | `vae_exact_prefix`, `vae_channels_last`, `vae_spatial_padding`, `vae_norm_fusion`, `vae_silu_fusion`, `vae_cuda_graph`, `modulation`, `gated_residual`, `cuda_graph`, `adaln_batch`, `qk_norm_rope` | `flow_loop`, `mask_cache`, `rope`, `gated_residual`, `gelu_mul`, `norm`, `cuda_graph` | `projection_fusion`, `condition_cache`, `rope`, `modulation`, `gated_residual`, `fused_swiglu`, `fused_residual_rmsnorm`, `cuda_graph` | `cuda_graph`（10 步 flow 循环图捕获） |
| **`lossy`** | 无损基础上叠加不同挡位有损量化（与 INT 统一四规则接口） | Ampere/Ada: `INT8` / `W4-T{3,6,8}` / `INT4`；Blackwell/Thor: `FP8 (e4m3 / +mxfp8)` / `NVFP4 (W4A4)` + `modulation_quant` / `norm_modulation_quant` / `residual_norm_modulation_quant` / `activation_quant_fusion` / `shared_quant`（3D VAE 保持 BF16） | Ampere/Ada: `INT8 text / text+expert` / `INT4 text`；Blackwell/Thor: `FP8 (e4m3 / +mxfp8)` / `NVFP4 (W4A4)` `text / text+expert` + `projection_fusion` + `rmsnorm_quant` + 零拷贝 `activation_quant_fusion` | `vlm`（Vision 104 + Text 196）、`vlm+obs`（+ DiT obs `M=111`）、`all`（全 369 层），支持 `INT8/INT4` 与 `FP8/MXFP8/NVFP4` 全边界融合 PreQuant（含 Vision `4304→4320` 对齐填充与硬件 `cvt.rn.satfinite.e2m1x2.f32`） | `text` / `text+expert`（`INT8/INT4` 与 `FP8/MXFP8/NVFP4`）+ `rmsnorm_quant` + `silu_mul_quant` + `shared_quant` + `cuda_graph` |

---

## 二、当前计时入口与历史范围

[当前入口对照表](../benchmarks/inference/README.md#choosing-a-workload-for-a-new-device)列出了免权重计时范围。第 3.1、3.2 节的 Cosmos 完整策略结果来自历史版本。新的[独立计时脚本](../benchmarks/inference/latency.md)计量模型前向，包含条件掩码和状态注入，排除动作提取与 CPU 回传，需与历史数字分开记录。下方 Cosmos 命令只测 DiT，结果归入第 3.7 节。

第 3.6 节的 DynamicVLA 使用单图和 50 动作配置。DOM 的双相机、双帧、20 动作策略请用[跨设备模型前向计时](../benchmarks/dynamic/dynamicvla_dom/README.md#profile-latency)，两者分开记录。

### 2.1 Ampere / Ada (`SM8.0–8.9`，INT8 / INT4)

按架构设置 `TORCH_CUDA_ARCH_LIST`（A100=`8.0`、RTX 3090=`8.6`、AGX Orin=`8.7`、RTX 4090 / 6000 Ada=`8.9`；Jetson AGX 请先执行 `sudo nvpmodel -m 0 && sudo jetson_clocks`）：

```bash
# 1. Cosmos 纯 DiT，LIBERO 使用 cosmos_dit_libero
CC=8.7
device=agx-orin
TORCH_CUDA_ARCH_LIST="$CC" MAX_JOBS=4 PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model cosmos_dit_robocasa --gpu 0 --tactics 0 1 --tiers 3 6 8 \
  --warmup 3 --repeats 10 --output-dir runs/hw-bench/"$device"-cosmos-dit-robocasa

# 2. PI0.5，旧版 DynamicVLA 预设使用 dynamicvla
TORCH_CUDA_ARCH_LIST="$CC" MAX_JOBS=4 PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model pi05 --gpu 0 --tactics 0 --warmup 3 --repeats 10 \
  --output-dir runs/hw-bench/"$device"-pi05

# 3. Ψ₀（36-D 用 psi0，78-D SONIC 用 psi0_sonic）
TORCH_CUDA_ARCH_LIST="$CC" MAX_JOBS=4 PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model psi0 --gpu 0 --tactics 2 --warmup 3 --repeats 10 --profile \
  --output-dir runs/hw-bench/"$device"-psi0

# 4. πR²（完整 1V+1D 用 pir2，缓存 VLM 稳态 DiT 控制拍用 pir2_dit_hit）
TORCH_CUDA_ARCH_LIST="$CC" MAX_JOBS=4 PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model pir2 --gpu 0 --tactics 2 --warmup 3 --repeats 10 --profile \
  --output-dir runs/hw-bench/"$device"-pir2
```

### 2.2 Blackwell / Jetson AGX Thor (`SM10.0–11.0`，FP8 E4M3 / MXFP8 / NVFP4 W4A4)

先构建仓内 Blackwell CUTLASS 扩展（`--backend core` 一次编译 `fp8`、`fp4`、`mxfp8`）；若 Triton 内置 `ptxas-blackwell` 尚不支持 `sm_110a`，请显式指向本机 CUDA Toolkit 的 `ptxas`：

```bash
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export TRITON_PTXAS_PATH=$CUDA_HOME/bin/ptxas
export TRITON_PTXAS_BLACKWELL_PATH=$CUDA_HOME/bin/ptxas

python tools/build_blackwell.py --backend core \
  --cutlass-root /path/to/cutlass4x --arch 11.0a

# 运行默认 FP8 (cutlass_e4m3) + NVFP4 (W4A4) 全协议基准与算子 profile
PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model psi0 --protocols original lossless lossy --precisions fp8 fp4 \
  --warmup 3 --repeats 10 --profile --output-dir runs/hw-bench/thor-psi0

# πR²（完整 1V+1D 与 DiT Cache-HIT）
PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model pir2 --protocols original lossless lossy --precisions fp8 fp4 \
  --warmup 3 --repeats 10 --profile --output-dir runs/hw-bench/thor-pir2
PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model pir2_dit_hit --protocols original lossless lossy --precisions fp8 fp4 \
  --warmup 3 --repeats 10 --profile --output-dir runs/hw-bench/thor-pir2-dit-hit

# 可选：开启单遍 MXFP8 prefill（M >= 128 自动走 block-32 MXFP8，对大 M 如 Cosmos DiT 收益显著）
ROBOTICS_FP8_PREFILL_MXFP8_ROLES=all PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model cosmos_dit_robocasa --protocols lossy --precisions fp8 \
  --warmup 3 --repeats 10 --profile --output-dir runs/hw-bench/thor-cosmos-dit-robocasa-mxfp8
```

---

## 三、跨设备横向对比总表（持续填表）

### 3.1 Cosmos-RoboCasa 完整动作策略（Wan2.1 3D VAE Encoder `T=41` + DiT-2B `T=11`, `5 steps`, `--attn-backend torch`）

| 设备 (SM / SMs) | 量化后端与备注 | `original` (ms) | `lossless` (ms / vsOrig) | 8-bit (`INT8` / `FP8`) (ms / vsOrig / vsLL) | 混合档 (`W4-T3/T6/T8` 或 `MXFP8`) | 4-bit (`INT4` / `NVFP4`) (ms / vsOrig / vsLL) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| **RTX 6000 Ada** (`SM8.9`, 142 SMs) | `INT8/INT4` (`t1`), torch 2.7.0+cu128, 2026-12-03 *(注1)* | 689.71 | 493.60 (1.397×) | 331.92 (2.078× / 1.487×) | T3: 321.68 / T6: 308.21 / T8: 275.15 | 260.20 (2.651× / 1.897×) |
| **Jetson AGX Thor** (`SM11.0`, 20 SMs) | `FP8/MXFP8/NVFP4`, MAXN 1575MHz, torch 2.10+cu130, 2026-12-04 | 1720.31 | 696.22 (2.471×) | e4m3: 671.22 (2.563× / 1.037×) | **+mxfp8: 577.89 (2.977× / 1.205×)** | **524.51 (3.280× / 1.327×)** |
| **Jetson AGX Orin** (`SM8.7`, 16 SMs) | `INT8/INT4` (`t0`), MAXN 1300.5MHz, torch 2.8.0+cu126, 2026-12-04 | 3162.09 | 2064.79 (1.531×) | 1607.43 (1.967× / 1.285×) | T3: 1539.34 / T6: 1441.03 / T8: 1226.63 | **1142.86 (2.767× / 1.807×)** |
| **RTX 3090** (`SM8.6`, 82 SMs) | *待测* | — | — | — | — | — |
| **RTX 4090** (`SM8.9`, 128 SMs) | *待测* | — | — | — | — | — |
| **A100** (`SM8.0`, 108 SMs) | *待测* | — | — | — | — | — |

### 3.2 Cosmos-LIBERO 完整动作策略（Wan2.1 3D VAE Encoder `T=33` + DiT-2B `T=9`, `5 steps`, `--attn-backend torch`）

| 设备 (SM / SMs) | 量化后端与备注 | `original` (ms) | `lossless` (ms / vsOrig) | 8-bit (`INT8` / `FP8`) (ms / vsOrig / vsLL) | 混合档 (`W4-T3/T6/T8` 或 `MXFP8`) | 4-bit (`INT4` / `NVFP4`) (ms / vsOrig / vsLL) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| **RTX 6000 Ada** (`SM8.9`, 142 SMs) | `INT8/INT4` (`t1`), torch 2.7.0+cu128, 2026-12-03 *(注1)* | 616.51 | 452.46 (1.363×) | 296.70 (2.078× / 1.525×) | T3: 287.65 / T6: 275.00 / T8: 242.46 | 227.46 (2.710× / 1.989×) |
| **Jetson AGX Thor** (`SM11.0`, 20 SMs) | `FP8/MXFP8/NVFP4`, MAXN 1575MHz, torch 2.10+cu130, 2026-12-04 | 1376.92 | 581.95 (2.366×) | e4m3: 530.19 (2.597× / 1.098×) | **+mxfp8: 459.37 (2.997× / 1.267×)** | **410.24 (3.356× / 1.419×)** |
| **Jetson AGX Orin** (`SM8.7`, 16 SMs) | `INT8/INT4` (`t0`), MAXN 1300.5MHz, torch 2.8.0+cu126, 2026-12-04 | 2551.45 | 1628.05 (1.567×) | 1246.75 (2.046× / 1.306×) | T3: 1195.29 / T6: 1122.85 / T8: 954.38 | **887.63 (2.874× / 1.834×)** |

### 3.3 π0.5（PaliGemma-2B + Gemma-300M Action Expert, `chunk=50`, `200 text tokens`, `10 steps`）

| 设备 (SM / SMs) | 量化后端与备注 | `original` (ms) | `lossless` (ms / vsOrig) | 8-bit `text` (ms / vsOrig / vsLL) | 8-bit `text+expert` (ms / vsOrig / vsLL) | 4-bit `text` (ms / vsOrig / vsLL) | 4-bit `text+expert` (ms / vsOrig / vsLL) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 6000 Ada** (`SM8.9`, 142 SMs) | `INT8/INT4` (`t0`), torch 2.7.1+cu126, 2026-12-03 *(注1)* | 356.35 | 115.90 (3.075×) | 95.34 (3.738× / 1.216×) | 98.87 (3.604× / 1.172×) | **86.57 (4.116× / 1.339×)** | — *(注3)* |
| **Jetson AGX Thor** (`SM11.0`, 20 SMs) | `FP8 (e4m3 / +mxfp8)` & `NVFP4`, MAXN, 2026-12-04 | 232.15 | 159.56 (1.455×) | e4m3: 149.29 (1.069×)<br>mxfp8: 142.94 (1.116×) | e4m3: 134.40 (1.187×)<br>**mxfp8: 127.79 (1.817× / 1.249×)** | 136.76 (1.697× / 1.167×) | **113.80 (2.040× / 1.402×)** |
| **Jetson AGX Orin** (`SM8.7`, 16 SMs) | `INT8/INT4` (`t0`), MAXN 1300.5MHz, torch 2.8.0+cu126, 2026-12-04 | 896.66 | 435.27 (2.060×) | 321.19 (2.792× / 1.355×) | **303.59 (2.954× / 1.434×)** | **267.34 (3.354× / 1.628×)** | — *(注3)* |

### 3.4 Ψ₀（Qwen3-VL-2B + 6L 双流 Flow-Matching Action DiT，`308` patches / `110` text tokens / `chunk=30` / `10 steps`）

| 模型 / 设备 (SM / SMs) | 量化后端与备注 | `original` (ms) | `lossless` (ms / vsOrig) | 8-bit `vlm` (ms / vsLL) | 8-bit `vlm+obs` (ms / vsLL) | 8-bit `all` (ms / vsOrig / vsLL) | 4-bit `vlm` (ms / vsLL) | 4-bit `vlm+obs` (ms / vsLL) | 4-bit `all` (ms / vsOrig / vsLL) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`psi0` (36-D)** / **RTX 6000 Ada** (`SM8.9`, 142 SMs) | `INT8/INT4` (`t2`), 空闲 GPU 0, 2026-12-04 | 104.65 | 34.82 (3.005×) | 31.04 (1.122×) | 28.96 (1.203×) | 28.39 (3.686× / 1.227×) | 28.76 (1.211×) | 24.11 (1.444×) | **21.02** (**4.978× / 1.656×**) |
| **`psi0` (36-D)** / **Jetson AGX Thor** (`SM11.0`, 20 SMs) | `FP8 (+mxfp8) / NVFP4`, MAXN, 2026-12-04 | 85.54 | 57.27 (1.494×) | e4m3: 48.90<br>mx: 48.38 (1.184×) | e4m3: 43.77<br>mx: 43.34 (1.321×) | e4m3: 37.13 (1.542×)<br>**mx: 36.81 (2.324× / 1.556×)** | 44.55 (1.285×) | 35.49 (1.614×) | **24.51** (**3.490× / 2.337×**) |
| **`psi0` (36-D)** / **Jetson AGX Orin** (`SM8.7`, 16 SMs) | `INT8/INT4` (`t0`), MAXN 1300.5MHz, 2026-12-04 | 264.33 | 98.31 (2.689×) | 80.91 (1.215×) | 67.19 (1.463×) | **57.39** (**4.606× / 1.713×**) | 73.18 (1.343×) | 53.69 (1.831×) | **38.15** (**6.929× / 2.577×**) |
| **`psi0_sonic` (78-D)** / **RTX 6000 Ada** (`SM8.9`, 142 SMs) | `INT8/INT4` (`t2`), 空闲 GPU 0, 2026-12-04 | 147.89 *(注4)* | 34.76 (4.254×) | 31.14 (1.116×) | 28.97 (1.200×) | 28.48 (5.193× / 1.221×) | 28.74 (1.209×) | 24.21 (1.436×) | **21.11** (**7.005× / 1.647×**) |
| **`psi0_sonic` (78-D)** / **Jetson AGX Thor** (`SM11.0`, 20 SMs) | `FP8 (e4m3) / NVFP4`, MAXN, 2026-12-04 | 85.43 | 57.45 (1.487×) | 49.00 (1.173×) | 43.92 (1.308×) | 37.25 (2.293× / 1.542×) | 44.40 (1.294×) | 35.48 (1.619×) | **24.96** (**3.423× / 2.302×**) |
| **`psi0_sonic` (78-D)** / **Jetson AGX Orin** (`SM8.7`, 16 SMs) | `INT8/INT4` (`t0`), MAXN 1300.5MHz, 2026-12-04 | 274.50 | 98.19 (2.796×) | 80.79 (1.215×) | 67.14 (1.462×) | **57.29** (**4.791× / 1.714×**) | 73.14 (1.343×) | 53.56 (1.833×) | **37.96** (**7.232× / 2.587×**) |

**Ψ₀ (36-D) 分阶段与算子分类实测 Breakdown（Ada vs Thor vs Orin，`--profile`）**：

| 设备 / 挡位 | Vision (ms) | Lang (ms) | DiT 10步 (ms) | BF16 GEMM | 低精度 GEMM | Conv | Attn | Quant/Pack | Norm/RoPE | Elem | Copy | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ada** `lossless-bf16` | 6.88 | 7.46 | 20.38 | 24.01 | 0.00 | 1.26 | 2.50 | 0.00 | 2.89 | 2.61 | 1.21 | 0.06 |
| **Ada** `lossy-int8-all` | 5.49 | 5.10 | 17.73 | 0.26 | 16.86 (INT8) | 1.26 | 2.49 | 5.87 | 0.78 | 0.54 | 0.21 | 0.05 |
| **Ada** `lossy-int4-all` | 4.68 | 3.58 | 12.69 | 0.26 | 10.33 (INT4) | 1.26 | 2.49 | 5.06 | 0.78 | 0.54 | 0.21 | 0.06 |
| **Thor** `lossless-bf16` | 7.53 | 15.55 | 34.20 | 47.71 | 0.00 | 0.62 | 2.38 | 0.00 | 3.57 | 3.09 | 0.98 | 0.04 |
| **Thor** `lossy-fp8-all` (e4m3) | 5.73 | 8.89 | 22.50 | 0.23 | 26.51 (FP8) | 0.63 | 2.29 | 5.13 | 1.83 | 1.02 | 0.16 | 0.04 |
| **Thor** `lossy-fp8-all` (+mxfp8) | 5.36 | 8.93 | 22.49 | 0.23 | 26.53 (FP8/MX) | 0.62 | 2.29 | 4.78 | 1.83 | 1.01 | 0.16 | 0.04 |
| **Thor** `lossy-fp4-all` (NVFP4) | **4.62** | **5.61** | **14.24** | **0.23** | **16.02 (NVFP4)** | **0.62** | **2.26** | **3.39** | **1.82** | **0.38** | **0.15** | **0.04** |
| **Orin** `lossless-bf16` | 15.70 | 26.28 | 56.27 | 81.32 | 0.00 | 0.94 | 3.03 | 0.00 | 6.46 | 5.53 | 1.48 | 0.10 |
| **Orin** `lossy-int8-all` (`t0`) | 10.85 | 13.64 | 32.84 | 0.26 | 41.65 (INT8) | 0.91 | 3.02 | 7.62 | 3.34 | 0.82 | 0.29 | 0.10 |
| **Orin** `lossy-int4-all` (`t0`) | **8.30** | **8.47** | **21.32** | **0.24** | **23.57 (INT4)** | **0.91** | **3.01** | **6.97** | **2.91** | **0.82** | **0.28** | **0.10** |

### 3.5 πR²（GR00T-N1.7-LIBERO：Qwen3-VL 24V+16L + 4L VLSA + 32L `AlternateVLDiT`，`H=40`，1-step 流式）

| 模型 / 设备 (SM / SMs) | 量化后端与备注 | `original` (ms) | `lossless` (ms / vsOrig) | 8-bit `vlm` (ms / vsLL) | 8-bit `dit` (ms / vsLL) | 8-bit `all` (ms / vsOrig / vsLL) | 4-bit `vlm` (ms / vsLL) | 4-bit `dit` (ms / vsLL) | 4-bit `all` (ms / vsOrig / vsLL) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`pir2` (1V+1D)** / **RTX 6000 Ada** (`SM8.9`, 142 SMs) | `INT8/INT4` (`t2`), 空闲 GPU 0, 2026-12-04 | 54.47 | 18.39 (2.964×) | 14.47 (1.271×) | 19.28 (0.954×) | 15.44 (3.534× / 1.192×) | 12.29 (1.499×) | 17.55 (1.047×) | **11.38 (4.798× / 1.619×)** |
| **`pir2` (1V+1D)** / **Jetson AGX Thor** (`SM11.0`, 20 SMs) | `FP8 (+mxfp8) / NVFP4`, MAXN 1575MHz, torch 2.10+cu130, 2026-12-04 | 37.69 | 26.80 (1.407×) | e4m3: 23.12<br>mx: 21.99 (1.219×) | e4m3: 23.70<br>mx: 23.68 (1.132×) | e4m3: 19.86 (1.350×)<br>**mx: 19.17 (1.966× / 1.398×)** | 19.88 (1.348×) | 21.20 (1.264×) | **14.27 (2.643× / 1.879×)** |
| **`pir2` (1V+1D)** / **Jetson AGX Orin** (`SM8.7`, 16 SMs) | `INT8/INT4` (`t0`), MAXN 1300.5MHz, torch 2.8.0+cu126, 2026-12-04 | 118.79 | 51.51 (2.306×) | 39.15 (1.316×) | 46.47 (1.109×) | **34.19 (3.475× / 1.507×)** | 31.92 (1.614×) | 43.32 (1.189×) | **23.71 (5.010× / 2.173×)** |
| **`pir2_dit_hit` (DiT Hit)** / **RTX 6000 Ada** (`SM8.9`, 142 SMs) | `INT8/INT4` (`t2`), 空闲 GPU 0, 2026-12-04 | 14.07 | 5.69 (2.481×) | — | 6.61 (0.861×) | — | — | **5.03 (2.811× / 1.133×)** | — |
| **`pir2_dit_hit` (DiT Hit)** / **Jetson AGX Thor** (`SM11.0`, 20 SMs) | `FP8 (+mxfp8) / NVFP4`, MAXN 1575MHz, torch 2.10+cu130, 2026-12-04 | 14.32 | 10.37 (1.381×) | — | e4m3: 7.34 (1.414×)<br>**mx: 7.24 (1.978× / 1.432×)** | — | — | **4.76 (3.014× / 2.183×)** | — |
| **`pir2_dit_hit` (DiT Hit)** / **Jetson AGX Orin** (`SM8.7`, 16 SMs) | `INT8/INT4` (`t2`), MAXN 1300.5MHz, torch 2.8.0+cu126, 2026-12-04 | 41.58 | 15.24 (2.727×) | — | **10.16 (4.094× / 1.501×)** | — | — | **7.01 (5.932× / 2.175×)** | — |

**πR² 分阶段与算子分类实测 Breakdown（Ada vs Thor vs Orin，`--profile`）**：

| 设备 / 模型 / 挡位 | Vision (ms) | Lang (ms) | DiT 1步 (ms) | BF16 GEMM | 低精度 GEMM | Conv | Attn | Quant/Pack | Norm/RoPE | Elem | Copy | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ada** `pir2` `lossless-bf16` | 7.01 | 5.55 | 5.57 | 13.55 | 0.00 | 0.67 | 1.55 | 0.00 | 0.82 | 0.67 | 0.54 | 0.02 |
| **Ada** `pir2` `lossy-int8-all` | 5.09 | 3.63 | 6.46 | 0.12 | 8.92 (INT8) | 0.68 | 1.54 | 2.40 | 0.41 | 0.34 | 0.30 | 0.02 |
| **Ada** `pir2` `lossy-int4-all` | 3.99 | 2.43 | 4.77 | 0.11 | 5.38 (INT4) | 0.68 | 1.54 | 2.15 | 0.41 | 0.34 | 0.29 | 0.02 |
| **Thor** `pir2` `lossless-bf16` | 7.78 | 8.47 | 10.41 | 21.31 | 0.00 | 0.79 | 1.47 | 0.00 | 1.16 | 1.31 | 0.76 | 0.03 |
| **Thor** `pir2` `lossy-fp8-all` (+mxfp8) | 6.40 | 5.36 | 7.29 | 0.18 | 12.39 (FP8/MX) | 0.80 | 1.47 | 2.76 | 0.46 | 0.70 | 0.31 | 0.03 |
| **Thor** `pir2` `lossy-fp4-all` (NVFP4) | **5.58** | **3.86** | **4.73** | **0.19** | **8.10 (NVFP4)** | **0.79** | **1.47** | **2.35** | **0.53** | **0.40** | **0.29** | **0.02** |
| **Orin** `pir2` `lossless-bf16` | 18.38 | 17.80 | 15.16 | 41.73 | 0.00 | 1.26 | 1.76 | 0.00 | 2.75 | 2.76 | 1.09 | 0.05 |
| **Orin** `pir2` `lossy-int8-all` (`t0`) | 14.79 | 9.08 | 10.14 | 0.26 | 23.92 (INT8) | 1.26 | 1.78 | 4.01 | 1.36 | 0.86 | 0.49 | 0.06 |
| **Orin** `pir2` `lossy-int4-all` (`t0`) | **10.95** | **5.62** | **6.96** | **0.26** | **13.79 (INT4)** | **1.26** | **1.77** | **3.76** | **1.25** | **0.85** | **0.49** | **0.06** |
| **Ada** `pir2_dit_hit` `lossless-bf16` | 0.01 | 0.01 | 5.57 | 3.90 | 0.00 | 0.00 | 0.67 | 0.00 | 0.21 | 0.26 | 0.28 | 0.01 |
| **Ada** `pir2_dit_hit` `lossy-int4-dit` | 0.01 | 0.01 | 4.90 | 0.11 | 2.20 (INT4) | 0.00 | 0.65 | 0.92 | 0.21 | 0.17 | 0.26 | 0.01 |
| **Thor** `pir2_dit_hit` `lossless-bf16` | 0.01 | 0.01 | 10.32 | 9.15 | 0.00 | 0.00 | 0.48 | 0.00 | 0.15 | 0.27 | 0.29 | 0.01 |
| **Thor** `pir2_dit_hit` `lossy-fp8-dit` (e4m3) | 0.01 | 0.01 | 7.29 | 0.16 | 5.19 (FP8) | 0.00 | 0.50 | 0.79 | 0.09 | 0.25 | 0.26 | 0.01 |
| **Thor** `pir2_dit_hit` `lossy-fp4-dit` (NVFP4) | **0.01** | **0.01** | **4.71** | **0.16** | **3.14 (NVFP4)** | **0.00** | **0.48** | **0.34** | **0.07** | **0.15** | **0.24** | **0.01** |
| **Orin** `pir2_dit_hit` `lossless-bf16` | 0.02 | 0.02 | 15.16 | 13.29 | 0.00 | 0.00 | 0.63 | 0.00 | 0.26 | 0.46 | 0.35 | 0.02 |
| **Orin** `pir2_dit_hit` `lossy-int8-dit` (`t2`) | 0.02 | 0.02 | 10.07 | 0.25 | 7.18 (INT8) | 0.00 | 0.64 | 0.97 | 0.26 | 0.18 | 0.35 | 0.02 |
| **Orin** `pir2_dit_hit` `lossy-int4-dit` (`t2`) | **0.02** | **0.02** | **6.92** | **0.25** | **4.15 (INT4)** | **0.00** | **0.63** | **0.87** | **0.20** | **0.18** | **0.35** | **0.02** |

### 3.6 DynamicVLA（FastViT 512×512 + Qwen2-0.5B 16L + 16L Action Expert, `chunk=50`, `10 steps`）

| 设备 (SM / SMs) | 量化后端与备注 | `original` (ms) | `lossless` (ms / vsOrig) | 8-bit `text` (ms / vsLL) | 8-bit `text+expert` (ms / vsOrig / vsLL) | 4-bit `text` (ms / vsLL) | 4-bit `text+expert` (ms / vsOrig / vsLL) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 6000 Ada** (`SM8.9`, 142 SMs) | `INT8/INT4` (`t0`), torch 2.8.0+cu129, 2026-12-04 *(共享 GPU 0)* | 353.86 | 161.19 (2.195×) | 169.73 (0.950×) | 159.80 (2.214× / 1.009×) | 166.54 (0.968×) | **150.21 (2.356× / 1.073×)** |
| **Jetson AGX Thor** (`SM11.0`, 20 SMs) | `FP8 (+mxfp8) / NVFP4`, MAXN, 2026-12-04 | 171.36 | 72.72 (2.356×) | e4m3: 77.23<br>mx: 71.74 (1.014×) | e4m3: 75.65<br>**mx: 70.10 (2.445× / 1.037×)** | 76.80 (0.947×) | **70.56 (2.429× / 1.031×)** |

### 3.7 附录对照：Cosmos 纯 DiT 消融（不含 3D VAE，`--attn-backend torch`）

| 模型 / 设备 | 量化后端与备注 | `original` (ms) | `lossless` (ms / vsOrig) | 8-bit (`INT8` / `FP8`) (ms / vsOrig / vsLL) | 混合档 (`W4-T3/T6/T8` 或 `MXFP8`) | 4-bit (`INT4` / `NVFP4`) (ms / vsOrig / vsLL) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| **RoboCasa DiT** (`T=11`) / **RTX 6000 Ada** | `INT8/INT4` (`t1`), torch 2.7.0+cu128, 2026-12-03 | 485.38 | 446.68 (1.087×) | 284.35 (1.707× / 1.571×) | T3: 274.17 / T6: 260.04 / T8: 227.52 | 212.61 (2.283× / 2.101×) |
| **RoboCasa DiT** (`T=11`) / **Jetson AGX Thor** | `FP8/MXFP8/NVFP4`, MAXN, 2026-12-04 | 1159.78 | 621.30 (1.867×) | e4m3: 595.19 (1.949× / 1.044×) | **+mxfp8: 503.33 (2.304× / 1.234×)** | **445.88 (2.601× / 1.393×)** |
| **LIBERO DiT** (`T=9`) / **RTX 6000 Ada** | `INT8/INT4` (`t1`), torch 2.7.0+cu128, 2026-12-03 | 455.65 | 418.85 (1.088×) | 262.99 (1.733× / 1.593×) | T3: 253.80 / T6: 241.28 / T8: 208.57 | 193.85 (2.351× / 2.161×) |
| **LIBERO DiT** (`T=9`) / **Jetson AGX Thor** | `FP8/MXFP8/NVFP4`, MAXN, 2026-12-04 | 924.64 | 519.77 (1.779×) | e4m3: 470.87 (1.964× / 1.104×) | **+mxfp8: 399.96 (2.312× / 1.300×)** | **350.03 (2.642× / 1.485×)** |

---

## 四、Ada vs Thor vs AGX Orin 三设备关键发现与 Roofline 对比

1. **小/中 batch 访存密集模型（Ψ₀、`pi05` Action Expert）：边缘低 SM 卡（Orin 16 SM / Thor 20 SM）的量化增量加速比大幅高于 142-SM Ada**：
   - **Ψ₀ (`M=30/110/111/308`，极端访存受限)**：
     - **AGX Orin (`SM8.7`, 16 SM, 204.8 GB/s)**：`lossless → INT8-all` 达 **`1.713×`**（`57.39 ms`），`lossless → INT4-all` 达 **`2.577×`**（`38.15 ms`，26.2 Hz，`vsOrig` 高达 **`6.929×`**！），纯 GEMM 由 `81.32 → 23.57 ms`（**3.45×**，贴近 4× 权重字节压缩物理极限）；且 16 SM 上 `t0 (64×128)` 全面优于 `t2 (64×64)`。
     - **AGX Thor (`SM11.0`, 20 SM, ~273 GB/s)**：`lossless → FP8/MXFP8` 达 **`1.556×`**，`lossless → NVFP4` 达 **`2.337×`**（`24.51 ms`，40.8 Hz），GEMM 提速 `2.98×`（`47.71 → 16.02 ms`）。
     - **三卡 Roofline 物理印证**：Ψ₀ 全部落在脊点左侧，Thor 相对 Orin 的延迟比（`1.55–1.71×`）严格贴合二者内存带宽比（`273 / 204.8 = 1.33×`）加非 GEMM 优势；而 142-SM Ada 在 `M=30` 上大量 SM 空转（有效带宽利用率仅 ~28%），故 Ada INT4 `vsLossless` 仅 `1.656×`（`21.02 ms`）。
   - **π0.5 Action Expert (`M=50`)**：在 142-SM Ada 上量化 Expert 反而变慢（`95.34 → 98.87 ms`），但在低 SM 边缘卡上均带来稳定净收益——**AGX Orin** INT8 `text+expert` 较 `text` 净省 **17.6 ms**（`321.19 → 303.59 ms`，`1.434× vsLL`；INT4 `text` 压至 `267.34 ms`），**Thor** NVFP4 `text+expert` 较 `text` 再省 **23 ms**（`136.76 → 113.80 ms`）。
2. **大序列 Compute + Attention 重负载模型（Cosmos DiT `M=1764/2156`）：越过脊点回归算力比**：
   - 在大 `M` 算力受限区间，三卡差距立刻回归标称算力比：Cosmos-RoboCasa 4-bit 在 **Ada (`260.2 ms`) / Thor (`524.5 ms`) / Orin (`1142.9 ms`)** 呈约 `1 : 2.0 : 4.4` 比例；Orin 上 `INT4-t0` 仍将 RoboCasa/LIBERO 压至 `1142.86 / 887.63 ms`（`2.767× / 2.874× vsOrig`，`1.807× / 1.834× vsLL`），且 `t0 (64×128)` 较 `t1 (128×128)` 快 ~108 ms。
   - 在 Thor 上，Cosmos 3D VAE Encoder 无损达 **7.39×**（`553.5 → 74.9 ms`）；DiT 开启**单遍 `MXFP8`** 相对 2-pass `e4m3` 省下 **-93.3 ms / -70.8 ms**，`NVFP4` 将 DiT GEMM 提速 **2.89×**（`279.3 → 96.5 ms`）。
3. **视觉主干占主导的轻量 VLA（DynamicVLA 0.5B）**：
   - `lossless` CUDA Graph 对 10 步去噪循环提速 **2.356×**（Thor `171.4 → 72.7 ms`）；但 `FastViT` 512×512 视觉主干占剩余耗时的 ~78%，Qwen2-0.5B + Expert 线性层仅占 ~22%，故量化增量受 Amdahl 限制在 `1.03–1.07×`。

---

## 五、备注与测量说明

1. **注 1（2026-12-03 RTX 6000 Ada 记录条件）**：上述完整 Cosmos 实测使用 `--warmup 3 --repeats 10`（纯 DiT 与 π0.5 对照行使用 `--warmup 2 --repeats 5`），测试期间 GPU 0 未锁频且同卡存在后台共享负载，故绝对毫秒值高于静载满频快照，但同一进程内的 `vsOrig` / `vsLossless` 相对加速比严格一致。
2. **注 2（3D VAE Encoder 深度无损榨取实测）**：在 RTX 6000 Ada 上，3D VAE Encoder 由原版 ~204.5 ms / ~161.0 ms 压降至 ~47 ms / ~33.6 ms（独立 `cudnn.benchmark=True` 可达 38.07 ms / 26.27 ms）；在 Jetson AGX Thor 上，由 **553.5 ms / 452.3 ms** 压降至 **74.9 ms / 62.2 ms（7.39× / 7.27×）**。
3. **注 3（关于 π0.5 Action Expert）**：在 142-SM Ada 上 `M=50` 小矩阵量化后略慢于 BF16（`98.87 ms` vs `95.34 ms`）；在 20-SM Thor 上则全面加速（NVFP4 `text+expert` 降至 `113.80 ms`，较 `text` 再省 23 ms）。
4. **注 4（Ψ₀ 100% 融合边界覆盖）**：`psi0`（36-D）与 `psi0_sonic`（78-D）在开启三阶段 CUDA Graph 后两者各挡位均稳定在 `±0.5 ms` 内，全部 369 个线性层（含 4 个 Vision PatchMerger 及 `4304→4320` 对齐填充）均实现无死角生产者融合，将 `Other` 压至 `0.04–0.06 ms`。
