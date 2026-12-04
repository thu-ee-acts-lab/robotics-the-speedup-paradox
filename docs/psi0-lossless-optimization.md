# Ψ₀（Psi0）无损算子优化交接文档

- **目标受众**：接手 Ψ₀ 推理优化、真实权重接入或边缘/服务端部署的工程师
- **代码基线**：`main` 分支 `a617bcc`（已合入 PR #50 Ψ₀ 模型与无损/整数优化、PR #51 Blackwell/Thor FP8/FP4 适配）
- **模型覆盖**：`psi0`（36-D Decoupled-WBC）与 `psi0_sonic`（78-D SONIC），均由三阶段组成：
  1. **Vision Encoder**（Qwen3-VL-2B ViT）：24 层 ViT（`D=1024, H=16, head_dim=64, MLP=4096 GELU-tanh`，2D RoPE，308 patches）+ 1 个主 `PatchMerger` + 3 个 `DeepStack` merger（层 `[5, 11, 17]`）→ 77 visual tokens
  2. **Language Model**（Qwen3-VL-2B Text）：28 层 Transformer（`D=2048, MLP=6144 SwiGLU`，GQA `16Q/8KV`, `head_dim=128`，Q/K RMSNorm，M-RoPE，DeepStack 残差注入），默认 110 tokens（77 visual + 33 text）
  3. **Action DiT Head**（Flow-Matching ActionTransformerModel）：6 层 SD3 风格双流 `VLATransformerBlock`（`D=1536, H=24, head_dim=64, MLP=6144 GELU-tanh`，第 5 层 `context_pre_only=True`，30 action tokens + 111 obs tokens），10 步 Euler 去噪
- **验证口径边界**：本文档涉及的延迟数据均来自**同架构随机初始化 BF16 权重 + 生产形状合成输入**（`weights: random_init_timing_only`），反映真实计算与访存耗时，**不代表已训练权重的闭环任务成功率**。

---

## 一、核心代码完整路径地图

以下均为相对仓库根目录的**完整路径**（点击链接可直接跳转对应文件与行号）：

| 完整路径 | 角色与职责 | 关键符号 / 行号 |
| --- | --- | --- |
| [`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py) | **Ψ₀ 优化适配主入口**（上下文管理器动态注入，退出自动恢复原模型） | `optimize_psi0`（[L154-L1202](../src/robotics_bench/optimizations/psi0.py#L154-L1202)）、`_pack_linears`（[L31-L47](../src/robotics_bench/optimizations/psi0.py#L31-L47)）、`_get_time_table`（[L911-L951](../src/robotics_bench/optimizations/psi0.py#L911-L951)）、`_fast_sample`（[L953-L1092](../src/robotics_bench/optimizations/psi0.py#L953-L1092)）、分阶段 CUDA Graph（[L1094-L1198](../src/robotics_bench/optimizations/psi0.py#L1094-L1198)） |
| [`src/robotics_kernels/common/psi_fused.py`](../src/robotics_kernels/common/psi_fused.py) | **Ψ₀ 专用无损 Triton 融合算子库**（5 个单遍融合 kernel） | `fused_qkv_rope_bhsd`（[L63-L92](../src/robotics_kernels/common/psi_fused.py#L63-L92)）、`fused_qkv_rmsnorm_rope_gqa_bhsd`（[L163-L200](../src/robotics_kernels/common/psi_fused.py#L163-L200)）、`fused_swiglu`（[L221-L232](../src/robotics_kernels/common/psi_fused.py#L221-L232)）、`fused_residual_rmsnorm`（[L260-L287](../src/robotics_kernels/common/psi_fused.py#L260-L287)）、`fused_joint_qkv_bhsd`（[L330-L364](../src/robotics_kernels/common/psi_fused.py#L330-L364)） |
| [`src/robotics_kernels/common/fused.py`](../src/robotics_kernels/common/fused.py) | **公共无损逐点 Triton 算子库**（保持严格 BF16 舍入边界） | `gated_residual`（[L141-L172](../src/robotics_kernels/common/fused.py#L141-L172)）、`modulate`（[L280-L306](../src/robotics_kernels/common/fused.py#L280-L306)） |
| [`src/robotics_bench/models/psi0/modeling_psi0.py`](../src/robotics_bench/models/psi0/modeling_psi0.py) | **独立纯 PyTorch 原版 Ψ₀ 模型定义**（零优化代码耦合） | `Psi0Config`（[L31-L91](../src/robotics_bench/models/psi0/modeling_psi0.py#L31-L91)）、`Psi0RMSNorm`（[L93-L106](../src/robotics_bench/models/psi0/modeling_psi0.py#L93-L106)）、`apply_rope`（[L114-L123](../src/robotics_bench/models/psi0/modeling_psi0.py#L114-L123)）、`Psi0Model` |
| [`src/robotics_bench/optimizations/config.py`](../src/robotics_bench/optimizations/config.py) | **优化开关与精度契约定义**（纯 CPU，无 torch 顶层依赖） | `PSI0_SWITCHES`（[L116-L129](../src/robotics_bench/optimizations/config.py#L116-L129)）、`MODEL_SWITCHES["psi0"]`（[L131-L135](../src/robotics_bench/optimizations/config.py#L131-L135)） |
| [`src/robotics_bench/optimizations/patching.py`](../src/robotics_bench/optimizations/patching.py) | **非侵入式 Monkey-Patch 管理器**（保证退出上下文后完整回滚） | `Patches`（`set` / `bind` / `restore`） |
| [`benchmarks/inference/bench_synthetic.py`](../benchmarks/inference/bench_synthetic.py) | **零权重端到端合成基准与 `--profile` 算子分类入口** | `lossless_sw` 定义（[L512-L520](../benchmarks/inference/bench_synthetic.py#L512-L520)）、`_build_psi0`（[L990-L1055](../benchmarks/inference/bench_synthetic.py#L990-L1055)） |
| [`tests/test_psi0_synthetic.py`](../tests/test_psi0_synthetic.py) | **CPU 契约、模型结构计数与无损前向一致性单测** | `test_psi0_small_forward_and_lossless_parity_cpu`（[L89-L160](../tests/test_psi0_synthetic.py#L89-L160)） |
| [`tests/gpu/test_psi0_kernels.py`](../tests/gpu/test_psi0_kernels.py) | **GPU 无损融合算子 & PreQuant 算子数值对齐测试** | `test_psi0_fused_common_kernels_gpu_parity`（[L14-L82](../tests/gpu/test_psi0_kernels.py#L14-L82)） |
| [`docs/cross-device-inference-benchmarks.md`](./cross-device-inference-benchmarks.md) | **跨设备实测基准档案（RTX 6000 Ada vs Jetson AGX Thor）** | Ψ₀ 主表与算子 Breakdown（[L105-L125](./cross-device-inference-benchmarks.md#L105-L125)） |

> **设计原则**：模型源码 [`src/robotics_bench/models/psi0/modeling_psi0.py`](../src/robotics_bench/models/psi0/modeling_psi0.py) 严禁导入 `optimizations/`；所有优化开关默认关闭（opt-in），由 [`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py) 在推理期动态挂载，退出 `with` 块即恢复原状。

---

## 二、无损算子优化逐项清单（6 个独立开关，覆盖全部 3 个阶段）

在 [`benchmarks/inference/bench_synthetic.py`](../benchmarks/inference/bench_synthetic.py#L512-L520) 中，Ψ₀ 的 `lossless` 协议启用以下 **6 个无损开关**（`precision="bf16"`）：

```python
lossless_switches = (
    "projection_fusion",
    "condition_cache",
    "modulation",
    "gated_residual",
    "rope",
    "cuda_graph",
)
```

### 2.1 `projection_fusion`（权重打包 + 死分支裁切 + 多项单遍无损融合 + 原生 GQA）

该开关同时负责**加载期同源线性层拼接**、**死分支裁切**及相关的**无损内存/注意力融合**：

1. **Language 28 层 QKV 权重合并**
   - **优化前**：每层对同一归一化输入分别执行 `q_proj`、`k_proj`、`v_proj` 3 次独立 GEMM，重复读输入并增加启动次数。
   - **优化方式**：通过 `_pack_linears((attn.q_proj, attn.k_proj, attn.v_proj))` 在加载期拼接为单个 `merged_qkv` 权重矩阵。
   - **代码位置**：[`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py#L206-L216)。
2. **Language 28 层 Gate+Up 合并 + 单遍融合 SwiGLU**
   - **优化前**：分别跑 `gate_proj`、`up_proj`，再额外发射 `F.silu(gate) * up` 读写中间激活。
   - **优化方式**：合并为 `merged_gate_up`；BF16 无损模式下由 Triton kernel `fused_swiglu` 一次读取 `(..., 2*I)`，在寄存器内按 BF16 舍入边界完成 `(g * sigmoid(g)).bf16 * u` 并写出 `(..., I)`。
   - **代码位置**：[`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py#L218-L221)、[`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py#L664-L682)、[`src/robotics_kernels/common/psi_fused.py`](../src/robotics_kernels/common/psi_fused.py#L203-L232)。
3. **Language 28 层原生 GQA SDPA（消除 56 次 `repeat_interleave` 拷贝）**
   - **优化前**：Qwen3-VL 文本主干为 `16Q / 8KV` GQA，原版在 Attention 前对 `K`、`V` 手动执行 `repeat_interleave(2)`，每层产生 2 次、28 层共 **56 次**纯拷贝 kernel。
   - **优化方式**：直接调用 PyTorch 原生 `F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)`，零扩展拷贝。
   - **代码位置**：[`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py#L644-L650)。
4. **Language 28 层单遍残差 + RMSNorm 融合**
   - **优化前**：`hidden_states = hidden_states + attn_out` 写回 HBM 后，紧接着 `post_attention_layernorm(hidden_states)` 再次读回整个张量。
   - **优化方式**：Triton kernel `fused_residual_rmsnorm` 一次读入 `(x, delta)`，同时写出精确 BF16 残差 `res_out` 与归一化结果 `norm_out`，省去 1 次完整 HBM 往返。
   - **代码位置**：[`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py#L723-L748)、[`src/robotics_kernels/common/psi_fused.py`](../src/robotics_kernels/common/psi_fused.py#L235-L287)。
5. **Action DiT 6 层双流 QKV 合并 + 第 5 层死分支裁切**
   - **优化前**：每个 DiT 块分别跑 6 次独立线性投影（Action 流 `to_q/k/v` + Obs 流 `add_q/k/v_proj`），且最后一层（第 5 层 `context_pre_only=True`）仍计算了会被丢弃的 `add_q_proj`。
   - **优化方式**：Action 流合并为 `merged_act_qkv`；Obs 流前 5 层合并为 `merged_obs_qkv`，**第 5 层直接裁掉 `add_q_proj`，仅打包 `merged_obs_kv`**，数学上完全等价。
   - **代码位置**：[`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py#L223-L235)。
6. **Action DiT 单遍双流 Joint QKV 重排（消除 180 次 `torch.cat` 拷贝）**
   - **优化前**：6 层 × 10 步去噪中，每层都要对 Action 与 Obs 的 Q/K/V 分别 `chunk -> reshape -> transpose(1,2) -> torch.cat(..., dim=2)`，共产生 **180 次 `catarray` 与转置拷贝**。
   - **优化方式**：Triton kernel `fused_joint_qkv_bhsd` 直接将打包的 `aq` 和 `oq` 写入 SDPA 所需的连续联合张量 `(1, H, T_act + T_obs, D)`（第 5 层开启 `trim_obs_q=True`，仅写 `T_act` 长度的 Q）。
   - **代码位置**：[`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py#L778-L798)、[`src/robotics_kernels/common/psi_fused.py`](../src/robotics_kernels/common/psi_fused.py#L290-L364)。

### 2.2 `rope`（Vision & Language 注意力前处理单遍融合）

1. **Vision 24 层：QKV 切分 + 2D RoPE + BHSD 转置单遍融合**
   - **优化前**：每层执行 `reshape -> permute -> unbind -> apply_rope -> transpose(0,1) -> unsqueeze(0)`，多达 6–8 个小算子与中间缓冲区。
   - **优化方式**：Triton kernel `fused_qkv_rope_bhsd` 以 `(seq, num_heads)` 网格一次读入 `(seq, 3*H*D)`，在寄存器内对 Q/K 执行 half-split 2D RoPE，直接写出连续 `(1, H, seq, D)` 的 Q、K、V。
   - **代码位置**：[`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py#L489-L498)、[`src/robotics_kernels/common/psi_fused.py`](../src/robotics_kernels/common/psi_fused.py#L23-L92)。
2. **Language 28 层：QKV 切分 + Q/K RMSNorm + M-RoPE + GQA BHSD 转置单遍融合**
   - **优化前**：每层需 `split -> reshape -> q_norm/k_norm -> transpose -> apply_rope`，多次读写 HBM。
   - **优化方式**：Triton kernel `fused_qkv_rmsnorm_rope_gqa_bhsd` 在寄存器内对 Q（`0..HQ-1`）与 K（`0..HKV-1`）先做 per-head FP32 归约 RMSNorm（严格保留 BF16 中间舍入），再立即做 half-split RoPE 并直接写出 `(B, Hq/Hkv, seq, D)`。
   - **代码位置**：[`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py#L596-L615)、[`src/robotics_kernels/common/psi_fused.py`](../src/robotics_kernels/common/psi_fused.py#L95-L200)。

### 2.3 `condition_cache`（10 步去噪循环不变量外提缓存）

- **优化前**：每次推理的 10 步 Euler 循环中，每步都在重复计算 `sigmas`、调用 `(sigmas[idx+1] - sigmas[idx]).item()`（触发 CPU-GPU 同步并阻碍 CUDA Graph 捕获）、计算 `time_ins_embed` 以及 6 层 `norm1_act` / `norm1_obs` / `action_proj_out` 的 AdaLN 调制小 GEMM。
- **优化方式**：`_get_time_table(header, steps, dtype, device)` 按 `(steps, dtype, device)` 一次性预计算并缓存全部 10 步的 `(dt, gates, out_gates)` 连续张量表；去噪主循环 `_fast_sample` 零同步直接查表。
- **代码位置**：[`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py#L909-L961)。

### 2.4 `modulation`（Action DiT AdaLN 调制单遍融合）

- **优化前**：`y * (1 + scale) + shift` 拆成多次逐点 kernel 发射与中间写出。
- **优化方式**：单遍 Triton kernel `modulate(y, scale, shift)`，且启用 `enable_fp_fusion=False` 并严格保留中间 BF16 截断边界，确保与原版逐值一致。
- **代码位置**：[`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py#L50-L63)、[`src/robotics_kernels/common/fused.py`](../src/robotics_kernels/common/fused.py#L255-L306)。

### 2.5 `gated_residual`（Action DiT 门控残差单遍融合）

- **优化前**：`x + gate * y` 拆成乘法与加法两次逐点发射。
- **优化方式**：单遍 Triton kernel `gated_residual(x, y, gate)`，同样设置 `enable_fp_fusion=False` 保留原生 BF16 舍入边界。
- **代码位置**：[`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py#L66-L71)、[`src/robotics_kernels/common/fused.py`](../src/robotics_kernels/common/fused.py#L47-L65)、[`src/robotics_kernels/common/fused.py`](../src/robotics_kernels/common/fused.py#L141-L172)。

### 2.6 `cuda_graph`（三阶段独立 CUDA Graph 捕获）

- **优化前**：Vision 24 层 + Language 28 层 + Action DiT 6 层×10 步合计超过 1000+ 次独立 CUDA kernel 发射，Python/ATen CPU 调度与核间微秒级空闲气泡造成巨大开销（在 RTX 6000 Ada 上约占原版耗时的 ~60%）。
- **优化方式**：按输入 `(shape, dtype, device[, steps])` 为 `model.encode_vision`、`model.encode_language`、`model.sample_action_head` 分别在独立 warmup stream 上预热 2 次后捕获三个独立 `torch.cuda.CUDAGraph()`，推理时仅做静态缓冲 `.copy_()` + `g.replay()`。分三段捕获既消除了全链路发射间隙，又保留了三阶段间精确的 CUDA Event 计时能力。
- **代码位置**：[`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py#L1094-L1198)。

---

## 三、CPU 与 Host 侧优化现状（交接必读边界）

| 维度 | 当前状态 | 说明与代码依据 |
| --- | --- | --- |
| **CPU 侧框架发射与同步开销（Host Overhead）** | **已深度优化** | 通过 `cuda_graph`（[`psi0.py#L1094-L1198`](../src/robotics_bench/optimizations/psi0.py#L1094-L1198)）+ `condition_cache` 外提 `.item()`（[`psi0.py#L911-L951`](../src/robotics_bench/optimizations/psi0.py#L911-L951)），稳态推理 `Wall - GPU` 差值已压至 `< 0.2 ms` |
| **设备无关结构优化（CPU/GPU 通用）** | **已覆盖** | `projection_fusion` 权重拼接、Block 5 裁掉 `add_q_proj`、原生 `enable_gqa=True` SDPA、`condition_cache` 在 CPU 上同样生效 |
| **CPU 专用计算算子（AVX/OpenMP/oneDNN）** | **未做** | 所有自定义融合算子（[`psi_fused.py`](../src/robotics_kernels/common/psi_fused.py)、[`fused.py`](../src/robotics_kernels/common/fused.py)）均为 CUDA Triton kernel，入口显式检查 `x.is_cuda`，CPU 张量自动回退原生 PyTorch eager |
| **GPU 外端到端链路（图像解码/Resize/Tokenizer/H2D 重叠）** | **未覆盖（待部署期补齐）** | [`benchmarks/inference/bench_synthetic.py`](../benchmarks/inference/bench_synthetic.py#L990-L1055) 直接输入 GPU 合成张量；接入真实相机与机器人控制循环时，需额外评估 CPU 图像预处理开销并视情况引入 Pinned Memory + 多 CUDA Stream 异步 H2D 重叠 |

---

## 四、最小调用示例（代码接入方式）

```python
import torch
from robotics_bench.models.psi0.modeling_psi0 import Psi0Config, Psi0Model
from robotics_bench.optimizations.config import OptimizationConfig
from robotics_bench.optimizations.psi0 import optimize_psi0

cfg = Psi0Config.decoupled_wbc()  # 78-D SONIC 可改用 Psi0Config.sonic()
model = Psi0Model(cfg).eval().to(device="cuda", dtype=torch.bfloat16)

opt_cfg = OptimizationConfig(
    enabled=(
        "projection_fusion",
        "condition_cache",
        "modulation",
        "gated_residual",
        "rope",
        "cuda_graph",
    ),
    precision="bf16",
)

with optimize_psi0(model, opt_cfg) as report:
    # report 包含 packed_projections、cuda_graphs 等实际生效证据
    with torch.inference_mode():
        actions = model.predict_action(
            pixel_values, input_ids, visual_idx, states, noise
        )
# 退出 with 块后，model 自动完整恢复为未修改的原始 BF16 模型
```

> **提示**：若后续在无损锚点基础上启用**有损低精度量化**（Ampere/Ada `int8`/`int4` 或 Blackwell/Thor `fp8`/`fp4`），无需改动上层调用方式，只需在同一 `optimize_psi0` 的 `OptimizationConfig` 中设置 `precision`、`scopes`（`("vision", "text")` / `("vision", "text", "dit_obs")` / `("vision", "text", "dit")`）并追加 `rmsnorm_quant`、`modulation_quant`、`activation_quant_fusion` 等开关即可（详见 [`src/robotics_bench/optimizations/psi0.py`](../src/robotics_bench/optimizations/psi0.py#L166-L190)）。

---

## 五、实测性能与无损饱和度基线

摘自 [`docs/cross-device-inference-benchmarks.md`](./cross-device-inference-benchmarks.md#L105-L125)（口径：`weights: random_init_timing_only`，`warmup=3, repeats=10`，纯 GPU 中位数）：

### 5.1 端到端延迟对比（`original` vs `lossless`）

| 模型 / 设备 | `original` (ms) | `lossless` (ms) | 无损加速比 (`vsOrig`) | 分阶段耗时 (`Vision` / `Lang` / `DiT 10步`) |
| --- | ---: | ---: | ---: | --- |
| **`psi0` (36-D)** / **RTX 6000 Ada** (`SM8.9`, 142 SMs) | 104.65 | **34.82** | **3.005×** | 6.88 / 7.46 / 20.38 ms |
| **`psi0` (36-D)** / **Jetson AGX Thor** (`SM11.0`, 20 SMs, MAXN) | 85.54 | **57.27** | **1.494×** | 7.53 / 15.55 / 34.20 ms |
| **`psi0_sonic` (78-D)** / **RTX 6000 Ada** (`SM8.9`, 142 SMs) | 147.89 | **34.76** | **4.254×** | — |
| **`psi0_sonic` (78-D)** / **Jetson AGX Thor** (`SM11.0`, 20 SMs, MAXN) | 85.43 | **57.45** | **1.487×** | — |

### 5.2 无损 `lossless-bf16` 算子分类画像（`--profile`）

| 设备 | BF16 GEMM | Conv | Attention | **核心计算占比** | Norm/RoPE | Elementwise | Copy/Mem | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 6000 Ada** | 24.01 ms | 1.26 ms | 2.50 ms | **79.7%** | 2.89 ms | 2.61 ms | 1.21 ms | **0.06 ms (0.17%)** |
| **Jetson AGX Thor** | 47.71 ms | 0.62 ms | 2.38 ms | **86.8%** | 3.57 ms | 3.09 ms | 0.98 ms | **0.04 ms (0.07%)** |

**无损饱和度结论**：两张卡上 `Other < 0.2%`、`Copy/Mem <= 3.5%`（Thor 仅 `1.7%`）、稳态全部在 CUDA Graph 内运行，且核心 `BF16 GEMM + Conv + Attention` 已占 `80%–87%`。继续在 BF16 无损层面压榨的理论剩余空间已非常有限（`< 5%`）；若需进一步显著提速，需转向**有损量化**（例如实测 Thor 上叠加融合 `NVFP4 W4A4` 可由 `57.27 ms` 进一步降至 `24.51 ms`，`vsLossless = 2.337×`）。

### 5.3 分级无损协议（`--lossless-ladder`）与 Ada vs Thor 阶梯实测

[`benchmarks/inference/bench_synthetic.py`](../benchmarks/inference/bench_synthetic.py) 支持通过 `--lossless-ladder {off,progressive,graph-first}` 将单一 `lossless` 展开为**累计阶梯挡位**（且保留末行 `lossless-bf16` 作为 `vsLossless` 唯一锚点）：

- **`progressive`（工程推进顺序，`cuda_graph` 放最后）**：`L1 (+condition_cache)` → `L2 (+projection_fusion)` → `L3 (+rope)` → `L4 (+modulation+residual)` → `lossless-bf16 (+cuda_graph)`。
- **`graph-first`（严谨归因顺序，先消 CPU 发射气泡）**：`B1 (condition_cache+cuda_graph)` → `B2 (+projection_fusion)` → `B3 (+rope)` → `lossless-bf16 (+modulation+residual)`。注意 `cuda_graph` 必须与 `condition_cache` 同开（原版去噪循环的 `.item()` 同步会导致单独抓图失败）。

**Ψ₀ (36-D) 阶梯实测对比（`weights: random_init_timing_only`，`warmup=5, repeats=15` 中位数）**：

| 模式 / 挡位 | 开关组合 | Jetson AGX Thor (`SM11.0`, 20 SMs)<br>GPU ms (`vsOrig` / 本档净降) | RTX 6000 Ada (`SM8.9`, 142 SMs, 动态频率)<br>GPU ms (`vsOrig` / 本档净降) |
| --- | --- | ---: | ---: |
| **L0** | `original`（0 优化） | 85.58 (1.000×) | 127.92 / 139.40 (1.000×) |
| **`progressive` L1** | `+ condition_cache` | 68.98 (1.241× / -16.60) | 109.49 (1.168× / -18.44) |
| **`progressive` L2** | `+ projection_fusion` | 65.23 (1.312× / -3.74) | 96.53 (1.325× / -12.96) |
| **`progressive` L3** | `+ rope` | 61.69 (1.387× / -3.54) | 95.80 (1.335× / -0.73) |
| **`progressive` L4** | `+ modulation + gated_residual` | 58.84 (1.454× / -2.85) | 101.19 (1.264× / +5.40, Eager 发射反慢) |
| **`progressive` L5** | `+ cuda_graph` (`lossless-bf16`) | **57.27 (1.494× / -1.58)** | **48.22 (2.653× / -52.98)** |
| **`graph-first` B1** | `condition_cache + cuda_graph` | 66.02 (1.296× / -19.56) | 88.97 (1.567× / -50.43) |
| **`graph-first` B2** | `+ projection_fusion` | 62.76 (1.364× / -3.26) | 79.41 (1.756× / -9.57) |
| **`graph-first` B3** | `+ rope` | 59.64 (1.435× / -3.12) | 70.52 (1.977× / -8.88) |
| **`graph-first` B4** | `+ modulation + gated_residual` (`lossless-bf16`) | **56.68 (1.510× / -2.96)** | **59.47 (2.344× / -11.05)** |

> **关键现象**：在带宽受限的 **Thor（20 SM）**上，`progressive` 与 `graph-first` 全程严格单调且高度一致；在高算力、发射受限的 **Ada（142 SM）**上，Eager 模式会掩盖甚至反转逐点 Triton 融合收益，推荐采用 **`--lossless-ladder graph-first`** 做严谨归因。

---

## 六、复现与验证命令

```bash
# 1. CPU 契约与无损前向数值一致性测试（无需 GPU）
PYTHONPATH=src python -m pytest -q tests/test_psi0_synthetic.py

# 2. GPU 无损融合 Triton 算子逐值/紧容差对齐测试
PYTHONPATH=src python -m pytest -q tests/gpu/test_psi0_kernels.py

# 3. 仅复现 original 与 lossless 协议计时及算子 profile（RTX / Ampere / Ada）
PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model psi0 --protocols original lossless --gpu 0 \
  --warmup 3 --repeats 10 --profile \
  --output-dir runs/hw-bench/psi0-lossless

# 3b. 运行分级无损阶梯协议（progressive 或 graph-first）
PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model psi0 --protocols original lossless --lossless-ladder graph-first --gpu 0 \
  --warmup 5 --repeats 15 \
  --output-dir runs/hw-bench/psi0-lossless-ladder

# 4. Jetson AGX Thor（sm_110a）复现时请显式指向本机 CUDA Toolkit 的 ptxas
export CUDA_HOME=/usr/local/cuda
export TRITON_PTXAS_PATH=$CUDA_HOME/bin/ptxas
export TRITON_PTXAS_BLACKWELL_PATH=$CUDA_HOME/bin/ptxas
PYTHONPATH=src python benchmarks/inference/bench_synthetic.py \
  --model psi0 --protocols original lossless --gpu 0 \
  --warmup 3 --repeats 10 --profile \
  --output-dir runs/hw-bench/thor-psi0-lossless
```

---

## 七、交接者后续建议动作（Next Steps）

1. **已训练权重精度与闭环验收**：将开源/自训 Ψ₀ checkpoint 权重加载进 [`src/robotics_bench/models/psi0/modeling_psi0.py`](../src/robotics_bench/models/psi0/modeling_psi0.py)，验证开启全部 6 个无损开关后的逐层动作误差与真实仿真/真机任务成功率。
2. **补齐部署侧 CPU 前处理与异步传输流水线**：在真机/服务端接入多相机输入与 Tokenizer 时，先测完整墙钟瀑布图（CPU 预处理 / H2D / GPU / D2H）；若图像 Resize/Normalize 占比明显，将其迁至 GPU 并使用 Pinned Memory + 双 Stream 重叠 H2D 与计算。
3. **动态输入 Shape 分桶（若输入 token 数会变化）**：当前 `cuda_graph` 按精确 `(shape, dtype, device)` 缓存图实例（[`psi0.py#L1106`](../src/robotics_bench/optimizations/psi0.py#L1106)）；若实际指令文本长度 `text_seq_len` 动态变化，建议将文本 padding 到固定桶长度（或共享 `torch.cuda.graph_pool_handle()` 分桶捕获），避免频繁触发重捕获和显存增长。
