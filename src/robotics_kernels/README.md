# Robotics GPU operators

这里维护项目使用的通用 GPU 算子，按**硬件架构与算子语义**组织（不含特定模型名绑定模块），包括跨架构 Triton 融合、CUDA Graph、Ampere/Ada 整数 GEMM 与 BF16 卷积，以及 Blackwell FP8/MXFP8/NVFP4 后端。模型侧适配统一位于 `src/robotics_bench/optimizations/`。首次使用建议先看[推理实操](../../docs/hands-on.md#hardware)。

```text
robotics_kernels/
  common/             跨架构通用算子与运行时原语（Triton / PyTorch，无特定模型绑定）
    activations.py    共享 Triton 激活数学原语（gelu_exact_fp32 / gelu_tanh_fp32 / silu_fp32）
    attention.py      注意力 QKV/KV 切分、QK-Norm + RoPE、双流 Joint QKV 重排（BHSD / BSHD）
    fused.py          RoPE、gated residual、AdaLN 调制、RMSNorm/LayerNorm、SwiGLU、GeGLU、GELU
    graph.py          CUDA Graph 捕获、静态缓冲复用与重放包装
    packed.py         跨后端统一的 PackedInput / PackedInputBundle 打包激活基类接口
    projections.py    初始化期 BF16 兄弟投影权重拼接与切片（QKV / Gate-Up）
    vae.py            4D/5D 卷积特征通道归一化 + affine + 可选 SiLU（NCHW/NCDHW & channels-last）
  ampere_ada/         SM80–SM89 整数 GEMM、规则一 PreQuant 与 BF16 CUTLASS 卷积
    build.py          共享的仓内 CUDA 源码与固定 CUTLASS 头文件解析器
    integer.py        INT4/INT8 线性层、共享行量化打包原语（store_quant_row）与整数投影分组
    prequant.py       规则一融合 PreQuant（RMSNorm / LayerNorm / AdaLN / 门控残差 / SiLU×up / BHSD）与 PackedActivations
    tactics.py        INT4/INT8 显式 GEMM tactic 配置表
    convolution.py    BF16 CUTLASS 2D/3D 卷积包装（复用 build.py，8 个显式 tactic）
    csrc/             integer_gemm.cu、convolution_fprop.cu
    third_party/cutlass/ 固定版本构建头文件与许可证
  blackwell/          SM100+/Thor 独立 FP8 / MXFP8 / NVFP4 后端与 Triton PreQuant
    extension_loader.py 公共 Torch C++ 扩展动态加载与算子注册校验
    fp8_linear.py     CUTLASS E4M3 线性层（可选 prefill MXFP8 与 Swap-AB / producer 路径）
    mxfp8_linear.py   CUTLASS MXFP8 block-32 打包、GEMM 与角色路由策略
    fp4_linear.py     CUTLASS NVFP4 W4A4 block-16 线性层与 SwiGLU 融合入口
    prequant.py       Blackwell 统一 Triton 规则一 PreQuant（FP8 / MXFP8 / NVFP4 PTX 打包）与 PackedFpActivations
    csrc/             fp4_cutlass_linear.cu、fp8_cutlass_linear.cu、mxfp8_cutlass_linear.cu 及配套 .cuh
```

| 模块 | 格式与职责 | 验证边界 |
| --- | --- | --- |
| `common/fused.py`、`common/attention.py` | 逐点融合、RMSNorm/LayerNorm、AdaLN、SwiGLU、QKV/QK-Norm/RoPE 重排；支持严格 BF16 中间舍入 | RTX 6000 Ada / Jetson AGX Thor 数值与当前 stream 测试 |
| `common/packed.py` | `PackedInput` / `PackedInputBundle` 统一接口，供各线性层以 `isinstance` 分发打包激活 | CPU/GPU 契约统一 |
| `common/projections.py`、`common/graph.py` | 加载期 BF16 兄弟投影合并；CUDA Graph 输入刷新、输出复制与失败恢复 | BF16 合并可能改变 GEMM 舍入；Graph 实例串行调用 |
| `common/vae.py` | 保留原生通道归约，融合除法、scale、affine 与可选 SiLU | BF16 逐值 GPU 检查及 LIBERO/RoboCasa 固定输入检查 |
| `ampere_ada/integer.py`、`ampere_ada/prequant.py` | signed INT8/W8A8、signed INT4/W4A4；S32 Tensor Core 累加，BF16 输出；单趟规则一 PreQuant 与 AdaLN 调制量化 | SM89 实机验证；Ampere 路径需目标设备验证 |
| `ampere_ada/convolution.py` | 仓内 CUTLASS 2D/3D 卷积，8 个显式 tactic，权重预打包、布局处理与 bias epilogue | Ada 实测；近似数值，不是无损替换 |
| `blackwell/{fp8,mxfp8,fp4}_linear.py`、`blackwell/prequant.py` | NVFP4 W4A4、tensor FP8 (E4M3)、MXFP8 线性层及单趟 Triton 规则一 PreQuant | 已在 Jetson AGX Thor (`SM11.0`, `11.0a`, CUDA 13.2) 验证算子数值与合成计时 |

## 使用约定与构建

- **整数 Linear 生命周期**：`from_linear → pack_input → forward_packed/forward`；`forward_gelu` 将 GELU / gated GELU 与输入打包合并。激活按行动态 `float32` scale，权重按输出通道静态 scale，INT4 低 nibble 放前一个元素，K 补齐到 128、N 补齐到 8。
- **规则一 PreQuant 融合**：`ampere_ada/prequant.py` 与 `blackwell/prequant.py` 镜像暴露一致的接口（`prepare_rmsnorm_quant`、`prepare_residual_rmsnorm_quant`、`prepare_layernorm_quant`、`prepare_silu_mul_quant`、`prepare_bhsd_quant`、`prepare_modulation`、`prepare_norm_modulation`、`prepare_residual_norm_modulation`），均返回 `PackedInput` / `PackedInputBundle` 实例。
- **Tactic 与卷积说明**：整数 8 个显式 tactic 定义在 `ampere_ada/tactics.py`；卷积 tactic 与数值说明见[CONVOLUTION.md](ampere_ada/CONVOLUTION.md)；Cosmos 量化配方见[Cosmos 指南](../../docs/cosmos-quantization.md)。
- **INT / 卷积构建**：固定 CUTLASS revision `982748aa7356fa838c2ea4994ddcb0b2a4b4cefa`（`ampere_ada/third_party/cutlass/`），使用本机 CUDA 工具链按需编译并缓存：

```bash
export CUDA_HOME=/path/to/cuda
export TORCH_CUDA_ARCH_LIST=8.9
```

- **Blackwell 构建**：

```bash
python tools/build_blackwell.py --backend fp8 \
  --cutlass-root /path/to/compatible-cutlass --arch 11.0a
```

- **GPU 测试**（公共 CPU CI 默认跳过）：

```bash
ROBOTICS_GPU_TESTS=1 CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/gpu
```

完整调用计时见[推理实验说明](../../benchmarks/inference/README.md)。
