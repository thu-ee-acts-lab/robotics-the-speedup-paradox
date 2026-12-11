# Model Optimization Adapters

本目录按**模型子包**组织推理优化适配与模型专属融合算子，保持原版模型定义（`src/robotics_bench/models/<model>/`）零优化依赖，并保持通用算子库（`src/robotics_kernels/`）零模型知识。

## 目录结构

```text
optimizations/
  config.py / entry.py / helpers.py / patching.py / quantization.py / fusion_template.py
  cosmos/        # Cosmos DiT + Wan VAE 适配、渐进量化（progressive.py）与专属 kernel（kernels.py）
  psi0/          # Ψ₀ 适配与专属 kernel（kernels.py: 双流 MMDiT joint QKV）
  pir2/          # πR² (GR00T-N1.7) 适配
  pi05/          # π0.5 适配、scope 选择器、常量投影缓存（constant_projection.py）与 owned_pi05_factory
  dynamicvla/    # DynamicVLA 适配（统一接入 OptimizationConfig）
```

## 通用算子 vs 模型专属算子边界

- **通用算子（`src/robotics_kernels/`）**：只接受标准张量契约、无特定模型拓扑假设、可跨 2+ 模型复用的 Triton/CUTLASS 算子。
- **模型专属算子（`optimizations/<model>/kernels.py`）**：依赖单模型私有拓扑、特殊布局或裁剪分支的定制 kernel；可单向调用 `robotics_kernels/common/{activations,packed}` 等原语，严禁反向被 `robotics_kernels/` 导入。

## 接入新 VLA 模型的最小步骤

1. 新建 `src/robotics_bench/optimizations/<model>/`：
   - `__init__.py`：导出 `optimize_<model>`；
   - `adapter.py`：使用 `Patches` 上下文管理器按开关动态注入，退出自动还原；
   - `kernels.py`（可选）：仅放该模型专属的定制融合算子，通用融合直接复用 `robotics_kernels/`。
2. 在 `config.py` 注册模型允许的开关集合与 `MODEL_SWITCHES["<model>"]`。
3. 在 `tests/` 补充 CPU 开关/回滚单测，在 `tests/gpu/` 补充目标设备算子数值单测。
