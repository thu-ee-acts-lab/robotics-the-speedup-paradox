# 工作路线

当前已支持的静态与动态 case 状态统一维护在 [README](../../README.zh-CN.md)（英文见 [README.md](../../README.md)），本页不再重复维护状态表。

参与开发时，先确定任务归属，并在 Issue 中说明负责人、涉及模块和验收标准：

- **静态任务（`static/<case>`）**：见 [benchmarks/static](../../benchmarks/static/README.md)（π0.5＋LIBERO、Cosmos＋LIBERO/RoboCasa、LingBot＋RoboTwin）。
- **动态任务（`dynamic/<case>`）**：见 [benchmarks/dynamic](../../benchmarks/dynamic/README.md)（KINETIX、DynamicVLA＋DOM）。
- **端侧推理优化（对应 case / `shared`）**：见 [benchmarks/inference](../../benchmarks/inference/README.md)，固定模型、任务与设备 profile，先做数值与完整入口验证再抽取共享层。
- **共享工具与协议（`shared`）**：`tools/` 与 `src/robotics_bench/` 公共模块，修改时列出受影响的 case。
