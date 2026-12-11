# 动态任务实验入口

[环境配置](../../docs/environment_setup.md) · [分步实验](../../docs/hands-on.md#dynamic)

本目录包含 2 个动态评估 case，与 [静态入口](../static/README.md) 统一采用纯命令行入口（`run.sh` / `run.py`），不依赖 `paths.env` 或 `ROBOTICS_*` 环境变量。

| case | 模型与模拟器 | 入口 |
| --- | --- | --- |
| [kinetix](kinetix/README.md) | 仓内 JAX Flow Policy + KINETIX / Jax2D（虚拟时钟粗/细粒度延迟） | `benchmarks/dynamic/kinetix/run.sh` |
| [dynamicvla_dom](dynamicvla_dom/README.md) | DynamicVLA + DOM（Isaac Sim 原生流式双进程） | `benchmarks/dynamic/dynamicvla_dom/run.sh` |
