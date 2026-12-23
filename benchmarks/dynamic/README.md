# 动态任务实验入口

[环境配置](../../docs/environment_setup.md) · [分步实验](../../docs/hands-on.md#dynamic)

在仓库根目录用 [`./repro`](../../docs/environment_setup.en.md) 启动实验。解释器与资产路径使用 `.local/repro.json`，显式命令行参数优先。

| case | 模型与模拟器 | 入口 |
| --- | --- | --- |
| [kinetix](kinetix/README.md) | 仓内 JAX Flow Policy + KINETIX / Jax2D（虚拟时钟粗/细粒度延迟） | `./repro run kinetix` |
| [dynamicvla_dom](dynamicvla_dom/README.md) | DynamicVLA + DOM（Isaac Sim 原生流式双进程） | `./repro run dynamicvla_dom` |
