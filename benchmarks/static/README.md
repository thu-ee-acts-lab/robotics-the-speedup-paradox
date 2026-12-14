# 静态任务实验入口

[环境配置](../../docs/environment_setup.md) · [分步实验](../../docs/hands-on.md#static)

本目录包含 4 个静态评估 case，统一采用纯命令行入口（`run.sh` / `run.py`），不依赖 `paths.env` 或 `ROBOTICS_*` 环境变量。

| case | 模型与模拟器 | 入口 |
| --- | --- | --- |
| [cosmos_libero](cosmos_libero/README.md) | Cosmos-Policy + LIBERO（H=16） | `benchmarks/static/cosmos_libero/run.sh` |
| [cosmos_robocasa](cosmos_robocasa/README.md) | Cosmos-Policy + RoboCasa（H=32，三相机） | `benchmarks/static/cosmos_robocasa/run.sh` |
| [pi05_libero](pi05_libero/README.md) | LeRobot π0.5 + LIBERO | `benchmarks/static/pi05_libero/run.sh` |
| [lingbot_robotwin](lingbot_robotwin/README.md) | LingBot-VA + RoboTwin（aloha-agilex） | `benchmarks/static/lingbot_robotwin/run.sh` |

## 论文参数

Cosmos 与 π0.5 使用 `--sampling-steps` 设置采样步数 s，`--execute-horizon` 设置每块执行长度 n，`--overlap-actions` 设置历史观测偏移 n′。旧脚本仍可传入 `--num-inference-steps` 和 `--n-action-steps`。实际生成的动作块数量 N 见回合记录中的 `chunk_count`。完整对照见[加速比协议](../../docs/protocols/speedup-metrics.md)。

## 统一 CLI 约定

所有 case 均支持以下公共参数：

- `--output-dir <dir>`：结果输出目录（须为新目录）
- `--gpu <id>`：物理 GPU 编号（`--dry-run` 可省略）
- `--episodes <count>`：评估回合数（默认 `1`）
- `--schedule {sync,paper_async}`：调度模式（未指定时，`--overlap-actions > 0` 自动选择 `paper_async`，否则 `sync`）
- `--overlap-actions <n'>`：论文异步历史偏移步数（默认 `0`）
- `--seed <int>` / `--env-seed <int>`：模型采样种子 / 环境初始种子
- `--max-steps <int>`：单回合最大控制步数（默认按任务/套件）
- `--record-video` / `--video-fps <float>`：是否录制回合视频及帧率
- `--dry-run`：仅解析参数并打印运行计划 JSON，不加载模型和模拟器

各 case 的模型权重、源码和配置路径均通过显式命令行参数传入，输出统一写入 `case-manifest.json`、`paper-async.json` 及评估产物。

LingBot 的 KV 读窗口剪枝参考选择器见 [KV_READ_WINDOW.md](lingbot_robotwin/KV_READ_WINDOW.md)。
