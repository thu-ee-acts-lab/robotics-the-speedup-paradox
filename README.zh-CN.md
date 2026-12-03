# [CoRL 2026] The Speedup Paradox

[![arXiv](https://img.shields.io/badge/arXiv-2606.28529-b31b1b.svg)](https://arxiv.org/abs/2606.28529)
[![CPU CI](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/actions/workflows/cpu.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English](README.md) | **中文**

**[\[CoRL 2026\] The Speedup Paradox: Rethinking Inference Speed-Quality Trade-off in Embodied Tasks](https://arxiv.org/abs/2606.28529)**

Yujin Wang, Junli Chen, Yixuan Li, Shunan Dong, Huazhong Yang, Yongpan Liu, Hongyang Jia

[论文 PDF](https://arxiv.org/pdf/2606.28529) · [引用](#citation) · [环境配置](docs/environment_setup.md) · [实验实操](docs/hands-on.md) · [§4.5预测器](docs/kinetix-latency-study.md) · [贡献指南](CONTRIBUTING.md)

这个项目提供论文使用的模型推理引擎、低精度算子和仿真实验脚本。你可以固定模型和任务，比较量化、异步执行和采样步数对推理时间、任务成功率及动作数量的影响。

从下表选择 case，准备对应的模型与模拟器环境，再运行基线和待评估的优化方案。各指南提供资源、命令和验证记录；[许可与来源](THIRD_PARTY_NOTICES.md)单独维护。

[研究概览](#overview) · [支持的任务](#cases) · [快速开始](#quickstart) · [项目架构](#architecture) · [指标与输出](#metrics) · [贡献者](#contributors)

<a id="overview"></a>

## 研究概览

**更快的单次推理，未必意味着更快完成任务。** 论文提出 TISED（Task-level Inference Speedup Effect Decomposition），分析推理优化在闭环交互中的速度与质量权衡：静态任务可能因动作质量下降而需要更多动作块；动态任务则还受到观测时效与物体运动的影响，硬件延迟会改变这种权衡。[论文](https://arxiv.org/abs/2606.28529)

实验由四部分组成：

- **模型推理与轻量化**：独立推理引擎、仓内模型热路径，以及可选 BF16 融合、CUDA Graph、INT8/INT4 与渐进量化。
- **静态闭环评估**：按 case 比较同步执行与论文历史观测抽象 `paper_async`。
- **动态闭环评估**：KINETIX 的采样步数与虚拟延迟实验，以及 DynamicVLA＋DOM 的原生流式执行。
- **计时与统计**：分别记录推理时间、控制步数和任务成功率，按固定 baseline 计算不同层级的加速比。

### 选择实验

| 目标 | 从这里开始 |
| --- | --- |
| 将部分 Cosmos DiT 层替换为 INT4 | [渐进式 T0–T10 配置](docs/protocols/progressive-quantization.md) |
| 比较同步与论文历史观测异步 | 下表中的静态 case 指南 |
| 改变采样步数和模拟延迟 | [动态实验实操](docs/hands-on.md#dynamic) |
| 用质量与延迟校准预测最佳采样步数 | [§4.5预测器：八步实操](docs/kinetix-latency-study.md) |
| 在运动物体任务中运行流式推理 | [DynamicVLA＋DOM](benchmarks/dynamic/dynamicvla_dom/README.md) |
| 测量完整 policy 时延与任务级加速比 | [推理 benchmark](benchmarks/inference/README.md)和[指标定义](docs/protocols/speedup-metrics.md) |

<a id="cases"></a>

## 支持的模型与任务

项目把一组模型和任务环境的搭配称为 **case**。每个 case 都有自己的启动脚本和环境配置，可以从下表选择。

| 类型 | Case / 运行指南 | 当前实现 |
| --- | --- | --- |
| 静态 | [π0.5＋LIBERO](benchmarks/static/pi05_libero/README.md) | LeRobot/VLASH evaluator 桥接；原精度 `sync` / `paper_async`；可选仓内模型执行路径 |
| 静态 | [Cosmos＋LIBERO](benchmarks/static/cosmos_libero/README.md) | 独立引擎与单环境 runner；`sync` / `paper_async`；可选 BF16 优化、INT8/INT4 |
| 静态 | [Cosmos＋RoboCasa](benchmarks/static/cosmos_robocasa/README.md) | 三相机、厨房任务与初态核对；共享 Cosmos 优化，保留独立任务契约 |
| 静态 | [LingBot-VA＋RoboTwin](benchmarks/static/lingbot_robotwin/README.md) | 独立模型 worker 与双臂模拟器；`sync` / `paper_async`，延迟完整观测历史 |
| 动态 | [RTC flow policy＋KINETIX](benchmarks/dynamic/kinetix/README.md) | 仓内 JAX/Flax 模型、KINETIX/Jax2D、12 个关卡；采样步数与 `coarse` / `fine` 延迟映射 |
| 动态 | [DynamicVLA＋DOM](benchmarks/dynamic/dynamicvla_dom/README.md) | 仓内模型与 DOM 执行源码；独立模型/Isaac 进程；原生 non-streaming / streaming |

静态 `paper_async` 和动态 streaming 使用各自的执行协议。KINETIX 的 `fine` 在执行器指令域近似分数延迟，保留原生物理网格；DOM 在推理期间持续推进，并由原生动作队列处理过期预测。协议细节见各 case 指南。

优化按引擎支持范围显式启用。具体模块、硬件后端和验证范围见[推理优化入口](benchmarks/inference/README.md)、[Cosmos 量化指南](docs/cosmos-quantization.md)及[算子说明](src/robotics_kernels/README.md)。

<a id="quickstart"></a>

## 快速开始

### 1. 安装 CPU 工具

推荐 Python 3.11 或 3.12；这些工具无需 GPU、checkpoint 或模拟器：

```bash
git clone https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox.git
cd robotics-the-speedup-paradox
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt

python tools/compare_speedups.py --input examples/speedups/synthetic.json --markdown
python tools/embodied/trajectory_metrics.py --input tools/embodied/examples/smooth.csv
```

以上示例使用合成数据。轨迹绘图依赖和 jerk 等指标的说明见[轨迹分析工具](tools/embodied/README.md)。可选 `python -m pip install -e .` 安装本仓 Python 包；各模型和模拟器运行栈需另行安装。

### 2. 论文核心实验：环境配置与最小运行命令

每个 case 通过 `.local/<case>.env`（从对应 `paths.env.example` 复制并填写本机路径）绑定独立 Python/模拟器环境与资源。首次运行建议先加 `--dry-run` 做无 GPU 预检，通过后去掉 `--dry-run` 并指定 `--gpu <id>`。完整容器构建与资产安装见 [环境配置](docs/environment_setup.md)。

| 核心实验 | 运行栈与依赖 | 资源准备与环境模板 | 启动入口 |
| --- | --- | --- | --- |
| **Cosmos＋LIBERO**（静态异步 + 量化） | 上游 Cosmos 容器 + LIBERO（`robosuite`/MuJoCo） | `python tools/prepare_resources.py --case cosmos_libero`；`benchmarks/static/cosmos_libero/paths.env.example` → `.local/cosmos-libero.env` | `benchmarks/static/cosmos_libero/run.sh` |
| **Cosmos＋RoboCasa**（静态异步 + 量化，三相机 `H=32`） | 上游 Cosmos 容器 + RoboCasa fork（`robosuite 1.5.1`） | `python tools/prepare_resources.py --case cosmos_robocasa` + 厨房资产；`benchmarks/static/cosmos_robocasa/paths.env.example` → `.local/cosmos-robocasa.env` | `benchmarks/static/cosmos_robocasa/run.sh` |
| **π0.5＋LIBERO**（静态异步） | LeRobot / VLASH evaluator 环境 + LIBERO 资产 | `python tools/prepare_resources.py --case pi05_libero`；`benchmarks/static/pi05_libero/paths.env.example` → `.local/pi05-libero.env` | `benchmarks/static/pi05_libero/run.sh` |
| **LingBot-VA＋RoboTwin**（静态异步 + KV/VAE 历史） | 独立 LingBot 模型 worker 环境 + RoboTwin 双臂仿真环境 | 本地 checkpoint 与 RoboTwin 资产；`benchmarks/static/lingbot_robotwin/paths.env.example` → `.local/lingbot-robotwin.env` | `benchmarks/static/lingbot_robotwin/run.sh` |
| **KINETIX**（动态质量–延迟 & §4.5 预测器） | **零外部仿真依赖**（JAX/Flax 模型、KINETIX 与 Jax2D 均在 `src/robotics_bench/kinetix/` 维护）；仅需安装 JAX GPU 栈 | RTC checkpoint；`benchmarks/dynamic/kinetix/paths.env.example` → `.local/kinetix.env` | `benchmarks/dynamic/kinetix/run.sh` |
| **DynamicVLA＋DOM**（动态原生流式） | 独立 DynamicVLA 模型环境 + Isaac Sim / Isaac Lab（`python.sh`） | checkpoint 与 DOM USD 场景/物体资产；`benchmarks/dynamic/dynamicvla_dom/paths.env.example` → `.local/dynamicvla-dom.env` | `benchmarks/dynamic/dynamicvla_dom/run.sh` |

#### A. 静态异步 + 量化（Cosmos＋LIBERO / RoboCasa）

对比 `sync` 与 `paper_async`（`n′=2`）及渐进 DiT 量化（`--precision int8` / `int4`，`--quant-tier 0..10`；T0 全部 W8A8，T5 为 46 层 W4A4，T10 全部 280 层 W4A4）：

```bash
source .local/cosmos-libero.env
# 同步 BF16 基线（首次可先加 --dry-run 预检）
bash benchmarks/static/cosmos_libero/run.sh \
  --suite libero_object --task-ids 0 --episodes 2 \
  --seed 195 --env-seed 0 --n-action-steps 16 --num-inference-steps 5 \
  --schedule sync --gpu 0 --output-dir runs/static/cosmos_libero/sync-bf16

# 组合 paper_async (n'=2) + 渐进 T5 量化
bash benchmarks/static/cosmos_libero/run.sh \
  --suite libero_object --task-ids 0 --episodes 2 \
  --seed 195 --env-seed 0 --n-action-steps 16 --num-inference-steps 5 \
  --precision int8 --quant-scope dit --quant-tier 5 --integer-tactic 1 \
  --schedule paper_async --overlap-actions 2 --gpu 0 \
  --output-dir runs/static/cosmos_libero/async-n2-t5
```

三相机厨房任务（`H=32`）使用 `benchmarks/static/cosmos_robocasa/run.sh --task TurnOffMicrowave --layout-id 1 --style-id 1 --schedule paper_async --overlap-actions 2 --reference-run <sync-dir>`，复用同一套 `--precision` / `--quant-tier` 参数。

#### B. 静态异步（π0.5＋LIBERO）

对比同步基线与 `paper_async`（`n′=2`，默认 `n=5`）：

```bash
source .local/pi05-libero.env
# 同步基线
bash benchmarks/static/pi05_libero/run.sh \
  --suite libero_object --episodes 10 --batch-size 1 --seed 42 \
  --n-action-steps 5 --num-inference-steps 10 \
  --schedule sync --gpu 0 --output-dir runs/static/pi05_libero/sync

# 论文异步 (n'=2)
bash benchmarks/static/pi05_libero/run.sh \
  --suite libero_object --episodes 10 --batch-size 1 --seed 42 \
  --n-action-steps 5 --num-inference-steps 10 \
  --schedule paper_async --overlap-actions 2 --gpu 0 \
  --output-dir runs/static/pi05_libero/async-n2
```

#### C. 动态质量–延迟 & §4.5 Predictive TISED（KINETIX）

仓内原生 JAX/Jax2D 零外部仿真依赖——单卡直接运行 `flow-steps × latency` 网格，并执行 §4.5 预测器（规划 → 校准 → 冻结预测）：

```bash
source .local/kinetix.env
# 单卡质量–延迟网格（fine：在原生物理网格上近似分数延迟）
bash benchmarks/dynamic/kinetix/run.sh \
  --levels catapult --flow-steps 1,3,5 --latencies-ms 0,25,50 \
  --mapping fine --episodes 16 --start-seed 0 --gpu 0 \
  --output-dir runs/dynamic/kinetix/grid

# §4.5 Predictive TISED：生成计划 -> 运行校准 -> 冻结预测
python benchmarks/dynamic/kinetix/latency_study.py plan \
  --quality-run runs/dynamic/kinetix/quality-0ms \
  --policy-dir "$ROBOTICS_KINETIX_POLICY_DIR" \
  --tasks catapult,trampoline,mjc_half_cheetah,mjc_walker \
  --episodes 512 --start-seed 0 --output-dir runs/dynamic/kinetix/study
python benchmarks/dynamic/kinetix/latency_study.py run \
  --study-dir runs/dynamic/kinetix/study --phase calibration \
  --python "$ROBOTICS_KINETIX_PYTHON" --gpus 0
python benchmarks/dynamic/kinetix/analyze_latency_study.py freeze \
  --study-dir runs/dynamic/kinetix/study
```

完整多步实操、硬件计时及 DynamicVLA＋DOM 流式实验见 [实验实操](docs/hands-on.md) 与 [§4.5 预测器](docs/kinetix-latency-study.md)。

<a id="architecture"></a>

## 项目架构

```text
robotics-the-speedup-paradox/
├── benchmarks/
│   ├── static/                    # π0.5/LIBERO、Cosmos/LIBERO、Cosmos/RoboCasa、LingBot/RoboTwin
│   ├── dynamic/                   # KINETIX 与 DynamicVLA/DOM 的独立入口
│   └── inference/                 # 完整 policy 计时、数值对齐与优化对照
├── src/
│   ├── robotics_bench/
│   │   ├── engines/               # 模型加载、预处理、动作块推理及 worker 适配
│   │   ├── models/                # 仓内 π0.5、Cosmos、DynamicVLA 执行源码
│   │   ├── optimizations/         # 优化开关、量化范围及模型适配
│   │   ├── protocols/             # 静态控制调度与历史观测选择
│   │   ├── simulators/            # 静态模拟器适配和生命周期
│   │   ├── kinetix/               # JAX policy、原生环境/物理与延迟协议
│   │   ├── dynamicvla_dom/        # DOM 原生场景、服务端、客户端与动作队列
│   │   ├── profiling/             # profile 数据处理与可视化支持
│   │   └── statistics.py          # 回合统计与失败预算惩罚
│   └── robotics_kernels/          # 独立 BF16、INT 算子及硬件后端
├── tools/                         # 资源准备、加速比与轨迹分析
├── examples/                      # 小型合成输入与使用示例
├── tests/                         # CPU 行为与边界检查
├── docs/                          # 环境、架构与实验协议
└── .github/                       # CPU CI、Issue 和 PR 模板
```

模型推理和模拟器通过各自的 case runner 连接。静态与动态调度分别维护，共享统计和底层工具；外部框架、SDK 与未迁入的模拟器仍按各 case 配置。

```mermaid
flowchart TB
    accTitle: 静态与动态实验架构
    accDescr: Case 入口分别连接静态和动态运行器，各自调用绑定的模型与模拟器，并输出实验记录。
    case_entry["Case CLI 与资源配置"] --> static_runner["静态 runner<br/>sync / paper_async"]
    case_entry --> dynamic_runner["动态 runner<br/>KINETIX / DOM"]
    static_runner <--> static_model["π0.5 / Cosmos / LingBot 引擎"]
    static_runner <--> static_sim["LIBERO / RoboCasa / RoboTwin"]
    dynamic_runner <--> dynamic_model["KINETIX flow / DynamicVLA"]
    dynamic_runner <--> dynamic_sim["KINETIX + Jax2D / DOM + Isaac"]
    static_runner --> artifacts["回合、请求、视频与统计"]
    dynamic_runner --> artifacts
```

图中各分组对应上表的 case 绑定关系。详细职责、调用链和动作生命周期见[架构指南](docs/architecture.md)；算子的格式、加载、打包与执行分层见[算子系统](src/robotics_kernels/README.md)。

<a id="metrics"></a>

## 指标与实验输出

每次运行按入口保存配置与资源身份、逐回合记录、请求轨迹、日志和可选视频。静态入口与 KINETIX 的视频默认关闭，DOM 默认开启。产物字段与时间范围见各 case 的输出表。

| 指标 | 口径 |
| --- | --- |
| 成功率 | 成功回合数 / 全部有效任务回合数；基础设施异常单独报告 |
| 全体控制步数 | 成功回合计实际步数，失败回合按声明预算惩罚 |
| 成功回合平均步数 / chunk | 仅以成功回合为分母；chunk 使用有记录的推理事件，零成功时为空 |
| 推理、动作块周期、任务加速比 | 分别相对同一 case 的固定 baseline 计算；测量范围与估计值单独声明 |

`paper_async` 按 case 的历史观测规则评估质量，其周期估计与实际宿主运行时间分别记录。完整 policy 推理计时见[推理 benchmark](benchmarks/inference/README.md)，论文口径与计算示例见[加速比协议](docs/protocols/speedup-metrics.md)。

已有静态实验可直接重新统计，无需加载模型：

```bash
python tools/summarize_experiment.py \
  --input runs/static/cosmos_robocasa/demo-001 --per-task
```

KINETIX 和 DOM 使用各自入口提供的汇总。生成的实验数据、视频、图表和报告保存在被忽略的 `runs/`；本机配置与临时记录放在 `.local/`。

<a id="contributors"></a>

## 贡献者

<a href="https://github.com/MarwinChen"><img src="https://avatars.githubusercontent.com/u/161196436?v=4&amp;s=96" width="64" height="64" alt="MarwinChen 的 GitHub 头像" /></a>

**[Chen Junli (@MarwinChen)](https://github.com/MarwinChen)**

- **LingBot-VA 评估工具：** 汇总逐回合成功率、耗时和动作稳定性，输出 CSV、JSON 与 Markdown。 [PR #8](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/pull/8)
- **KV 读取窗口剪枝契约：** 独立的视觉/动作 token 预算、CPU 参考选择器与边界测试。 [PR #10](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/pull/10)

<a id="citation"></a>

## 引用

如果本项目或论文对你的研究有帮助，请引用：

```bibtex
@misc{wang2026speedupparadox,
  title         = {The Speedup Paradox: Rethinking Inference Speed-Quality Trade-off in Embodied Tasks},
  author        = {Yujin Wang and Junli Chen and Yixuan Li and Shunan Dong and Huazhong Yang and Yongpan Liu and Hongyang Jia},
  year          = {2026},
  eprint        = {2606.28529},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48550/arXiv.2606.28529},
  url           = {https://arxiv.org/abs/2606.28529}
}
```

<a id="license"></a>

## 贡献、许可与致谢

欢迎通过 [Issues](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/issues) 反馈问题，或按[贡献指南](CONTRIBUTING.md)提交 PR。公共 CI 运行 CPU 行为与格式检查；GPU、模型资源与模拟器验收按具体 case 单独完成。

本项目自有代码采用 [MIT 许可证](LICENSE)。第三方源码保留各自许可，其中 DynamicVLA/DOM 派生代码受 S-Lab 非商业条款约束；权重与数据的许可分别适用。来源、版本和移植边界见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 及各模块的 `PROVENANCE.json`。

感谢 π0.5/OpenPI/LeRobot、VLASH、Cosmos Policy、LingBot-VA、DynamicVLA、LIBERO、RoboCasa、RoboTwin、RTC/KINETIX/Jax2D 和 CUTLASS 等上游项目；项目链接与归属记录见上述来源说明。
