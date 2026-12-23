# [CoRL 2026] The Speedup Paradox

[![arXiv](https://img.shields.io/badge/arXiv-2606.28529-b31b1b.svg)](https://arxiv.org/abs/2606.28529)
[![CPU CI](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/actions/workflows/cpu.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English](README.md) | **中文**

**[\[CoRL 2026\] The Speedup Paradox: Rethinking Inference Speed-Quality Trade-off in Embodied Tasks](https://arxiv.org/abs/2606.28529)**

Yujin Wang, Junli Chen, Yixuan Li, Shunan Dong, Huazhong Yang, Yongpan Liu, Hongyang Jia

[论文 PDF](https://arxiv.org/pdf/2606.28529) · [引用](#citation) · [环境配置](docs/environment_setup.en.md) · [Reproduction commands](docs/reproduce.md) · [实验实操](docs/hands-on.md) · [§4.5预测器](docs/kinetix-latency-study.md) · [贡献指南](CONTRIBUTING.md)

这个项目提供论文使用的模型推理引擎、低精度算子和仿真实验脚本。你可以固定模型和任务，比较量化、异步执行和采样步数对推理时间、任务成功率及动作数量的影响。

从下表选择 case，准备对应的模型与模拟器环境，再运行基线和待评估的优化方案。各指南提供资源、命令和验证记录；[许可与来源](THIRD_PARTY_NOTICES.md)单独维护。

[研究概览](#overview) · [支持的任务](#cases) · [论文实验模块](#experiments) · [快速开始](#quickstart) · [项目架构](#architecture) · [指标与输出](#metrics) · [贡献者](#contributors)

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

<a id="experiments"></a>

## 论文主要实验模块与实现说明

本仓将论文的五大核心实验模块分别落到独立解耦的子系统中，便于逐项复现与消融：

### 1. 推理优化与跨硬件算子后端（无损 BF16 + INT8/INT4 + FP8/NVFP4）
- **实现架构**：原始 BF16 模型定义独立维护在 [`src/robotics_bench/models/`](src/robotics_bench/models/)（`cosmos`、`pi05`、`psi0`、`pir2`、`dynamicvla`），严禁反向导入优化层；[`src/robotics_bench/optimizations/`](src/robotics_bench/optimizations/) 通过可回滚上下文管理器（`Patches`）单向注入优化，退出即恢复原模型。
- **优化阶梯**：
  - **无损 BF16**：兄弟线性层合并打包、跨架构 Triton 融合算子（Attention/RoPE/Norm/Modulation/SwiGLU，见 [`src/robotics_kernels/common/`](src/robotics_kernels/common/)）、Cosmos 精确前缀 WanVAE 加速、分阶段 CUDA Graph 捕获。
  - **有损量化**：Ampere/Ada 对称 CUTLASS INT8/INT4（[`src/robotics_kernels/ampere_ada/`](src/robotics_kernels/ampere_ada/)）与 Blackwell/Thor FP8 E4M3、MXFP8、NVFP4 W4A4（[`src/robotics_kernels/blackwell/`](src/robotics_kernels/blackwell/)），配套 `norm`/`modulation`/`SwiGLU` 边界 PreQuant 融合以及 Cosmos DiT 渐进式 W4/W8 分档（`--quant-tier 0..10`，[`optimizations/cosmos/progressive.py`](src/robotics_bench/optimizations/cosmos/progressive.py)）。
- **入口与档案**：[`benchmarks/inference/run.py`](benchmarks/inference/run.py)（真实观测计时与数值对齐）、[`benchmarks/inference/bench_synthetic.py`](benchmarks/inference/bench_synthetic.py)（零权重跨设备三协议基准）、[`tools/build_blackwell.py`](tools/build_blackwell.py)、[跨设备基准档案](docs/cross-device-inference-benchmarks.md)、[Ψ₀ 无损优化地图](docs/psi0-lossless-optimization.md)、[πR² 无损优化地图](docs/pir2-lossless-optimization.md)。

### 2. 静态闭环异步与量化（`sync` vs `paper_async`）
- **实现架构**：将观测陈旧度（staleness）与宿主墙钟解耦。[`src/robotics_bench/static/runner.py`](src/robotics_bench/static/runner.py) 的 `run_episode()` 维护长度为 `overlap_actions + 1`（$n'+1$）的历史观测队列，在每个推理边界向 `engine.infer_chunk()` 喂入 $t-n'$ 同帧快照（图像与本体状态对齐）；[`src/robotics_bench/static/paper_async.py`](src/robotics_bench/static/paper_async.py) 按论文稳态周期公式 $T_{\text{cycle}} = n T_{\text{act}} + \max(0, T_{\text{inf}} - n' T_{\text{act}})$ 估算周期，不以宿主耗时替代论文周期。
- **LingBot-VA＋RoboTwin**：有状态流式 KV/VAE 使用 case 内专属 runner [`benchmarks/static/lingbot_robotwin/lingbot_runner.py`](benchmarks/static/lingbot_robotwin/lingbot_runner.py)（首块 16 条指令、后续 32 条、每 4 条按 `max(0, k−n′)` 采样延迟观测更新缓存，保留原始预测动作条件）。
- **代码分布**：引擎 [`src/robotics_bench/static/engines/`](src/robotics_bench/static/engines/)（`cosmos.py`、`lingbot.py`、`lingbot_server.py`）、仿真器适配 [`src/robotics_bench/static/simulators/`](src/robotics_bench/static/simulators/)（`libero.py`、`libero_lerobot.py`、`robocasa.py`、`robotwin.py`）、录屏 [`src/robotics_bench/static/video_recorder.py`](src/robotics_bench/static/video_recorder.py) 与 [`benchmarks/static/`](benchmarks/static/) 纯 CLI 入口。

### 3. 动态虚拟延迟控制与 §4.5 预测选点（KINETIX）
- **实现架构**：[`src/robotics_bench/dynamic/kinetix/`](src/robotics_bench/dynamic/kinetix/) 完整自包含 JAX/Flax RTC flow policy、KINETIX、Jax2D 物理内核与 12 个关卡 JSON（零外部仿真包依赖）。固定在原生物理网格（`physics_dt = 1/60 s`、`frame_skip = 2`、`control_dt = 33.33 ms`、`execute_horizon = 4`、`action_horizon = 8`）上按配对 seed 运行，无初始 prefetch、保留旧动作队列尾部。
- **粗粒度 vs 细粒度延迟协议**（[`protocol.py`](src/robotics_bench/dynamic/kinetix/protocol.py) 与 [`environment.py`](src/robotics_bench/dynamic/kinetix/environment.py)）：
  - `--mapping coarse`：将延迟四舍五入至整控制步（`33.33 ms`），全程走原生 `step_env` 无混合。
  - `--mapping fine`（默认）：保留连续分数延迟，在最多一个过渡物理步上按处理后执行器指令混合新旧动作，新旧候选共享同源控制噪声。
- **§4.5 Predictive TISED 流程**：[`benchmarks/dynamic/kinetix/studies/latency_study.py`](benchmarks/dynamic/kinetix/studies/latency_study.py) 与 [`analyze_latency_study.py`](benchmarks/dynamic/kinetix/studies/analyze_latency_study.py) 默认采用 `fine` 映射，以每个条件 1,024 个配对 seed 完成“规划 → 核对 → 校准 → 冻结预测 → 留出验证”闭环，覆盖 4 档硬件延迟档案（`local_ada`、`rtx3090`、`agx15`、`agx30`，见[硬件延迟档案](docs/kinetix-hardware-latencies.md)与[§4.5 研究指南](docs/kinetix-latency-study.md)）。

### 4. DynamicVLA＋DOM

[DOM](benchmarks/dynamic/dynamicvla_dom/README.md) 支持目标初速度倍率、额外等待、目标总时延和硬件时延表虚拟回放。流式执行时，仿真器按实际 40 ms 控制边界从动作块中选择有效指令。见[配对示例](docs/hands-on.md#dynamic)。

### 5. TISED 多层级加速比分解与失败惩罚统计
- **实现架构**：[`src/robotics_bench/statistics.py`](src/robotics_bench/statistics.py) 与 [`src/robotics_bench/summary.py`](src/robotics_bench/summary.py) 统一计算成功率、失败按预算惩罚的控制步数以及仅成功回合均值；[`tools/compare_speedups.py`](tools/compare_speedups.py) 相对固定 baseline 分别计算单次推理加速比、稳态 chunk 周期加速比、估算任务加速比与实测成功条件任务加速比（详见[加速比协议](docs/protocols/speedup-metrics.md)）。

<a id="quickstart"></a>

## 快速开始

### 1. 安装并检查公共环境

先安装 Python 3.10+ 和 uv，或使用 [Conda 启动环境](docs/environment_setup.en.md#bootstrap-on-linux-x86-64)。以下检查使用合成数据，无需 GPU 和模型权重。

```bash
git clone https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox.git
cd robotics-the-speedup-paradox
```

```bash
./repro setup
./repro doctor
./repro smoke
```

### 2. 选择实验

首次运行 `./repro init` 后，在 `.local/repro.json` 填写所选实验的路径。按[环境指南](docs/environment_setup.en.md#2-choose-a-runtime)准备对应的模型与模拟器。已有的 Conda 或 venv 解释器可以直接绑定。

| 实验 | 环境命令 | 复现步骤 |
| --- | --- | --- |
| Cosmos + LIBERO | `./repro setup cosmos_libero` | [`./repro run cosmos_libero`](docs/reproduce.md#cosmos-libero) |
| Cosmos + RoboCasa | `./repro setup cosmos_robocasa` | [`./repro run cosmos_robocasa`](docs/reproduce.md#robocasa) |
| π0.5 + LIBERO | `./repro doctor pi05_libero` | [`./repro run pi05_libero`](docs/reproduce.md#pi05) |
| LingBot + RoboTwin | `./repro doctor lingbot_robotwin` | [`./repro run lingbot_robotwin`](docs/reproduce.md#lingbot) |
| KINETIX | `./repro setup kinetix` | [`./repro run kinetix`](docs/reproduce.md#kinetix) |
| DynamicVLA + DOM | `./repro setup dynamicvla_dom` | [`./repro run dynamicvla_dom`](docs/reproduce.md#dom) |

从[统一任务清单](configs/tasks.yaml)选择任务，使用 [YAML 配方](docs/reproduce.md#choose-a-study) 规划和执行扫描。

```bash
./repro study tasks
./repro study plan static_quantization
```

### 3. 预检后运行

以 KINETIX 为例，先检查一个回合的计划。正式执行时去掉 `--dry-run` 并加 `--gpu 0`。进度条和 ETA 显示在当前终端，录像默认关闭。

```bash
./repro doctor kinetix
./repro run kinetix --levels grasp_easy --episodes 1 --dry-run \
  --output-dir runs/first-grasp
```

[静态量化与异步](docs/hands-on.md#static) · [动态质量与延迟](docs/hands-on.md#dynamic) · [跨设备计时](docs/reproduce.md#latency) · [§4.5 预测器](docs/kinetix-latency-study.md) · [指标定义](docs/protocols/speedup-metrics.md)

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
│   │   ├── models/                # 仓内原版 BF16 模型定义（π0.5、Cosmos、Ψ₀、πR²、DynamicVLA）
│   │   ├── optimizations/         # 单向注入的算子融合、量化与 CUDA Graph 适配层
│   │   ├── static/                # 静态评测引擎、模拟器适配、rollout runner 与 paper_async 协议
│   │   ├── dynamic/               # 自包含动态评测栈（kinetix、dynamicvla_dom）
│   │   ├── case_run.py            # 跨 case 公共 JSON/日志/EGL/覆盖率工具
│   │   ├── statistics.py          # 回合统计与失败预算惩罚
│   │   └── summary.py             # 离线实验日志汇总
│   └── robotics_kernels/          # 独立 BF16、INT、FP8、FP4 算子及硬件后端
├── tools/                         # 资源准备、加速比计算、实验汇总与 Blackwell 算子编译
├── examples/                      # 小型合成输入与使用示例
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

每次运行按入口保存配置与资源身份、逐回合记录、请求轨迹、日志和可选视频。所有 case 入口默认关闭录像。需要视频时加 `--record-video`。产物字段与时间范围见各 case 的输出表。

| 指标 | 口径 |
| --- | --- |
| 成功率 | 成功回合数 / 全部有效任务回合数；基础设施异常单独报告 |
| 全体控制步数 | 成功回合计实际步数，失败回合按声明预算惩罚 |
| 成功回合平均步数 / chunk | 仅以成功回合为分母；chunk 使用有记录的推理事件，零成功时为空 |
| 推理、动作块周期、任务加速比 | 分别相对同一 case 的固定 baseline 计算；测量范围与估计值单独声明 |

`paper_async` 按 case 的历史观测规则评估质量，其周期估计与实际宿主运行时间分别记录。完整 policy 推理计时见[推理 benchmark](benchmarks/inference/README.md)，论文口径与计算示例见[加速比协议](docs/protocols/speedup-metrics.md)。

已有静态实验可直接重新统计，无需加载模型：

```bash
./repro summary \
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

欢迎通过 [Issues](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/issues) 反馈问题，或按[贡献指南](CONTRIBUTING.md)提交 PR。公共 CI 运行 `ruff` 与 `compileall` 静态检查；GPU、模型资源与模拟器验收按具体 case 单独完成。

本项目自有代码采用 [MIT 许可证](LICENSE)。第三方源码保留各自许可，其中 DynamicVLA/DOM 派生代码受 S-Lab 非商业条款约束；权重与数据的许可分别适用。来源、版本和移植边界见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 及各模块的 `PROVENANCE.json`。

感谢 π0.5/OpenPI/LeRobot、VLASH、Cosmos Policy、LingBot-VA、DynamicVLA、LIBERO、RoboCasa、RoboTwin、RTC/KINETIX/Jax2D 和 CUTLASS 等上游项目；项目链接与归属记录见上述来源说明。
