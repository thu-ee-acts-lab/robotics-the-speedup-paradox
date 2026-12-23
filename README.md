# [CoRL 2026] Inference Engine for "The Speedup Paradox: Rethinking Inference Speed-Quality Trade-off in Embodied Tasks"

[![arXiv](https://img.shields.io/badge/arXiv-2606.28529-b31b1b.svg)](https://arxiv.org/abs/2606.28529)
[![CPU CI](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/actions/workflows/cpu.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**English** | [中文](README.zh-CN.md)

**[\[CoRL 2026\] The Speedup Paradox: Rethinking Inference Speed-Quality Trade-off in Embodied Tasks](https://arxiv.org/abs/2606.28529)**

Yujin Wang, Junli Chen, Yixuan Li, Shunan Dong, Huazhong Yang, Yongpan Liu, Hongyang Jia


[Paper PDF](https://arxiv.org/pdf/2606.28529) · [Citation](#citation) · [Environment setup](docs/environment_setup.en.md) · [Reproduction commands](docs/reproduce.md) · [Hands-on](docs/hands-on.en.md) · [§4.5 predictor](docs/kinetix-latency-study.en.md) · [Contributing](CONTRIBUTING.md)

Run embodied policies in simulation and compare inference optimizations. The project includes model engines, low-precision operators and experiment scripts for the paper above. Keep the model and task fixed, then compare how quantization, asynchronous execution and sampling steps affect inference time, task success and action count.

Start with a supported case below, prepare its model and simulator environment, and run a baseline plus the optimization you want to evaluate. Each guide links the required resources, commands and validation records. [Licensing and source provenance](THIRD_PARTY_NOTICES.md) are tracked separately.

[Overview](#overview) · [Supported tasks](#cases) · [Experiment modules](#experiments) · [Quick start](#quickstart) · [Architecture](#architecture) · [Metrics and outputs](#metrics) · [Contributors](#contributors)

<a id="overview"></a>

## Overview

**Faster inference does not necessarily finish a task faster.** The paper introduces TISED (Task-level Inference Speedup Effect Decomposition) to analyze speed–quality trade-offs in closed-loop execution. Static tasks may require more action chunks as action quality degrades. Dynamic tasks also depend on observation freshness and object motion, and hardware latency changes these trade-offs. [Paper](https://arxiv.org/abs/2606.28529)

The implementation separates four parts of an experiment:

- **Inference and lightweight execution**: separate inference engines, repository-owned model hot paths, and optional BF16 fusion, CUDA Graph, INT8/INT4 and progressive quantization.
- **Static evaluation**: per-case comparisons of synchronous execution and the paper's historical-observation abstraction, `paper_async`.
- **Dynamic evaluation**: sampling-step and virtual-latency experiments in KINETIX, plus native streaming execution in DynamicVLA + DOM.
- **Timing and statistics**: separate inference latency, control-step and task-success records, with speedups at distinct levels relative to a fixed baseline.

### Choose an experiment

| Goal | Start here |
| --- | --- |
| Replace selected Cosmos DiT layers with INT4 | [Progressive T0–T10 selection](docs/protocols/progressive-quantization.md) |
| Compare sync and paper-style observation delay | The static case guides below |
| Vary sampling steps and simulated latency | [Dynamic experiments](docs/hands-on.en.md#dynamic) |
| Predict sampling steps from calibrated quality and delay | [§4.5 predictive TISED: eight-step walkthrough](docs/kinetix-latency-study.en.md) |
| Run a moving-object task with streaming inference | [DynamicVLA + DOM](benchmarks/dynamic/dynamicvla_dom/README.md) |
| Measure complete-policy latency and task-level speedup | [Inference benchmark](benchmarks/inference/README.md) and [metric definitions](docs/protocols/speedup-metrics.md) |

<a id="cases"></a>

## Supported models and tasks

Each **case** pairs a model with a task environment and provides its own launcher and setup instructions. Choose one of the combinations below.

| Type | Case / run guide | Current implementation |
| --- | --- | --- |
| Static | [π0.5 + LIBERO](benchmarks/static/pi05_libero/README.md) | LeRobot/VLASH evaluator bridge; original-precision `sync` / `paper_async`; optional repository-owned model execution |
| Static | [Cosmos + LIBERO](benchmarks/static/cosmos_libero/README.md) | Separate engine and single-environment runner; `sync` / `paper_async`; optional BF16 optimizations and INT8/INT4 |
| Static | [Cosmos + RoboCasa](benchmarks/static/cosmos_robocasa/README.md) | Three-camera kitchen tasks with initialization checks; shared Cosmos optimizations and a separate task contract |
| Static | [LingBot-VA + RoboTwin](benchmarks/static/lingbot_robotwin/README.md) | Separate model worker and dual-arm simulator; `sync` / `paper_async` with delayed complete observation history |
| Dynamic | [RTC flow policy + KINETIX](benchmarks/dynamic/kinetix/README.md) | Repository-owned JAX/Flax model, KINETIX/Jax2D and 12 levels; sampling-step experiments with `coarse` / `fine` latency mapping |
| Dynamic | [DynamicVLA + DOM](benchmarks/dynamic/dynamicvla_dom/README.md) | Repository-owned model and DOM execution source; separate model/Isaac processes; native non-streaming / streaming |

Static `paper_async` and dynamic streaming use separate execution protocols. KINETIX `fine` approximates fractional delays in actuator-command space while preserving the native physics grid. DOM keeps advancing during inference and handles expired predictions through its native action queue. See the case guides for protocol details.

Optimizations are explicitly enabled within each engine's supported scope. Module coverage, hardware backends and validation limits are documented in the [inference guide](benchmarks/inference/README.md), [Cosmos quantization guide](docs/cosmos-quantization.md) and [operator guide](src/robotics_kernels/README.md).

<a id="experiments"></a>

## Core paper experiment modules & implementation

The codebase maps each major experimental module in the paper to a dedicated, decoupled subsystem:

### 1. Inference optimization & cross-hardware kernel backends (Lossless BF16 + INT8/INT4 + FP8/NVFP4)
- **Design**: Unmodified BF16 reference models live in [`src/robotics_bench/models/`](src/robotics_bench/models/) (`cosmos`, `pi05`, `psi0`, `pir2`, `dynamicvla`) with zero optimization imports. Opt-in adapters in [`src/robotics_bench/optimizations/`](src/robotics_bench/optimizations/) inject optimizations via a reversible context manager (`Patches`), restoring the original model on exit.
- **Optimization ladder**:
  - **Lossless BF16**: sibling linear packing, fused Triton attention/RoPE/norm/modulation/SwiGLU kernels ([`src/robotics_kernels/common/`](src/robotics_kernels/common/)), Cosmos exact-prefix WanVAE acceleration, and stage-wise CUDA Graph capture.
  - **Lossy quantization**: Ampere/Ada symmetric CUTLASS INT8/INT4 (`src/robotics_kernels/ampere_ada/`) and Blackwell/Thor FP8 E4M3, MXFP8, and NVFP4 W4A4 (`src/robotics_kernels/blackwell/`), with fused pre-quantization epilogues (`norm`/`modulation`/`SwiGLU` → packed quantized input) and progressive Cosmos DiT W4/W8 tiers (`--quant-tier 0..10` in [`optimizations/cosmos/progressive.py`](src/robotics_bench/optimizations/cosmos/progressive.py)).
- **Entry points & docs**: [`benchmarks/inference/run.py`](benchmarks/inference/run.py) (real-input policy timing + parity), [`benchmarks/inference/bench_synthetic.py`](benchmarks/inference/bench_synthetic.py) (zero-checkpoint cross-device timing), [`tools/build_blackwell.py`](tools/build_blackwell.py), [cross-device benchmark archive](docs/cross-device-inference-benchmarks.md), [Ψ₀ lossless map](docs/psi0-lossless-optimization.md), [πR² lossless map](docs/pir2-lossless-optimization.md).

### 2. Static closed-loop async & quantization (`sync` vs `paper_async`)
- **Design**: Evaluates observation staleness independently of host wall time. In [`src/robotics_bench/static/runner.py`](src/robotics_bench/static/runner.py), `run_episode()` maintains a primitive-step history deque of length `overlap_actions + 1` (`n′ + 1`) and feeds snapshot `t − n′` (same-snapshot images + proprioception) to `engine.infer_chunk()`. [`src/robotics_bench/static/paper_async.py`](src/robotics_bench/static/paper_async.py) computes the steady-state cycle model $T_{\text{cycle}} = n T_{\text{act}} + \max(0, T_{\text{inf}} - n' T_{\text{act}})$ without using host runtime as a paper cycle.
- **LingBot-VA + RoboTwin**: Stateful KV/VAE streaming uses its case-local runner [`benchmarks/static/lingbot_robotwin/lingbot_runner.py`](benchmarks/static/lingbot_robotwin/lingbot_runner.py) (16 commands on chunk 1, 32 thereafter, keyframe cache updates every 4 commands from `max(0, k − n′)` while preserving native predicted-action conditioning).
- **Code map**: engines in [`src/robotics_bench/static/engines/`](src/robotics_bench/static/engines/) (`cosmos.py`, `lingbot.py`, `lingbot_server.py`), simulator adapters in [`src/robotics_bench/static/simulators/`](src/robotics_bench/static/simulators/) (`libero.py`, `libero_lerobot.py`, `robocasa.py`, `robotwin.py`), video capture in [`src/robotics_bench/static/video_recorder.py`](src/robotics_bench/static/video_recorder.py), and pure-CLI launchers in [`benchmarks/static/`](benchmarks/static/).

### 3. Dynamic virtual-latency control & §4.5 Predictive TISED (KINETIX)
- **Design**: Fully self-contained JAX/Flax RTC flow policy + KINETIX + Jax2D physics + 12 bundled levels in [`src/robotics_bench/dynamic/kinetix/`](src/robotics_bench/dynamic/kinetix/) (zero external simulator package dependencies). Runs on the fixed native physics grid (`physics_dt = 1/60 s`, `frame_skip = 2`, `control_dt = 33.33 ms`, `execute_horizon = 4`, `action_horizon = 8`) with paired seeds, no initial prefetch, and old-action tail retention.
- **Coarse vs fine delay protocols** ([`protocol.py`](src/robotics_bench/dynamic/kinetix/protocol.py) & [`environment.py`](src/robotics_bench/dynamic/kinetix/environment.py)):
  - `--mapping coarse`: rounds virtual delay to integer control periods (`33.33 ms`) and executes unmodified native `step_env`.
  - `--mapping fine` (default): keeps continuous latency on the same native grid by blending processed actuator commands on at most one transition physics slot with shared control noise.
- **§4.5 Predictive TISED workflow**: [`benchmarks/dynamic/kinetix/studies/latency_study.py`](benchmarks/dynamic/kinetix/studies/latency_study.py) and [`analyze_latency_study.py`](benchmarks/dynamic/kinetix/studies/analyze_latency_study.py) run the paired-seed (`1024` seeds/cell, `fine` mapping) verification → calibration → freeze → holdout verification pipeline across four hardware profiles (`local_ada`, `rtx3090`, `agx15`, `agx30`; see [hardware latency archive](docs/kinetix-hardware-latencies.md) and [§4.5 study guide](docs/kinetix-latency-study.en.md)).

### 4. DynamicVLA + DOM

[DOM](benchmarks/dynamic/dynamicvla_dom/README.md) supports target velocity scaling, extra or target wall time per generation, and virtual latency replay from hardware profiles. During streaming, the simulator selects a valid action from each prediction at the actual 40 ms control boundary. See the [paired example](docs/hands-on.en.md#dynamic).

### 5. TISED multi-level speedup decomposition & failure-budget statistics
- **Design**: [`src/robotics_bench/statistics.py`](src/robotics_bench/statistics.py) and [`src/robotics_bench/summary.py`](src/robotics_bench/summary.py) compute success rates, failure-penalized control steps (failed episodes penalized at `max_primitive_steps`), and success-conditioned means. [`tools/compare_speedups.py`](tools/compare_speedups.py) evaluates single-inference speedup, steady-state chunk-cycle speedup, estimated task speedup, and measured success-conditioned task speedup against a fixed baseline (see [speedup metrics protocol](docs/protocols/speedup-metrics.md)).

<a id="quickstart"></a>

## Quick start

### 1. Set up the shared tools

Use Python 3.10+ and uv, or follow the [Conda setup](docs/environment_setup.en.md#bootstrap-on-linux-x86-64). The CPU smoke check uses synthetic data and needs no GPU or checkpoint.

```bash
git clone https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox.git
cd robotics-the-speedup-paradox
```

```bash
./repro setup
./repro doctor
./repro smoke
```

### 2. Choose an experiment

Run `./repro init` once and edit the paths for your case in `.local/repro.json`. Follow the [runtime guide](docs/environment_setup.en.md#2-choose-a-runtime) for model dependencies, simulator assets and existing Conda or venv interpreters.

| Experiment | Setup or check | Run guide |
| --- | --- | --- |
| Cosmos + LIBERO | `./repro setup cosmos_libero` | [`./repro run cosmos_libero`](docs/reproduce.md#cosmos-libero) |
| Cosmos + RoboCasa | `./repro setup cosmos_robocasa` | [`./repro run cosmos_robocasa`](docs/reproduce.md#robocasa) |
| π0.5 + LIBERO | `./repro doctor pi05_libero` | [`./repro run pi05_libero`](docs/reproduce.md#pi05) |
| LingBot + RoboTwin | `./repro doctor lingbot_robotwin` | [`./repro run lingbot_robotwin`](docs/reproduce.md#lingbot) |
| KINETIX | `./repro setup kinetix` | [`./repro run kinetix`](docs/reproduce.md#kinetix) |
| DynamicVLA + DOM | `./repro setup dynamicvla_dom` | [`./repro run dynamicvla_dom`](docs/reproduce.md#dom) |

Choose from the [task catalog](configs/tasks.yaml) and use [YAML studies](docs/reproduce.md#choose-a-study) to plan or resume a sweep.

```bash
./repro study tasks
./repro study plan static_quantization
```

### 3. Preview a run

Check one KINETIX episode first. Replace `--dry-run` with `--gpu 0` to run it. The launch terminal shows progress and ETA. Video defaults to off.

```bash
./repro doctor kinetix
./repro run kinetix --levels grasp_easy --episodes 1 --dry-run \
  --output-dir runs/first-grasp
```

[Static quantization and overlap](docs/hands-on.en.md#static) · [Dynamic quality and delay](docs/hands-on.en.md#dynamic) · [Cross-device timing](docs/reproduce.md#latency) · [§4.5 predictor](docs/kinetix-latency-study.en.md) · [Metric definitions](docs/protocols/speedup-metrics.md)

<a id="architecture"></a>

## Architecture

```text
robotics-the-speedup-paradox/
├── benchmarks/
│   ├── static/                    # PI0.5/LIBERO, Cosmos/LIBERO, Cosmos/RoboCasa, LingBot/RoboTwin
│   ├── dynamic/                   # Separate KINETIX and DynamicVLA/DOM entry points
│   └── inference/                 # Complete-policy timing, numerical checks and optimization comparisons
├── src/
│   ├── robotics_bench/
│   │   ├── models/                # Repository-owned BF16 model definitions (PI0.5, Cosmos, Psi0, PiR2, DynamicVLA)
│   │   ├── optimizations/         # Opt-in fusion, quantization, and CUDA Graph adapters
│   │   ├── static/                # Static engines, simulator adapters, rollout runner, and paper_async protocol
│   │   ├── dynamic/               # Self-contained dynamic stacks (kinetix, dynamicvla_dom)
│   │   ├── case_run.py            # Shared JSON, logging, EGL, and coverage helpers
│   │   ├── statistics.py          # Episode statistics and failure-budget penalties
│   │   └── summary.py             # Offline experiment ledger summary CLI
│   └── robotics_kernels/          # Separate BF16/INT/FP8/FP4 operators and hardware backends
├── tools/                         # Resource prep, speedup ratios, experiment summaries, and Blackwell builds
├── examples/                      # Small synthetic inputs and usage examples
├── docs/                          # Environments, architecture and experiment protocols
└── .github/                       # CPU CI, issue and PR templates
```

Each case runner connects inference to its simulator. Static and dynamic schedules are maintained separately and share statistics and low-level tools. External frameworks, SDKs and simulators whose source has not been migrated remain case-specific dependencies.

```mermaid
flowchart TB
    accTitle: Static and Dynamic Experiment Architecture
    accDescr: Case entry points select separate static and dynamic runners, which call their bound models and simulators and emit experiment records.
    case_entry["Case CLI and resource configuration"] --> static_runner["Static runners<br/>sync / paper_async"]
    case_entry --> dynamic_runner["Dynamic runners<br/>KINETIX / DOM"]
    static_runner <--> static_model["PI0.5 / Cosmos / LingBot engines"]
    static_runner <--> static_sim["LIBERO / RoboCasa / RoboTwin"]
    dynamic_runner <--> dynamic_model["KINETIX flow / DynamicVLA"]
    dynamic_runner <--> dynamic_sim["KINETIX + Jax2D / DOM + Isaac"]
    static_runner --> artifacts["Episodes, requests, videos and statistics"]
    dynamic_runner --> artifacts
```

The diagram groups the case bindings listed above. The [architecture guide](docs/architecture.md) describes responsibilities, call paths and action lifecycles. The [operator guide](src/robotics_kernels/README.md) covers formats, loading, packing and execution layers.

<a id="metrics"></a>

## Metrics and experiment outputs

Each entry point saves configuration and resource identities, episode records, request traces, logs and optional videos. Episode recording defaults to off. Add `--record-video` to a case launcher to save videos. See each case's output table for fields and timing scopes.

| Metric | Definition |
| --- | --- |
| Success rate | Successful episodes / all valid task episodes; infrastructure errors are reported separately |
| Overall control steps | Actual steps for successes, declared budget penalties for failures |
| Successful-episode mean steps / chunks | Successful episodes only; chunks use recorded inference events and zero-success means are undefined |
| Inference, chunk-cycle and task speedups | Separate ratios against a fixed baseline for the same case; measurement scopes and estimates are identified |

`paper_async` evaluates quality under each case's observation-history rules; estimated cycle time and actual host execution time are recorded separately. Complete-policy timing is covered by the [inference benchmark](benchmarks/inference/README.md), and paper-aligned definitions and examples by the [speedup protocol](docs/protocols/speedup-metrics.md).

Recompute statistics for an existing static experiment without loading a model:

```bash
./repro summary \
  --input runs/static/cosmos_robocasa/demo-001 --per-task
```

KINETIX and DOM provide their own summaries. Generated experiment data, videos, figures and reports stay in ignored `runs/` directories; machine configuration and scratch records stay in `.local/`.

<a id="contributors"></a>

## Contributors

<a href="https://github.com/MarwinChen"><img src="https://avatars.githubusercontent.com/u/161196436?v=4&amp;s=96" width="64" height="64" alt="MarwinChen's GitHub avatar" /></a>

**[Chen Junli (@MarwinChen)](https://github.com/MarwinChen)**

- **LingBot-VA evaluation tooling:** per-episode success, timing and action-stability summaries with CSV, JSON and Markdown output. [PR #8](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/pull/8)
- **KV read-window pruning contracts:** separate visual/action token budgets, a CPU reference selector and boundary tests. [PR #10](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/pull/10)

<a id="citation"></a>

## Citation

If this project or paper helps your research, please cite:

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

## Contributing, license and acknowledgments

Report issues via [Issues](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/issues) or open a PR following [CONTRIBUTING.md](CONTRIBUTING.md). Public CI runs `ruff` and `compileall` checks; GPU, model and simulator validation are run per case.

Repository-owned code is licensed under the [MIT License](LICENSE). Third-party sources retain their own licenses (DynamicVLA/DOM derivatives carry S-Lab non-commercial terms; weights and datasets carry their own terms); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and per-module `PROVENANCE.json`.

Thanks to π0.5/OpenPI/LeRobot, VLASH, Cosmos Policy, LingBot-VA, DynamicVLA, LIBERO, RoboCasa, RoboTwin, RTC/KINETIX/Jax2D and CUTLASS.
