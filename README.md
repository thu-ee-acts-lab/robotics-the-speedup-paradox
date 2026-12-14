# [CoRL 2026] Inference Engine for "The Speedup Paradox: Rethinking Inference Speed-Quality Trade-off in Embodied Tasks"

[![arXiv](https://img.shields.io/badge/arXiv-2606.28529-b31b1b.svg)](https://arxiv.org/abs/2606.28529)
[![CPU CI](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox/actions/workflows/cpu.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**English** | [中文](README.zh-CN.md)

**[\[CoRL 2026\] The Speedup Paradox: Rethinking Inference Speed-Quality Trade-off in Embodied Tasks](https://arxiv.org/abs/2606.28529)**

Yujin Wang, Junli Chen, Yixuan Li, Shunan Dong, Huazhong Yang, Yongpan Liu, Hongyang Jia


[Paper PDF](https://arxiv.org/pdf/2606.28529) · [Citation](#citation) · [Environment setup](docs/environment_setup.en.md) · [Hands-on](docs/hands-on.en.md) · [§4.5 predictor](docs/kinetix-latency-study.en.md) · [Contributing](CONTRIBUTING.md)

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
- **§4.5 Predictive TISED workflow**: [`benchmarks/dynamic/kinetix/studies/latency_study.py`](benchmarks/dynamic/kinetix/studies/latency_study.py) and [`analyze_latency_study.py`](benchmarks/dynamic/kinetix/studies/analyze_latency_study.py) run the paired-seed (`512` seeds/cell) verification → calibration → freeze → holdout verification pipeline across four hardware profiles (`local_ada`, `rtx3090`, `agx15`, `agx30`; see [hardware latency archive](docs/kinetix-hardware-latencies.md) and [§4.5 study guide](docs/kinetix-latency-study.en.md)).

### 4. Dynamic native streaming in continuous physics (DynamicVLA + DOM)
- **Design**: Two-process ZMQ architecture in [`src/robotics_bench/dynamic/dynamicvla_dom/`](src/robotics_bench/dynamic/dynamicvla_dom/) decouples the PyTorch model client ([`client.py`](src/robotics_bench/dynamic/dynamicvla_dom/client.py) + [`engine.py`](src/robotics_bench/dynamic/dynamicvla_dom/engine.py)) from the Isaac Sim server ([`server.py`](src/robotics_bench/dynamic/dynamicvla_dom/server.py) + `native/`). While inference runs, physics advances continuously at `0.04 s` using hold-last control; `(episode_id, observation_index)` tags prevent cross-reset action leakage, and `runner.py` separately accounts for generated chunks, applied chunks, and control steps.

### 5. TISED multi-level speedup decomposition & failure-budget statistics
- **Design**: [`src/robotics_bench/statistics.py`](src/robotics_bench/statistics.py) and [`src/robotics_bench/summary.py`](src/robotics_bench/summary.py) compute success rates, failure-penalized control steps (failed episodes penalized at `max_primitive_steps`), and success-conditioned means. [`tools/compare_speedups.py`](tools/compare_speedups.py) evaluates single-inference speedup, steady-state chunk-cycle speedup, estimated task speedup, and measured success-conditioned task speedup against a fixed baseline (see [speedup metrics protocol](docs/protocols/speedup-metrics.md)).

<a id="quickstart"></a>

## Quick start

### 1. Install the CPU tools

Python 3.11 or 3.12 is recommended. These tools require no GPU, checkpoint or simulator:

```bash
git clone https://github.com/thu-ee-acts-lab/robotics-the-speedup-paradox.git
cd robotics-the-speedup-paradox
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt

python tools/compare_speedups.py --input examples/speedups/synthetic.json --markdown
```

This example uses synthetic data. Optionally install the repository's Python package with `python -m pip install -e .`; model and simulator stacks require separate installation.

### 2. Core paper experiments: environment setup & runnable commands

Each case binds its own Python/simulator environment and local resource paths via explicit CLI flags. Run `--dry-run` first to preflight paths without touching the GPU, then remove `--dry-run` and pass `--gpu <id>`. Full container/asset installation is in [Environment setup](docs/environment_setup.en.md).

| Core experiment | Runtime stack & dependencies | Resource prep | Launcher |
| --- | --- | --- | --- |
| **Cosmos + LIBERO** (static async + quant) | Upstream Cosmos container + LIBERO (`robosuite`/MuJoCo) | `python tools/prepare_resources.py --case cosmos_libero`; pass resource paths via CLI flags | `benchmarks/static/cosmos_libero/run.sh` |
| **Cosmos + RoboCasa** (static async + quant, 3-cam `H=32`) | Upstream Cosmos container + RoboCasa fork (`robosuite 1.5.1`) | `python tools/prepare_resources.py --case cosmos_robocasa` + kitchen assets; pass resource paths via CLI flags | `benchmarks/static/cosmos_robocasa/run.sh` |
| **π0.5 + LIBERO** (static async) | LeRobot / VLASH evaluator env + LIBERO assets | `python tools/prepare_resources.py --case pi05_libero`; pass resource paths via CLI flags | `benchmarks/static/pi05_libero/run.sh` |
| **LingBot-VA + RoboTwin** (static async + KV/VAE history) | Separate LingBot model worker env + RoboTwin dual-arm simulator env | Local checkpoint & RoboTwin assets; pass resource paths via CLI flags | `benchmarks/static/lingbot_robotwin/run.sh` |
| **KINETIX** (dynamic quality–latency & §4.5 predictor) | **Zero external simulator deps** (owned JAX/Flax, KINETIX & Jax2D in `src/robotics_bench/dynamic/kinetix/`); install JAX GPU stack | RTC checkpoint; pass `--policy-dir` via CLI | `benchmarks/dynamic/kinetix/run.sh` |
| **DynamicVLA + DOM** (dynamic native streaming) | Separate DynamicVLA model env + Isaac Sim / Isaac Lab (`python.sh`) | Checkpoint + DOM USD scenes/objects; pass resource paths via CLI | `benchmarks/dynamic/dynamicvla_dom/run.sh` |

Use `sampling_steps` (s) per inference, `execute_horizon` (n) actions per chunk and `overlap_actions` (n′) for the observation offset. The episode ledger records generated chunks as `chunk_count` (N). See the [field mapping](docs/protocols/speedup-metrics.md).

#### A. Static async + quantization (Cosmos + LIBERO / RoboCasa)

Compare `sync` vs `paper_async` (`n′=2`) with progressive DiT quantization (`--precision int8` / `int4`, `--quant-tier 0..10`; T0 = all W8A8, T5 = 46 W4A4, T10 = all 280 W4A4). All paths are passed via explicit CLI flags (run `tools/prepare_resources.py --case cosmos_libero` first to obtain local paths):

```bash
# Sync BF16 baseline (add --dry-run first for CPU preflight)
bash benchmarks/static/cosmos_libero/run.sh \
  --cosmos-source /path/to/cosmos-policy \
  --checkpoint /path/to/Cosmos-Policy-LIBERO-Predict2-2B.pt \
  --vae-checkpoint /path/to/tokenizer.pth \
  --suite libero_object --task-ids 0 --episodes 2 \
  --seed 195 --env-seed 0 --execute-horizon 16 --sampling-steps 5 \
  --schedule sync --gpu 0 --output-dir runs/static/cosmos_libero/sync-bf16

# Combined paper_async (n'=2) + progressive tier T5 quantization
bash benchmarks/static/cosmos_libero/run.sh \
  --cosmos-source /path/to/cosmos-policy \
  --checkpoint /path/to/Cosmos-Policy-LIBERO-Predict2-2B.pt \
  --vae-checkpoint /path/to/tokenizer.pth \
  --suite libero_object --task-ids 0 --episodes 2 \
  --seed 195 --env-seed 0 --execute-horizon 16 --sampling-steps 5 \
  --precision int8 --quant-scope dit --quant-tier 5 --integer-tactic 1 \
  --schedule paper_async --overlap-actions 2 --gpu 0 \
  --output-dir runs/static/cosmos_libero/async-n2-t5
```

For three-camera kitchen tasks (`H=32`), use `benchmarks/static/cosmos_robocasa/run.sh` with `--robocasa-source`, `--controller-config`, `--task TurnOffMicrowave --layout-id 1 --style-id 1 --schedule paper_async --overlap-actions 2 --reference-run <sync-dir>` (same `--precision` / `--quant-tier` flags).

#### B. Static async (π0.5 + LIBERO)

Compare synchronous execution against `paper_async` (`n′=2`, default `n=5`):

```bash
# Sync baseline
bash benchmarks/static/pi05_libero/run.sh \
  --sim-source /path/to/vlash-sim \
  --checkpoint /path/to/pi05_libero_finetuned_v044 \
  --tokenizer /path/to/paligemma-3b-pt-224 \
  --suite libero_object --episodes 10 --batch-size 1 --seed 42 \
  --execute-horizon 5 --sampling-steps 10 \
  --schedule sync --gpu 0 --output-dir runs/static/pi05_libero/sync

# Paper async (n'=2)
bash benchmarks/static/pi05_libero/run.sh \
  --sim-source /path/to/vlash-sim \
  --checkpoint /path/to/pi05_libero_finetuned_v044 \
  --tokenizer /path/to/paligemma-3b-pt-224 \
  --suite libero_object --episodes 10 --batch-size 1 --seed 42 \
  --execute-horizon 5 --sampling-steps 10 \
  --schedule paper_async --overlap-actions 2 --gpu 0 \
  --output-dir runs/static/pi05_libero/async-n2
```

#### C. Dynamic quality–latency & §4.5 Predictive TISED (KINETIX)

Self-contained JAX/Jax2D execution — run a single-GPU `sampling steps × latency` grid, then run the §4.5 predictor workflow:

```bash
# Single-GPU quality–latency grid (fine fractional-delay mapping on native physics grid)
bash benchmarks/dynamic/kinetix/run.sh \
  --policy-dir /path/to/rtc-policies \
  --levels catapult --sampling-steps 1,3,5 --latencies-ms 0,25,50 \
  --mapping fine --episodes 16 --seed 0 --gpu 0 \
  --output-dir runs/dynamic/kinetix/grid

# Generate zero-delay s=1..5 trials for every task, then verify, calibrate, freeze and validate.
tasks=catapult,trampoline,mjc_half_cheetah,mjc_walker
python benchmarks/dynamic/kinetix/studies/flow_quality.py \
  --policy-dir /path/to/rtc-policies --levels "$tasks" \
  --python /path/to/kinetix-env/bin/python --gpus 0 \
  --episodes 512 --seed 0 --output-dir runs/dynamic/kinetix/quality-0ms
python benchmarks/dynamic/kinetix/studies/latency_study.py plan \
  --quality-run runs/dynamic/kinetix/quality-0ms \
  --policy-dir /path/to/rtc-policies --tasks "$tasks" \
  --episodes 512 --start-seed 0 --output-dir runs/dynamic/kinetix/study
python benchmarks/dynamic/kinetix/studies/latency_study.py finish \
  --study-dir runs/dynamic/kinetix/study --gpus 0 \
  --python /path/to/kinetix-env/bin/python --analysis-python /path/to/analysis-env/bin/python
```

#### D. Zero-checkpoint cross-device inference timing (Ada / Orin / Thor)

Benchmark `original`, `lossless`, and `lossy` protocols (auto-selecting `int8`/`int4` on Ampere/Ada or `fp8`/`fp4` on Blackwell/Thor) without downloading checkpoints or simulators:

```bash
python benchmarks/inference/bench_synthetic.py \
  --model psi0 --protocols original lossless lossy --precisions auto \
  --gpu 0 --warmup 3 --repeats 10 --profile \
  --output-dir runs/hw-bench/psi0
```

For DynamicVLA + DOM two-process streaming and full multi-step walkthroughs, see [DynamicVLA + DOM](benchmarks/dynamic/dynamicvla_dom/README.md), [Hands-on](docs/hands-on.en.md), and [§4.5 Predictive TISED](docs/kinetix-latency-study.en.md).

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

Each entry point saves configuration and resource identities, episode records, request traces, logs and optional videos. Video defaults off for static entry points and KINETIX, and on for DOM. See each case's output table for fields and timing scopes.

| Metric | Definition |
| --- | --- |
| Success rate | Successful episodes / all valid task episodes; infrastructure errors are reported separately |
| Overall control steps | Actual steps for successes, declared budget penalties for failures |
| Successful-episode mean steps / chunks | Successful episodes only; chunks use recorded inference events and zero-success means are undefined |
| Inference, chunk-cycle and task speedups | Separate ratios against a fixed baseline for the same case; measurement scopes and estimates are identified |

`paper_async` evaluates quality under each case's observation-history rules; estimated cycle time and actual host execution time are recorded separately. Complete-policy timing is covered by the [inference benchmark](benchmarks/inference/README.md), and paper-aligned definitions and examples by the [speedup protocol](docs/protocols/speedup-metrics.md).

Recompute statistics for an existing static experiment without loading a model:

```bash
python tools/summarize_experiment.py \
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
