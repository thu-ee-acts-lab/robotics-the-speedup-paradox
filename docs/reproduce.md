# Reproducing the simulation experiments

[Reproduction environment](../environments/README.md) · [Asset setup](environment_setup.en.md) · [Paper](https://arxiv.org/pdf/2606.28529v3) · [Metric definitions](protocols/speedup-metrics.md)

Pick an experiment and follow its steps in order. Each section lists the inputs you need and where to find the results.

| Paper section | Experiment | What to compare |
| --- | --- | --- |
| §4.2 | [Cosmos + RoboCasa](#robocasa) · [LIBERO pilot](#cosmos-libero) | Precision, success rate and action chunks |
| §4.2 | [π0.5 + LIBERO](#pi05) | Observation delay at a fixed execution horizon |
| §4.2 | [LingBot + RoboTwin](#lingbot) | Baseline rollouts and the CPU pruning example |
| §4.3 | [KINETIX](#kinetix) | Zero delay versus AGX 15W replay |
| §4.3–4.4 | [DynamicVLA + DOM-CR](#dom) | Object speed, sampling steps and hardware latency |
| §4.4 | [Forward latency](#latency) | Model timing across devices |
| §4.5 | [Predictive TISED](#predictor) | Predicted versus measured success rates |

Complete the [one-time setup](../environments/README.md) for your case, then run the commands below from the repository root. Keep interpreter and asset paths in `.local/repro.json`. Choose idle GPU IDs for your machine.

### Choose a study

[Study recipes](../configs/README.md) hold the experiment settings. The [task catalog](../configs/tasks.yaml) lists the available inputs across all six cases. Use `--all-tasks` to expand the task set explicitly.

```bash
./repro study list
./repro study tasks
```

Each study writes to `runs/studies/NAME/`. Repeat a run to resume, or supply a new `--output-dir` for an independent run. The launch terminal displays progress and ETA. Video is off by default. [Record one episode](#video) separately.

<a id="robocasa"></a>
## Cosmos + RoboCasa

Compare two kitchen tasks across seven precision settings. Each run uses 50 initial states, three cameras, five sampling steps and 16 executed actions per 32-action prediction. The repository uses a BF16 baseline. The paper reports FP16.

### 1. Check the kitchen setup

Use the [RoboCasa environment](environment_setup.en.md#robocasa-resources-and-first-run) with robosuite 1.5.1. The policy directory should contain the checkpoint, dataset statistics and T5 embeddings. Keep the VAE and controller paths separate.

Preview the resolved plan before loading the model. This leaves the output directory untouched.

```bash
./repro run cosmos_robocasa --task TurnOffMicrowave --episodes 1 --dry-run \
  --output-dir runs/repro/robocasa/check
```

### 2. Preview the sweep

The [recipe](../configs/studies/static_quantization.yaml) pairs every quantized point with its task’s BF16 reference. T0 uses W8A8. T1–T5 progressively switch selected layers to W4A4.

```bash
./repro study plan static_quantization
```

### 3. Run the comparison

For a smaller run, append `--select task=TurnOffMicrowave --select quant_tier=5`. The runner includes that task's baseline and checks the initial state, scene XML and instruction before each candidate rollout.

```bash
./repro study run static_quantization --gpu 0
```

### 4. Compare results

Inspect `runs/studies/static_quantization/report.md` for success rate and mean chunks across successful episodes. A zero-success condition has no conditional mean.

```bash
./repro study report static_quantization
```

<a id="cosmos-libero"></a>
## Cosmos + LIBERO pilot

Use the [LIBERO environment](environment_setup.en.md#libero-resources-and-first-run) and its own checkpoint. This short run compares two BF16 configurations and three integer tiers on the same two initial states. Each prediction and execution spans 16 actions.

```bash
./repro study run cosmos_libero_pilot --gpu 0
```

Use the link in the study report to open the pilot’s native `summary.md` for inference latency and estimated task speedup.

```bash
./repro study report cosmos_libero_pilot
```

<a id="pi05"></a>
## π0.5 + LIBERO

Use the [π0.5 evaluator environment](environment_setup.en.md#4-bind-runtime-paths). This example covers the object suite. The paper’s static result averages four tasks.

The [recipe](../configs/studies/static_async.yaml) holds the policy, initial-state budget and sampling count fixed. It compares synchronous execution with four historical observation offsets.

```bash
./repro study plan static_async
```

```bash
./repro study run static_async --gpu 0
```

Check the matched initial states and compare successful-episode chunk counts in the report.

```bash
./repro study report static_async
```

<a id="lingbot"></a>
## LingBot + RoboTwin

### 1. Run the baseline

The launcher uses `python.robotwin` for simulation and `python.lingbot` for the model. The [baseline](../configs/studies/lingbot_baseline.yaml) runs 50 episodes on the three-bowl task.

```bash
./repro study run lingbot_baseline --gpu 0
./repro study report lingbot_baseline
```

### 2. Check the KV window selector on CPU

The [selector](../benchmarks/static/lingbot_robotwin/KV_READ_WINDOW.md) prints which synthetic cache slots remain readable. GPU pruning is not integrated into the model worker.

```bash
./repro kv-window \
  --input benchmarks/static/lingbot_robotwin/kv_read_window.synthetic.json
```

<a id="kinetix"></a>
## KINETIX latency replay

Use the [RTC checkpoints](environment_setup.en.md#prepare-checkpoints) for the six levels below. Both runs use the same 128 seeds per condition. The paper’s §4.3 comparison maps latency to whole control intervals with `coarse`.

### 1. Inspect the replay profiles

The [recipe](../configs/studies/kinetix_latency.yaml) pairs each sampling count with its [Table 6](https://arxiv.org/html/2606.28529v3#A2.SS2) latency. The AGX 15W values map to zero, one and two control steps.

```bash
./repro study plan kinetix_latency
```

### 2. Run and compare

Both profiles use the same virtual clock and seeds. Compare their per-task success rates in the native summaries linked from `runs/studies/kinetix_latency/report.md`.

```bash
./repro study run kinetix_latency --gpu 0
./repro study report kinetix_latency
```

<a id="dom"></a>
## DynamicVLA + DOM-CR

### 1. Capture a policy input

Use the [DOM setup](environment_setup.en.md#dynamicvla--dom) with a trained checkpoint. Replace `1-1_example.json` with a scene from your test directory. This single episode saves a two-frame observation window and its JSON metadata for timing.

```bash
./repro run dynamicvla_dom --env-cfg /path/to/dom_tests/1-1_example.json \
  --model-gpu 0 --sim-gpu 1 \
  --episodes 1 --seed 42 --output-dir runs/repro/dom-input
```

<a id="dom-timing"></a>
### 2. Measure forward latency for replay

Use the same observation window and matching JSON file on each device. This measures forward latency with random weights. For a local wall-clock run, skip this step and omit `--latency-profile` in step 3.

```bash
./repro study run hardware_latency --select case=dynamicvla_dom \
  --profile-id device_a --gpu 0 \
  --input runs/repro/dom-input/observations/000000-window.npz
```

<a id="dom-plan"></a>
### 3. Check the comparison

The [DOM recipe](../configs/studies/dynamic_sampling.yaml) crosses two speeds with four sampling counts. Ten scenes with five seeds each give 50 trials per condition and hardware profile.

```bash
./repro study plan dynamic_sampling
```

### 4. Run or resume

Use the timing CSV for virtual replay. The example assumes the first attempt completed. After a retry, use the path shown by `./repro study status hardware_latency --profile-id device_a`. Omit the last line for the local wall clock. The native DOM scheduler skips previously confirmed trials.

```bash
./repro study run dynamic_sampling --tests-dir /path/to/dom_tests \
  --model-gpu 0 --sim-gpu 1 \
  --latency-profile runs/studies/hardware_latency/device_a/dynamicvla_dom/attempt-001/latency.csv
```

Read `summary.csv` and `per_scene.csv` in `runs/studies/dynamic_sampling/dom/`.

```bash
./repro study report dynamic_sampling
```

<a id="latency"></a>
## Model forward latency

Use the same [timing recipe](../configs/studies/hardware_latency.yaml) on each device. It sets the sampling counts, seed, five warmup calls and 21 measured calls per input. Timing uses random weights. Task evaluation uses trained checkpoints.

```bash
./repro study plan hardware_latency
```

### RoboCasa timing

Choose a distinct profile ID for each device and power setting. This example uses three cameras and five sampling steps. For DynamicVLA, use the [captured window](#dom-timing).

```bash
./repro study run hardware_latency --select case=cosmos_robocasa \
  --profile-id device_a --gpu 0
```

```bash
./repro study status hardware_latency --profile-id device_a
./repro study report hardware_latency --profile-id device_a
```

### Compare devices

Each completed attempt contains raw samples in `measurements.json` and medians in `latency.csv`. Copy the two [DOM attempts](../benchmarks/inference/latency.md) to one machine. Keep the input files with each attempt. Use the merged CSV in the [DOM replay](#dom-plan).

```bash
./repro profile dynamicvla_dom merge \
  --runs runs/studies/hardware_latency/device_a/dynamicvla_dom/attempt-001 \
         runs/studies/hardware_latency/device_b/dynamicvla_dom/attempt-001 \
  --output-dir runs/repro/latency/combined
```

### Compare optimization protocols

The [synthetic benchmark](../configs/studies/cross_device_inference.yaml) compares original BF16, optimized BF16 and quantized variants. Bind the [inference runtime](../environments/README.md#additional-scripts) before running. See the [hardware guide](cross-device-inference-benchmarks.md) for build requirements.

```bash
./repro study plan cross_device_inference --select model=cosmos_robocasa
```

```bash
./repro study run cross_device_inference --select model=cosmos_robocasa \
  --profile-id device_a --gpu 0
```

```bash
./repro study report cross_device_inference --profile-id device_a
```

The report lists synchronized wall and GPU event medians separately. Check the resolved precisions and raw samples in each attempt’s `summary.json`.

<a id="predictor"></a>
## Predictive TISED

The [§4.5 study](kinetix-latency-study.en.md) uses Grasp, Half-cheetah and Walker, with the same 1,024 seeds per condition. The default `fine` mapping preserves fractional delays on the native physics grid.

### 1. Inspect the tasks and calibration grid

The [recipe](../configs/studies/predictive_tised.yaml) defines nine delays at five sampling steps. Zero delay reuses the quality sweep. The plan counts 15,360 quality, 24,576 additional calibration and 61,440 validation episodes across the [four archived profiles](kinetix-hardware-latencies.md). Set `calibration.include_coarse` to `true` in a copy for the optional comparison.

```bash
./repro study plan predictive_tised
```

### 2. Calibrate, freeze and validate

The study collects zero-delay data and freezes predictions before mapped validation. To reuse an existing compatible quality sweep, add `--quality-run /path/to/quality`.

```bash
./repro study run predictive_tised --gpus 0
```

### 3. Inspect results

Compare predicted and observed best sampling counts in `runs/studies/predictive_tised/predictor/analysis/report.md`.

```bash
./repro study status predictive_tised
./repro study report predictive_tised
```

<a id="video"></a>
## Optional video

Record a separate example to keep video encoding out of the sweep. For [RoboCasa](#robocasa), run one episode and inspect `runs/repro/video-robocasa/videos/`.

```bash
./repro run cosmos_robocasa --task TurnOffMicrowave --episodes 1 --record-video \
  --output-dir runs/repro/video-robocasa
```

For DOM, add `--record-video` to the [single-episode command](#dom) and change its output directory to `runs/repro/video-dom`. For a full DOM-CR study, add `--record-video` to the first `study run` command and keep it when resuming.
