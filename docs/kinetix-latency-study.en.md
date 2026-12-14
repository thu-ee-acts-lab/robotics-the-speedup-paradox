# Predictive TISED: choose sampling steps from calibrated responses

[中文](kinetix-latency-study.md) · [Experiment hands-on guide](hands-on.en.md) · [Environment setup](environment_setup.en.md) · [Single KINETIX run](../benchmarks/dynamic/kinetix/README.md)

How many sampling steps should you use on a different GPU? This tutorial follows [paper §4.5, Predictive TISED](https://arxiv.org/html/2606.28529v3#S4.SS5): measure policy quality, the effect of delay and hardware inference time, use them to predict the best sampling count for each platform, then run experiments to check those predictions.

Start with one task, follow the steps below, then add tasks or episodes. Set up the JAX environment and RTC checkpoint before starting.

## How the predictor works

Use **s** for sampling steps, selected by `--sampling-steps`. This is separate from the number of action chunks generated during an episode. Build three inputs for each task:

| Input | How to measure it | Question answered |
| --- | --- | --- |
| `G(s)`: zero-delay success rate | Run s=1–5 with delay fixed to zero | How does the policy's task quality change with computation? |
| `H_mode(D)`: relative delay response | Fix s=5, sweep delay and normalize by zero-delay success | How does waiting for a result affect success? |
| `L_hardware(s)`: hardware latency | Measure complete action generation at s=1–5 on each platform | How long does this configuration take on that platform? |

Compose the prediction as:

$$
\widehat P_{h,m}(s)=\operatorname{clip}\!\left(G(s)\,H_m\!\left(d_m(L_h(s))\right),0,1\right).
$$

`d_m` is the delay mapping: fine retains the requested milliseconds; coarse rounds to a control period. For example, a zero-delay success rate of 0.8 and a relative delay factor of 0.75 produce a prediction of 0.6. These are illustrative values. Evaluate s=1–5 and select the integer with the highest predicted success, choosing the smaller s on ties.

The paper expresses the quality term as `acc_5 × g(alpha_Ada(s))`, where `alpha_Ada(s)=Tinf,Ada(s)/Tinf,Ada(5)`. **All hardware platforms share the same quality term for a given s.** Changing hardware replaces only the latency supplied to the delay response. [Paper Appendix B.2](https://arxiv.org/html/2606.28529v3#A2.SS2)

```mermaid
flowchart LR
    accTitle: Predictive TISED experiment workflow
    accDescr: Independent quality, delay and hardware inputs produce frozen predictions before hardware-mapped validation and comparison.
    quality["Zero-delay quality G(s)"] --> freeze["Compose and freeze predictions"]
    delay["Delay response H(D)"] --> freeze
    hardware["Hardware latency L_h(s)"] --> freeze
    freeze --> validation["Run mapped conditions"]
    validation --> report["Compare predictions and selections"]
```

The commands below run the predictor provided in this repository. See [the implementation](../benchmarks/dynamic/kinetix/studies/analyze_latency_study.py) if you want to inspect the fitting methods.

This workflow uses [PCHIP interpolation and Hill or constant delay fits](../benchmarks/dynamic/kinetix/studies/fitting.py), with a lookup table for coarse delays. The default study uses four tasks and 512 paired seeds per cell. Figure 6 uses three tasks, 1,024 seeds per cell and different response families.

The [record reader](../benchmarks/dynamic/kinetix/studies/records.py) accepts nested `options` and older flat run manifests. It maps `flow_steps` to `sampling_steps` and `inference_calls` to `chunk_count` when reading older trials. Hardware CSV files also accept `flow_steps`. Re-plan older studies with the original quality trials to use the new execution IDs. Reuse checks checkpoint paths, task settings, effective delays and seed coverage. Keep the source files unchanged because in-place replacements can go undetected.

## Timing and experiment conditions

Both modes retain `physics_dt=1/60 s` and `frame_skip=2`: one control command takes 33.333 ms. The policy predicts eight commands and executes four before replanning. Fine mixes old/new actuator commands within the native physics slots; coarse uses nearest-even rounding to control periods. `native-blend` and `legacy-round` are compatibility aliases. See the [KINETIX delay protocol](../benchmarks/dynamic/kinetix/README.md#fine细粒度延迟) for the equations.

Calibration fixes s=5. Fine uses nine delays from 0 to 66.667 ms in 8.333 ms increments; coarse uses 0, 33.333 and 66.667 ms. Old/new commands share control noise, the initial old queue contains zero actions, and collision, joint and terminal checks retain the native physics grid.

The default hardware input is the [four-profile latency CSV](data/kinetix-hardware-latencies-20260811.csv): `local_ada`, `rtx3090`, `agx15` and `agx30`, each containing s=1–5. This archive contains historical PyTorch eager FP16 timings with same-architecture random weights. Using it with the trained JAX FP32 policy defines a **hardware-latency replay scenario**. For your own measurements, provide `--hardware-profiles` in the same CSV structure and record the model, dtype, timing scope and hardware identity. Mapped delays must remain within the calibration range.

## 1. Prepare runtime and analysis environments

Use the interpreters and checkpoint directory from an existing successful KINETIX run. On a new machine, first complete [CPU/analysis and KINETIX setup](environment_setup.en.md), which creates `.local/kinetix.env`. From the repository root, load that file; its policy directory must contain `worlds_l_catapult.pkl` for this walkthrough.

```bash
source .local/kinetix.env
export ROBOTICS_CPU_PYTHON="${ROBOTICS_CPU_PYTHON:-$PWD/.venv/bin/python}"
export KINETIX_ANALYSIS_PYTHON="${KINETIX_ANALYSIS_PYTHON:-$PWD/.local/envs/analysis/bin/python}"
"$KINETIX_ANALYSIS_PYTHON" -c 'import numpy, scipy, matplotlib; print("Analysis environment ready")'
```

The runtime environment handles JAX/Flax and GPU simulation. The analysis environment handles NumPy, SciPy and Matplotlib. The orchestrator uses the Python standard library. Keep each virtual environment's `bin/python` path so its dependencies remain selected.

Declare a fixed task/seed set and new output directories. `KINETIX_GPU=0` is an example; select an idle GPU on your machine:

```bash
export KINETIX_TASKS=catapult
export KINETIX_EPISODES=32
export KINETIX_START_SEED=0
export KINETIX_GPU=0
export KINETIX_QUALITY=runs/dynamic/kinetix/predictor_pilot_quality_001
export KINETIX_STUDY=runs/dynamic/kinetix/predictor_pilot_001
```

## 2. Measure zero-delay quality G(s)

Print the level and delay plan before starting JAX or the simulator.

```bash
"$ROBOTICS_KINETIX_PYTHON" benchmarks/dynamic/kinetix/run.py \
  --policy-dir "$ROBOTICS_KINETIX_POLICY_DIR" \
  --levels catapult --sampling-steps 1,2,3,4,5 --latencies-ms 0 \
  --mapping fine --episodes "$KINETIX_EPISODES" \
  --seed "$KINETIX_START_SEED" \
  --output-dir "$KINETIX_QUALITY/catapult" --dry-run
```

Then run the quality sweep. Each task gets a separate subdirectory containing the complete s=1–5 grid, matching the planner's expected layout:

```bash
for task in ${KINETIX_TASKS//,/ }; do
  "$ROBOTICS_KINETIX_PYTHON" benchmarks/dynamic/kinetix/run.py \
    --policy-dir "$ROBOTICS_KINETIX_POLICY_DIR" \
    --levels "$task" --sampling-steps 1,2,3,4,5 --latencies-ms 0 \
    --mapping fine --episodes "$KINETIX_EPISODES" \
    --seed "$KINETIX_START_SEED" --gpu "$KINETIX_GPU" \
    --validate-native --output-dir "$KINETIX_QUALITY/$task"
done
```

Inspect `case-manifest.json`, `episodes.jsonl` and `summary.md` in each task directory. The example produces 5×32=160 quality episodes. Delay response is normalized by zero-delay s=5 success, so this anchor must be positive. If it is zero, check the checkpoint/task binding, establish a policy that can perform the task, and rebuild the quality baseline.

## 3. Create a fixed study plan

```bash
"$ROBOTICS_CPU_PYTHON" benchmarks/dynamic/kinetix/studies/latency_study.py plan \
  --quality-run "$KINETIX_QUALITY" \
  --policy-dir "$ROBOTICS_KINETIX_POLICY_DIR" \
  --tasks "$KINETIX_TASKS" --episodes "$KINETIX_EPISODES" \
  --start-seed "$KINETIX_START_SEED" --output-dir "$KINETIX_STUDY"
```

The command writes `study.json` and prints the planned work. Check the task settings and episode count before continuing. `status.json` appears when the next step starts.

## 4. Verify zero-delay execution consistency

```bash
"$ROBOTICS_CPU_PYTHON" benchmarks/dynamic/kinetix/studies/latency_study.py run \
  --study-dir "$KINETIX_STUDY" --phase verification \
  --python "$ROBOTICS_KINETIX_PYTHON" --gpus "$KINETIX_GPU"
```

Verification repeats two existing seeds under both modes and s=1–5, checking native configuration, initialization and execution outcomes. After success, the verification phase in `status.json` is completed and the quality data can be used for calibration.

## 5. Calibrate delay response at s=5

```bash
"$ROBOTICS_CPU_PYTHON" benchmarks/dynamic/kinetix/studies/latency_study.py run \
  --study-dir "$KINETIX_STUDY" --phase calibration \
  --python "$ROBOTICS_KINETIX_PYTHON" --gpus "$KINETIX_GPU"
```

This phase scans the fine/coarse delay grids above with the same seeds as the quality sweep. The zero-delay anchor reuses the quality data. Wait until calibration is completed before freezing; collecting all calibration cells first separates data-collection problems from fit diagnostics.

## 6. Freeze predictions and inspect the recommended sampling count

```bash
"$KINETIX_ANALYSIS_PYTHON" benchmarks/dynamic/kinetix/studies/analyze_latency_study.py freeze \
  --study-dir "$KINETIX_STUDY"
```

Freezing writes `calibration/frozen-model.json`, `predictions.csv`, `cells.csv` and `report.md`. These contain the G/H models, predictions for every hardware condition, plotted curves and paths to the calibration ledgers. Hardware-mapped validation outcomes have not entered the fit.

This read-only command joins the condition IDs in `predictions.csv` with the study plan and prints the recommended s for each task, mode and hardware profile:

```bash
"$ROBOTICS_CPU_PYTHON" - <<'PY'
import csv, json, os
from pathlib import Path
root = Path(os.environ["KINETIX_STUDY"])
study = json.loads((root / "study.json").read_text())
conditions = {c["id"]: c for c in study["conditions"]}
groups = {}
with (root / "calibration/predictions.csv").open() as stream:
    for row in csv.DictReader(stream):
        c = conditions[row["condition_id"]]
        key = (c["task"], c["mode"], c["hardware"])
        groups.setdefault(key, []).append((float(row["predicted_success"]), c["sampling_steps"]))
print("task,mode,hardware,recommended_steps,predicted_success")
for key, rows in sorted(groups.items()):
    best = max(r[0] for r in rows)
    probability, steps = min((r for r in rows if abs(r[0] - best) < 1e-12), key=lambda r: r[1])
    print(",".join(map(str, (*key, steps, probability))))
PY
```

Open `calibration/report.md` to inspect the fit, then use the command above to view recommended sampling counts. If you need to change tasks or calibration data, start a new run in a new output directory.

## 7. Evaluate hardware-mapped conditions

```bash
"$ROBOTICS_CPU_PYTHON" benchmarks/dynamic/kinetix/studies/latency_study.py run \
  --study-dir "$KINETIX_STUDY" --phase validation \
  --python "$ROBOTICS_KINETIX_PYTHON" --gpus "$KINETIX_GPU"
```

This step runs the simulator with each hardware delay from the CSV and records the results for comparison with the saved predictions.

Validation tries new combinations of sampling steps and delays with the same random seeds. The report separates new results from reused calibration results.

## 8. Generate the report and read the four-panel figure

```bash
"$KINETIX_ANALYSIS_PYTHON" benchmarks/dynamic/kinetix/studies/analyze_latency_study.py report \
  --study-dir "$KINETIX_STUDY" --plots
```

Start with `analysis/report.md`, then open each task/mode's `*-four-panel.png` or PDF:

| Panel | Horizontal axis and content | Interpretation |
| --- | --- | --- |
| Hardware latency | s and complete inference latency by platform | How computation becomes waiting time |
| Zero-delay quality | s and G(s) | Whether additional computation improves the task |
| Fixed-policy delay response | Delay and s=5 success/calibrated curve | How sensitive the task is to stale actions |
| Composed prediction and measurement | s, predicted curves and measured points by platform | Whether the prediction selects a high-success operating point |

`analysis/validation.csv` provides the comparison fields:

| Field | Meaning |
| --- | --- |
| `predicted_best_integer` | s selected before validation |
| `observed_best_integers` | All integer s tied for the highest measured success |
| `heldout_rmse` / `heldout_cells` | Prediction error and condition count after excluding calibration overlap |
| `empirical_selection_gap` | Best measured success minus measured success at the predicted selection; smaller is better |
| `calibration_overlap_cells` | Validation conditions that reuse quality/calibration results |

## Scale up or supply your own hardware measurements

To add tasks or episodes, change `KINETIX_TASKS` and `KINETIX_EPISODES` in Step 1, choose new output directories, and start again from Step 2. Use the same variables for quality collection and `plan`.

Pass your CSV through the planner's `--hardware-profiles /path/to/profiles.csv`. It reads `profile_id,sampling_steps,latency_ms` and requires all four profile IDs above, each with s=1–5; additional provenance columns can be retained. Latencies are in milliseconds. Re-plan after changing the archive so the hardware input becomes part of the fixed provenance.

## Outputs, resume and automatic execution

| Path | Purpose |
| --- | --- |
| `study.json` / `profiles/` | Fixed plan and hardware inputs |
| `status.json` | Phases, jobs, GPU/PID assignments and artifact paths |
| `executions/<task>/<job>/attempt-*/` | Per-attempt manifests, logs, episode and request records |
| `calibration/frozen-model.json` | Model and predictions frozen before validation |
| `analysis/` | Error, selection, success-rate, figure and provenance outputs |

```bash
"$ROBOTICS_CPU_PYTHON" benchmarks/dynamic/kinetix/studies/latency_study.py status --study-dir "$KINETIX_STUDY"
```

After interruption, repeat the same `run --phase ...` command. Completed jobs are skipped. An unfinished job restarts in a new attempt directory, keeping its previous files. To reuse matching jobs from another study, add `--reuse-study /path/to/previous-study` and keep that directory available.

Once familiar with the individual phases, let the controller run verification, calibration, freeze, validation and reporting in order:

```bash
"$ROBOTICS_CPU_PYTHON" benchmarks/dynamic/kinetix/studies/latency_study.py finish \
  --study-dir "$KINETIX_STUDY" \
  --python "$ROBOTICS_KINETIX_PYTHON" \
  --analysis-python "$KINETIX_ANALYSIS_PYTHON" --gpus "$KINETIX_GPU"
```

`--gpus 0,1,2` assigns multiple idle GPUs. Each worker uses 16 CPU cores by default; adjust with `--cpus-per-worker`. The controller waits for the specified GPUs to become idle; use tmux for long runs. Each job retains single-environment stepping. Logs, models, figures and reports stay in ignored `runs/` directories; stable code and operating guides are tracked by Git.
