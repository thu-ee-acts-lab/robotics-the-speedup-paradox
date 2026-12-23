# Predictive TISED: choose sampling steps from calibrated responses

[中文](kinetix-latency-study.md) · [Experiment hands-on guide](hands-on.en.md) · [Environment setup](environment_setup.en.md) · [Single KINETIX run](../benchmarks/dynamic/kinetix/README.md)

How many sampling steps should you use on a different GPU? This tutorial follows [paper §4.5, Predictive TISED](https://arxiv.org/html/2606.28529v3#S4.SS5): measure policy quality, the effect of delay and hardware inference time, use them to predict the best sampling count for each platform, then run experiments to check those predictions.

Set up the JAX environment and RTC checkpoints for Grasp, Half-cheetah and Walker. Each condition uses the same **1,024 paired seeds (0–1023)** and the `fine` delay mapping from §4.5 by default.

The [study recipe](../configs/studies/predictive_tised.yaml) specifies the tasks, seeds and both calibration grids. Run `./repro study plan predictive_tised` to inspect the default delays and episode counts. Use the [combined workflow](reproduce.md#predictor) for a single command or follow the individual phases below.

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

The [fitter](../benchmarks/dynamic/kinetix/studies/fitting.py) uses fixed response families and binomial maximum likelihood on the calibration counts. It fits zero-delay quality first, then holds the fitted `G(5)` fixed at zero delay in fine mode so that `H(0)=1`.

| Task | Zero-delay quality G | Fine delay response H |
| --- | --- | --- |
| Grasp | Constant estimated from pooled counts across all five steps | Decreasing logistic with a fitted floor |
| Half-cheetah and Walker | Three-parameter logistic on normalized Ada latency | Linear |

Coarse mode looks up the effective control interval and normalizes by observed zero-delay success. For the earlier four-task study, set `--levels` in Step 2 and `--tasks` in Step 3 to `catapult,trampoline,mjc_half_cheetah,mjc_walker`. Catapult and Trampoline also use logistic quality and linear delay. Existing frozen studies retain their predictions. Use a new directory for a new fit.

The [record reader](../benchmarks/dynamic/kinetix/studies/records.py) accepts nested `options` and older flat run manifests. It maps `flow_steps` to `sampling_steps` and `inference_calls` to `chunk_count` when reading older trials. Hardware CSV files also accept `flow_steps`. Re-plan older studies with the original quality trials to use the new execution IDs. Reuse checks checkpoint paths, task settings, effective delays and seed coverage.

## Timing and experiment conditions

Both modes retain `physics_dt=1/60 s` and `frame_skip=2`: one control command takes 33.333 ms. The policy predicts eight commands and executes four before replanning. Fine mixes old/new actuator commands within the native physics slots; coarse uses nearest-even rounding to control periods. `native-blend` and `legacy-round` are compatibility aliases. See the [KINETIX delay protocol](../benchmarks/dynamic/kinetix/README.md#delay-mapping) for the equations.

Calibration fixes s=5. Fine uses nine delays from 0 to 66.667 ms in 8.333 ms increments; coarse uses 0, 33.333 and 66.667 ms. Old/new commands share control noise, the initial old queue contains zero actions, and collision, joint and terminal checks retain the native physics grid.

The default hardware input is the [four-profile latency CSV](data/kinetix-hardware-latencies-20260811.csv): `local_ada`, `rtx3090`, `agx15` and `agx30`, each containing s=1–5. This archive contains historical PyTorch eager FP16 timings with same-architecture random weights. Using it with the trained JAX FP32 policy defines a **hardware-latency replay scenario**. For your own measurements, provide `--hardware-profiles` in the same CSV structure and record the model, dtype, timing scope and hardware identity. Mapped delays must remain within the calibration range.

## 1. Prepare runtime and analysis environments

Complete the [KINETIX setup](environment_setup.en.md#kinetix-dynamic-case). Set `cases.kinetix.policy-dir` in `.local/repro.json` to the directory containing the three RTC checkpoints. The launcher selects the JAX worker and CPU analysis environments.

```bash
./repro setup kinetix
./repro doctor kinetix
```

## 2. Measure zero-delay quality G(s)

Print the level and delay plan before starting JAX or the simulator.

```bash
./repro quality --levels grasp_easy,mjc_half_cheetah,mjc_walker \
  --sampling-steps 1,2,3,4,5 --episodes 1024 --seed 0 --gpus 0 \
  --output-dir runs/repro/quality --dry-run
```

Then run the quality sweep. Each task gets a separate subdirectory containing the complete s=1–5 grid, matching the planner's expected layout:

```bash
./repro quality --levels grasp_easy,mjc_half_cheetah,mjc_walker \
  --sampling-steps 1,2,3,4,5 --episodes 1024 --seed 0 --gpus 0 \
  --output-dir runs/repro/quality
```

The three tasks produce 3 × 5 × 1,024 = 15,360 zero-delay episodes. Inspect `case-manifest.json`, `episodes.jsonl` and `summary.md` for each task. If all trials at s=5 fail, check the checkpoint and task binding before calibrating delay.

## 3. Create a fixed study plan

```bash
./repro predictor plan --quality-run runs/repro/quality \
  --tasks grasp_easy,mjc_half_cheetah,mjc_walker --episodes 1024 --start-seed 0 \
  --output-dir runs/repro/predictor
```

The command writes `study.json` and prints the planned work. Check the task settings and episode count before continuing. `status.json` appears when the next step starts.

The default study covers 15,360 zero-delay episodes, 24,576 additional calibration episodes and 61,440 hardware-mapped validation episodes, totaling 101,376. Calibration reuses the zero-delay s=5 outcomes. Step 4 verification repeats are separate. Add `--include-coarse` to `plan` to run the optional coarse comparison. Existing plans keep their original modes and seed counts.

## 4. Verify zero-delay execution consistency

```bash
./repro predictor run --study-dir runs/repro/predictor --phase verification --gpus 0
```

Verification repeats two existing seeds at s=1–5 for each planned mode, checking native configuration, initialization and execution outcomes. After success, the verification phase in `status.json` is completed and the quality data can be used for calibration.

## 5. Calibrate delay response at s=5

```bash
./repro predictor run --study-dir runs/repro/predictor --phase calibration --gpus 0
```

This phase scans the planned delay grids with the same seeds as the quality sweep. The zero-delay anchor reuses the quality data. Wait until calibration is completed before freezing; collecting all calibration cells first separates data-collection problems from fit diagnostics.

## 6. Freeze predictions and inspect the recommended sampling count

```bash
./repro python core benchmarks/dynamic/kinetix/studies/analyze_latency_study.py freeze \
  --study-dir runs/repro/predictor
```

Freezing writes `calibration/frozen-model.json`, `predictions.csv`, `cells.csv` and `report.md`. These contain the G/H models, predictions for every hardware condition, plotted curves and paths to the calibration ledgers. Hardware-mapped validation outcomes have not entered the fit.

This read-only command joins the condition IDs in `predictions.csv` with the study plan and prints the recommended s for each task, mode and hardware profile:

```bash
./repro python core - <<'PY'
import csv, json
from pathlib import Path
root = Path("runs/repro/predictor")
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
./repro predictor run --study-dir runs/repro/predictor --phase validation --gpus 0
```

This step runs the simulator with each hardware delay from the CSV and records the results for comparison with the saved predictions.

Validation tries new combinations of sampling steps and delays with the same random seeds. The report separates new results from reused calibration results.

## 8. Generate the report and read the four-panel figure

```bash
./repro python core benchmarks/dynamic/kinetix/studies/analyze_latency_study.py report \
  --study-dir runs/repro/predictor --plots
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

To change the task list or seed count, update both `quality` and `predictor plan` and use fresh output directories. Match `--levels` with `--tasks` and use the same `--episodes` and starting seed.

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
./repro predictor status --study-dir runs/repro/predictor
```

After interruption, repeat the same `run --phase ...` command. Completed jobs are skipped. An unfinished job restarts in a new attempt directory, keeping its previous files. To reuse matching jobs from another study, add `--reuse-study /path/to/previous-study` and keep that directory available.

Once familiar with the individual phases, let the controller run verification, calibration, freeze, validation and reporting in order:

```bash
./repro predictor finish --study-dir runs/repro/predictor --gpus 0
```

`--gpus 0,1,2` assigns multiple idle GPUs. Each worker uses 16 CPU cores by default; adjust with `--cpus-per-worker`. The controller waits for the specified GPUs to become idle; use tmux for long runs. Each job retains single-environment stepping. Logs, models, figures and reports stay in ignored `runs/` directories; stable code and operating guides are tracked by Git.
