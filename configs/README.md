# YAML studies

[Runtime setup](../environments/README.md) · [Task catalog](tasks.yaml) · [Reproduction guide](../docs/reproduce.md)

Run `./repro setup` once. Listing and planning read the checked-in YAML files. Neither command needs model weights, a simulator or a GPU.

```bash
./repro study list
./repro study tasks
```

The catalog lists each native task or scene once. The case column identifies all compatible launchers. LIBERO IDs are zero-based within each suite. The catalog describes selectable inputs, not measured coverage or checkpoint quality.

## Plan a comparison

Inspect the [RoboCasa recipe](studies/static_quantization.yaml). Each of its two tasks gets one BF16 baseline and six integer settings. A selection keeps its matching baseline.

```bash
./repro study plan static_quantization --select task=TurnOffMicrowave --select quant_tier=5
```

Use a built-in name or a YAML file path. Add `--json` for structured output. Planning leaves the filesystem unchanged.

## Run and resume

After [binding resources](../environments/README.md#3-choose-a-case), start the same selection. Repeat the command to resume. Omit the filters later to fill in the other points.

```bash
./repro study run static_quantization --gpu 0 \
  --select task=TurnOffMicrowave --select quant_tier=5
```

The terminal shows the current point and the underlying runner's progress. Add `--dry-run` to preview the commands without launching them. This preview does not check local assets. For an asset preflight, use `./repro run CASE --dry-run` with the case arguments.

```bash
./repro study status static_quantization
./repro study report static_quantization
```

By default, `runs/studies/static_quantization/` holds the expanded `plan.json`, attempt directories and `status.json`. The report writes `report.md` and `report.json`. Failed or unfinished points stay separate from policy failures. A retry creates a new attempt. A completed point must still pass the ledger checks before reuse.

Use the same `--output-dir DIR` for run, status and report. Choose a new directory if you change parameter values, resource bindings or video settings. Reordering keys within `fixed` in a timing recipe preserves completed runs. Changing the order of sampling steps changes the workload.

Status and report read the saved plan. DOM and Predictive TISED use their native resume logic and reports.

## Change the task set

```bash
./repro study tasks --case cosmos_robocasa
./repro study plan static_quantization --all-tasks --select task=OpenDrawer
```

`--all-tasks` expands the case's catalog before applying filters. It uses a separate default directory ending in `-all`. Pass the same flag to run, status and report. Listing tasks never launches a sweep.

| Recipe | Task selection in YAML | What a full selection expands |
| --- | --- | --- |
| [static_quantization](studies/static_quantization.yaml) | `tasks` | 24 RoboCasa tasks, each paired with its own baseline |
| [static_async](studies/static_async.yaml) | `fixed.suite` | Five π0.5 suites. Episode counts apply per suite and setting |
| [cosmos_libero_pilot](studies/cosmos_libero_pilot.yaml) | `fixed.suite`, `fixed.task_id` | 40 tasks across the four Cosmos suites |
| [lingbot_baseline](studies/lingbot_baseline.yaml) | `tasks` | 50 RoboTwin tasks with native seed filtering |
| [kinetix_latency](studies/kinetix_latency.yaml) | `fixed.levels` | 12 levels with the same sampling counts and delays |
| [predictive_tised](studies/predictive_tised.yaml) | `fixed.levels` | 12 levels with independent calibration per task |
| [dynamic_sampling](studies/dynamic_sampling.yaml) | Optional `tasks` list of scene filenames | 90 DOM test scenes. Omitting `tasks` uses the native DOM-CR `1-1_*.json` selection |

Set a task field to `all` to expand that field in a custom recipe. For a DOM subset, list the exact filenames from [tasks.yaml](tasks.yaml) and pass their directory with `--tests-dir`. Check the selected files against the local asset release before evaluating. The π0.5 evaluator operates on whole suites.

## Compare devices

Timing studies use model inputs and have no simulator task axis.

| Recipe | Filter | Settings |
| --- | --- | --- |
| [hardware_latency](studies/hardware_latency.yaml) | `--select case=kinetix` | Forward sampling counts, warmup, repeats, seed and case options |
| [cross_device_inference](studies/cross_device_inference.yaml) | `--select model=pi05` | Protocols, precisions, tiers, steps, tactics, profiling, warmup and repeats |

Use the same `--profile-id` for run, status and report on one device. Results go to `runs/studies/NAME/PROFILE_ID/`. Use a different label for each hardware or power configuration. The [timing examples](../docs/reproduce.md#latency) show how to inspect and merge results.

## Write a recipe

Copy a study and edit the copy. Keep paths, interpreters and device IDs out of YAML. The launcher reads them from `.local/repro.json` and the run command.

```bash
mkdir -p .local/studies
cp configs/studies/static_async.yaml .local/studies/my_overlap.yaml
```

For static sweeps, `fixed` applies to every point. The runner evaluates `baseline` once per task or suite, then expands the Cartesian product of the lists in `sweep`. Scalar sweep values apply only to candidates. A field in `fixed` cannot be overridden. For example, this replacement for the two schedule sections keeps only two overlap depths.

```yaml
baseline: {schedule: sync, overlap_actions: 0}
sweep:
  schedule: paper_async
  overlap_actions: [1, 3]
```

```bash
./repro study plan .local/studies/my_overlap.yaml
```

For a KINETIX grid, each `profiles_ms` row pairs delays with sampling counts in order.

For the predictor, edit `calibration.fine_ms` and `calibration.coarse_ms` in a copy of the [recipe](studies/predictive_tised.yaml). Keep the s=5 anchor. Start each grid at zero and specify at least three increasing, distinct effective delays covering the hardware profiles. Set `include_coarse: true` to add coarse calibration and validation. The planner reuses equivalent conditions and excludes calibration overlaps from holdout scores.

For DOM, the native scheduler expands speeds, sampling counts, scenes and hardware profiles. Use `--select` for static points, pilots and grid profile IDs.

Task identifiers follow the repository’s [RoboCasa](../src/robotics_bench/static/simulators/robocasa.py) and [KINETIX](../src/robotics_bench/dynamic/kinetix/protocol.py) adapters, the [LIBERO task map](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/benchmark/libero_suite_task_map.py), the [RoboTwin task limits](https://github.com/RoboTwin-Platform/RoboTwin/blob/125db35a88cb89d859da7691a8909d25cd9cbacf/task_config/_eval_step_limit.yml) and the [DOM test set](https://github.com/hzxie/DynamicVLA#dom-dataset).
