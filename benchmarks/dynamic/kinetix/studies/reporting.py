"""Reports shared by zero-delay and hardware-mapped KINETIX analyses."""

import csv
import json
import math
from pathlib import Path


def wilson(successes, count):
    z = 1.959963984540054
    p = successes / count
    divisor = 1 + z * z / count
    middle = (p + z * z / (2 * count)) / divisor
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count**2)) / divisor
    return max(0.0, middle - radius), min(1.0, middle + radius)


def write_csv(path, rows):
    if not rows:
        path.unlink(missing_ok=True)
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {
                key: json.dumps(value, sort_keys=True)
                if isinstance(value, (list, dict))
                else value
                for key, value in row.items()
            }
            for row in rows
        )


def write_calibration(output, models):
    lines = [
        "# KINETIX delay calibration",
        "",
        "All calibration cells are complete. Hardware-mapped outcomes were not used in fitting.",
        "",
        "| Task | Mode | Delay model | Calibration RMSE | Review flag |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for task, model in models.items():
        for mode, delay in model["delay_models"].items():
            lines.append(
                f"| {task} | {mode} | {delay['kind']} | {delay['calibration_rmse']:.4f} | {delay['requires_review']} |"
            )
    lines += [
        "",
        "The review flag is a descriptive fit diagnostic, not a statistical acceptance test. Zero-delay quality may be non-monotonic. Coarse grid cells are calibration lookups, not independent fit validation.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))


def write_report(output, study, result):
    lines = [
        "# KINETIX latency-quality study",
        "",
        f"Complete: {result['new_episodes']} new episodes; {study['episodes_per_cell']} paired seeds per cell.",
        "",
        study["hardware_interpretation"],
        "",
        result["uncertainty_scope"],
        "",
        "Equivalent conditions explicitly share an execution; references do not add independent samples. Validation cells that reuse calibration are excluded from held-out RMSE.",
        "",
        "| Task | Mode | Hardware | Predicted integer | Observed best integers | Held-out cells | RMSE | Selection gap (pp) |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in result["metrics"]:
        rmse = "n/a" if row["heldout_rmse"] is None else f"{row['heldout_rmse']:.4f}"
        lines.append(
            f"| {row['task']} | {row['mode']} | {row['hardware']} | {row['predicted_best_integer']} | {row['observed_best_integers']} | {row['heldout_cells']} | {rmse} | {100 * row['empirical_selection_gap']:.2f} |"
        )
    lines += [
        "",
        "Observed best integers are exact empirical ties, not a claim of statistical superiority or equivalence. Predicted integers are selected before mapped outcomes are observed; ties choose the lower step count.",
        "",
        "## Observed cells",
        "",
        "| Task | Mode | Hardware / role | s | Requested delay (ms) | Effective delay (ms) | Successes / episodes | Success (%) | Failure-budget mean controls | Success-only mean controls |",
        "| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in result["cells"]:
        successful = (
            "n/a"
            if row["success_mean_control_steps"] is None
            else f"{row['success_mean_control_steps']:.3f}"
        )
        lines.append(
            f"| {row['task']} | {row['mode']} | {row['hardware']} / {row['role']} | {row['sampling_steps']} | {row['requested_latency_ms']:.6f} | {row['effective_latency_ms']:.6f} | {row['successes']}/{row['episodes']} | {100 * row['success_rate']:.2f} | {row['failure_budget_mean_control_steps']:.3f} | {successful} |"
        )
    lines += [
        "",
        "Physics remains dt=1/60 s, frame_skip=2, 30 Hz control, horizon8/execute4 and budget256. Seeds vary policy/action noise on the fixed task initialization. Fine uses time-averaged processed commands within a native physics slot; coarse rounds to native control intervals.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
