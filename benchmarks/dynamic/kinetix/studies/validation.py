"""Evaluate frozen predictions with paired seeds and disjoint held-out conditions."""

import math
from .design import HARDWARE


def validation_metrics(cells):
    heldout = [row for row in cells if not row["calibration_overlap"]]
    best = max(row["success_rate"] for row in cells)
    predicted = max(row["predicted_success"] for row in cells)
    selected = min(
        row["sampling_steps"]
        for row in cells
        if abs(row["predicted_success"] - predicted) < 1e-12
    )
    selected_actual = next(
        row["success_rate"] for row in cells if row["sampling_steps"] == selected
    )
    return {
        "heldout_cells": len(heldout),
        "calibration_overlap_cells": len(cells) - len(heldout),
        "heldout_rmse": math.sqrt(
            sum(
                (row["success_rate"] - row["predicted_success"]) ** 2 for row in heldout
            )
            / len(heldout)
        )
        if heldout
        else None,
        "observed_best_integers": [
            row["sampling_steps"] for row in cells if row["success_rate"] == best
        ],
        "predicted_best_integer": selected,
        "observed_best_success": best,
        "selected_observed_success": selected_actual,
        "empirical_selection_gap": best - selected_actual,
    }


def evaluate(study, cells, rows, *, bootstrap, bootstrap_seed):
    import numpy as np

    metrics = []
    rng = np.random.default_rng(bootstrap_seed)
    for task in study["tasks"]:
        # Share bootstrap seed blocks across every hardware/mode cell for this task.
        indices = rng.integers(
            0,
            study["episodes_per_cell"],
            size=(bootstrap, study["episodes_per_cell"]),
        )
        for mode in study.get("modes", ("fine", "coarse")):
            for hardware in HARDWARE:
                group = sorted(
                    (
                        row
                        for row in cells
                        if row["task"] == task
                        and row["mode"] == mode
                        and row["hardware"] == hardware
                        and row["role"] == "validation"
                    ),
                    key=lambda r: r["sampling_steps"],
                )
                metric = {
                    "task": task,
                    "mode": mode,
                    "hardware": hardware,
                    **validation_metrics(group),
                }
                outcomes = np.array(
                    [
                        [episode["success"] for episode in rows[cell["id"]]]
                        for cell in group
                    ],
                    dtype=float,
                )
                boot = outcomes[:, indices].mean(axis=2)
                selected = metric["predicted_best_integer"] - 1
                gaps = boot.max(axis=0) - boot[selected]
                interval = np.quantile(gaps, [0.025, 0.975])
                metric.update(
                    selection_gap_ci95_low=float(interval[0]),
                    selection_gap_ci95_high=float(interval[1]),
                )
                metrics.append(metric)
    return metrics
