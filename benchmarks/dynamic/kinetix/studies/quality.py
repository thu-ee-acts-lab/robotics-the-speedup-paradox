"""Quality-only cell coverage, paired comparisons and seed-block bootstrap."""

import math

from robotics_bench.dynamic.kinetix.protocol import normalize_mapping
from robotics_bench.dynamic.kinetix.results import summarize
from .reporting import wilson


def analyze(
    rows,
    *,
    levels,
    sampling_grid,
    seeds,
    bootstrap_samples=5000,
    bootstrap_seed=20260922,
    allow_partial=False,
    run_completed=True,
):
    import numpy as np

    if (
        not levels
        or not sampling_grid
        or not seeds
        or any(len(x) != len(set(x)) for x in (levels, sampling_grid, seeds))
    ):
        raise ValueError("Matrix dimensions must be nonempty and unique")
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    rows = [
        {**row, "delay_mapping": normalize_mapping(row["delay_mapping"])}
        for row in rows
    ]
    expected = {
        (task, sampling_steps, seed)
        for task in levels
        for sampling_steps in sampling_grid
        for seed in seeds
    }
    observed = {}
    for row in rows:
        key = (row["task"], row["sampling_steps"], row["env_seed"])
        if key in observed:
            raise ValueError(f"Duplicate episode key: {key}")
        if key not in expected:
            raise ValueError(f"Unexpected episode key: {key}")
        if (
            row["requested_latency_ms"] != 0
            or row["effective_latency_ms"] != 0
            or row["delay_mapping"] != "fine"
        ):
            raise ValueError("Quality-only analysis requires zero-delay fine trials")
        if (
            type(row["success"]) is not bool
            or row["max_primitive_steps"] != 256
            or not 1 <= row["primitive_steps"] <= 256
        ):
            raise ValueError("Invalid outcome or native episode budget")
        if row["init_state_id"] != row["env_seed"]:
            raise ValueError("Paired trials must have the same initial seed")
        observed[key] = row
    complete = set(observed) == expected and run_completed
    if not complete and not allow_partial:
        raise ValueError(f"Incomplete matrix: {len(observed)}/{len(expected)} episodes")
    cells = summarize(rows) if rows else []
    for cell in cells:
        cell["ci95_low"], cell["ci95_high"] = wilson(
            cell["successes"], cell["episodes"]
        )
    report = {
        "format": "kinetix-flow-quality-analysis-v2",
        "complete": complete,
        "observed_episodes": len(observed),
        "expected_episodes": len(expected),
        "levels": levels,
        "sampling_steps": sampling_grid,
        "reference_sampling_steps": max(sampling_grid),
        "seeds": seeds,
        "cells": cells,
        "macro": [],
        "paired": [],
        "cell_interval": "95% Wilson",
        "macro_interval": "95% shared-seed-block bootstrap over fixed tasks",
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
    }
    # Partial cell rates remain inspectable; macro and paired inference require
    # the entire prespecified task/step/seed matrix, not whichever jobs finish first.
    if not complete:
        return report
    sampling_grid = sorted(sampling_grid)
    reference_index = sampling_grid.index(max(sampling_grid))
    rng = np.random.default_rng(bootstrap_seed)
    macro_bootstrap = np.zeros((bootstrap_samples, len(sampling_grid)))
    # The runner reuses seed-derived noise streams across tasks as well as s.
    # Resample entire seed blocks to retain both forms of dependence.
    indices = rng.integers(0, len(seeds), size=(bootstrap_samples, len(seeds)))
    success = np.array(
        [
            [
                [
                    observed[(task, sampling_steps, seed)]["success"]
                    for sampling_steps in sampling_grid
                ]
                for seed in seeds
            ]
            for task in levels
        ],
        dtype=float,
    )
    for task_index, task in enumerate(levels):
        task_bootstrap = success[task_index][indices].mean(axis=1)
        macro_bootstrap += task_bootstrap / len(levels)
        for index, sampling_steps in enumerate(sampling_grid):
            if index == reference_index:
                continue
            delta = (
                success[task_index, :, index] - success[task_index, :, reference_index]
            )
            wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
            discordant = wins + losses
            p_value = (
                min(
                    1.0,
                    2
                    * sum(
                        math.comb(discordant, k) for k in range(min(wins, losses) + 1)
                    )
                    / (2**discordant),
                )
                if discordant
                else 1.0
            )
            limits = np.quantile(
                task_bootstrap[:, index] - task_bootstrap[:, reference_index],
                [0.025, 0.975],
            )
            report["paired"].append(
                {
                    "task": task,
                    "sampling_steps": sampling_steps,
                    "reference_sampling_steps": max(sampling_grid),
                    "paired_episodes": len(seeds),
                    "delta_success_rate": float(delta.mean()),
                    "ci95_low": float(limits[0]),
                    "ci95_high": float(limits[1]),
                    "wins": wins,
                    "losses": losses,
                    "exact_mcnemar_p": p_value,
                }
            )
    previous = 0.0
    ordered = sorted(report["paired"], key=lambda row: row["exact_mcnemar_p"])
    for index, row in enumerate(ordered):
        previous = min(
            1.0, max(previous, row["exact_mcnemar_p"] * (len(ordered) - index))
        )
        row["holm_adjusted_p"] = previous
    means = success.mean(axis=(0, 1))
    for index, sampling_steps in enumerate(sampling_grid):
        limits = np.quantile(macro_bootstrap[:, index], [0.025, 0.975])
        delta = means[index] - means[reference_index]
        delta_limits = np.quantile(
            macro_bootstrap[:, index] - macro_bootstrap[:, reference_index],
            [0.025, 0.975],
        )
        selected = [r for r in rows if r["sampling_steps"] == sampling_steps]
        successes = [r for r in selected if r["success"]]
        report["macro"].append(
            {
                "sampling_steps": sampling_steps,
                "tasks": len(levels),
                "episodes": len(selected),
                "successes": len(successes),
                "success_rate": float(means[index]),
                "ci95_low": float(limits[0]),
                "ci95_high": float(limits[1]),
                "paired_delta_vs_reference": float(delta),
                "paired_delta_ci95_low": float(delta_limits[0]),
                "paired_delta_ci95_high": float(delta_limits[1]),
                "failure_budget_mean_control_steps": sum(
                    r["primitive_steps"] if r["success"] else r["max_primitive_steps"]
                    for r in selected
                )
                / len(selected),
                "success_mean_control_steps": sum(
                    r["primitive_steps"] for r in successes
                )
                / len(successes)
                if successes
                else None,
            }
        )
    return report
