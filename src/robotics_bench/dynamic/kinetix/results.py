"""Summarize each quality/latency cell with the shared failure-budget statistics."""

from collections import defaultdict
import csv
from pathlib import Path

from robotics_bench.case_run import write_json
from robotics_bench.statistics import summarize_episodes


def cell_metrics(records):
    """One shared definition for the grid, paired study and zero-delay sweep."""
    budgets = {row["max_primitive_steps"] for row in records}
    if len(budgets) != 1:
        raise ValueError("Cannot combine different task budgets in one cell")
    stats = summarize_episodes(records, max_steps=budgets.pop())["overall"]
    successful = stats["successful_episodes"]
    penalized = stats["failure_penalized"]
    return {
        "episodes": stats["episodes"],
        "successes": stats["successes"],
        "success_rate": stats["success_rate"],
        "failure_budget_total_control_steps": penalized["total_control_steps"],
        "failure_budget_mean_control_steps": penalized["mean_control_steps"],
        "success_total_control_steps": successful["total_control_steps"],
        "success_mean_control_steps": successful["mean_control_steps"],
        "success_mean_chunk_count": successful["mean_chunk_count"],
    }


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[
            (
                row["task"],
                row["sampling_steps"],
                row["requested_latency_ms"],
                row["delay_mapping"],
            )
        ].append(row)
    cells = []
    for (task, sampling_steps, delay, mapping), records in sorted(groups.items()):
        cells.append(
            {
                "task": task,
                "sampling_steps": sampling_steps,
                "requested_latency_ms": delay,
                "effective_latency_ms": records[0]["effective_latency_ms"],
                "delay_mapping": mapping,
                **cell_metrics(records),
                "mean_return": sum(r["episode_return"] for r in records) / len(records),
            }
        )
    if not cells:
        raise ValueError("No completed episodes to summarize")
    return cells


def write_summary(output, rows, *, complete):
    output = Path(output)
    cells = summarize(rows)
    report = {
        "format": "kinetix-latency-quality-summary-v2",
        "complete": complete,
        "step_unit": "kinetix_control_steps",
        "time_domain": "virtual_native_physics",
        "cells": cells,
    }
    write_json(output / "summary.json", report)
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    lines = [
        "# Kinetix latency-quality evaluation",
        "",
        f"Status: {'complete' if complete else 'partial'}. Failed episodes use their declared control-step budgets.",
        "",
        "| Task | Sampling steps (s) | Delay (ms) | Episodes | Success rate | Failure-budget mean steps | Success-only mean steps |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell in cells:
        success_steps = cell["success_mean_control_steps"]
        lines.append(
            f"| {cell['task']} | {cell['sampling_steps']} | {cell['requested_latency_ms']:g} | {cell['episodes']} | {cell['success_rate']:.2%} | {cell['failure_budget_mean_control_steps']:.6g} | {'N/A' if success_steps is None else f'{success_steps:.6g}'} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    return report
