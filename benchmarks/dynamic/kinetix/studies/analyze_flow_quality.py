"""Validate paired native Kinetix trials and plot flow-iteration quality curves."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studies.quality import analyze  # noqa: E402
from studies.records import read_episodes, read_run  # noqa: E402
from studies.reporting import write_csv  # noqa: E402
from studies.plotting import plot_quality  # noqa: E402


def load_sweep(root, allow_partial):
    plan = json.loads((root / "sweep-manifest.json").read_text())
    if "sampling_steps" not in plan:
        plan["sampling_steps"] = plan.pop("flow_steps")
    if plan["status"] != "completed" and not allow_partial:
        raise ValueError(
            "Sweep is not completed; use --allow-partial for progress only"
        )
    rows, manifests = [], {}
    for task in plan["levels"]:
        directory = root / task
        path = directory / "case-manifest.json"
        if allow_partial and not path.exists():
            continue
        manifest = read_run(
            directory,
            task,
            mode="fine",
            episodes=plan["episodes_per_cell"],
            start_seed=plan["start_seed"],
            allow_partial=allow_partial,
        )
        manifests[task] = {"path": str(path), "status": manifest["status"]}
        ledger = directory / "episodes.jsonl"
        if ledger.exists():
            rows.extend(read_episodes(ledger, partial=allow_partial))
    return plan, rows, manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    plan, rows, manifests = load_sweep(args.input, args.allow_partial)
    report = analyze(
        rows,
        levels=plan["levels"],
        sampling_grid=plan["sampling_steps"],
        seeds=list(
            range(plan["start_seed"], plan["start_seed"] + plan["episodes_per_cell"])
        ),
        bootstrap_samples=args.bootstrap_samples,
        allow_partial=args.allow_partial,
        run_completed=plan["status"] == "completed"
        and len(manifests) == len(plan["levels"])
        and all(m["status"] == "completed" for m in manifests.values()),
    )
    report["task_manifests"] = manifests
    report["sweep_host_seconds"] = plan.get("host_seconds")
    output = args.output_dir or args.input / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    if not report["complete"]:
        for suffix in ("png", "pdf"):
            (output / f"macro_success_vs_sampling_steps.{suffix}").unlink(
                missing_ok=True
            )
    (output / "analysis.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for filename, key in (
        ("cell_metrics.csv", "cells"),
        ("macro_metrics.csv", "macro"),
        ("paired_vs_reference.csv", "paired"),
    ):
        write_csv(output / filename, report[key])
    lines = [
        "# Native KINETIX sampling-step quality",
        "",
        f"Status: {'complete' if report['complete'] else 'partial'}; {report['observed_episodes']}/{report['expected_episodes']} episodes.",
        "",
        "Native physics, 30 Hz control, execute horizon 4, action noise 0.1, zero injected delay, RTC checkpoints.",
        "",
        "| Task | s | Successes / episodes | Success rate | 95% Wilson interval |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for row in report["cells"]:
        lines.append(
            f"| {row['task']} | {row['sampling_steps']} | {row['successes']}/{row['episodes']} | {row['success_rate']:.2%} | [{row['ci95_low']:.2%}, {row['ci95_high']:.2%}] |"
        )
    if report["macro"]:
        lines += [
            "",
            "Equal-weight task means; intervals jointly resample shared seed blocks across all fixed tasks and s values.",
            "",
            "| s | Success rate | 95% interval | Paired delta vs highest s | Failure-budget mean steps |",
            "| ---: | ---: | --- | ---: | ---: |",
        ]
        for row in report["macro"]:
            lines.append(
                f"| {row['sampling_steps']} | {row['success_rate']:.2%} | [{row['ci95_low']:.2%}, {row['ci95_high']:.2%}] | {row['paired_delta_vs_reference']:+.2%} | {row['failure_budget_mean_control_steps']:.3f} |"
            )
        lines += [
            "",
            "Paired task comparisons use exact McNemar tests with Holm correction over all task/step comparisons. Quality is not constrained to be monotonic. This is one checkpoint family; no hardware-latency trade-off is inferred from zero-delay quality alone.",
        ]
    else:
        lines += [
            "",
            "Macro and paired comparisons are withheld until all prespecified cells are complete.",
        ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    if not args.no_plots and report["cells"]:
        plot_quality(report, output)
    print(
        f"{'Complete' if report['complete'] else 'Partial'}: {report['observed_episodes']}/{report['expected_episodes']} episodes. Report: {output / 'report.md'}"
    )


if __name__ == "__main__":
    main()
