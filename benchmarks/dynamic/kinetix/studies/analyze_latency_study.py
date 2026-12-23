"""Freeze calibration predictions and evaluate held-out hardware-delay cells."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robotics_bench.case_run import utc_now, write_json  # noqa: E402
from studies.fitting import fit_task_model, predict_success, build_plot_data  # noqa: E402
from studies.plotting import make_plots  # noqa: E402
from studies.reporting import write_csv, write_calibration, write_report  # noqa: E402
from studies.validation import evaluate  # noqa: E402
from studies.records import collect  # noqa: E402


def freeze(args):
    directory = args.study_dir.expanduser().resolve()
    output = directory / "calibration"
    if output.exists():
        raise ValueError(
            "Calibration output already exists; frozen models are immutable"
        )
    status = json.loads((directory / "status.json").read_text())
    if (
        status["phases"].get("calibration") != "completed"
        or "validation" in status["phases"]
    ):
        raise ValueError("Freeze after calibration and before validation begins")
    study, cells, _, sources = collect(directory, {"quality", "calibration"})
    ada = study["hardware_profiles"]["local_ada"]
    # Plans written before mode selection always included both grids.
    modes = study.get("modes", ("fine", "coarse"))
    models = {
        task: fit_task_model(
            [row for row in cells if row["task"] == task],
            task=task,
            modes=modes,
            ada_latencies=[ada[str(s)] for s in range(1, 6)],
        )
        for task in study["tasks"]
    }
    predictions = []
    for condition in study["conditions"]:
        if condition["role"] != "validation":
            continue
        predictions.append(
            {
                "condition_id": condition["id"],
                "predicted_success": predict_success(
                    models[condition["task"]],
                    condition["mode"],
                    condition["sampling_steps"],
                    condition["requested_latency_ms"],
                ),
            }
        )
    result = {
        "format": "kinetix-frozen-latency-model-v3",
        "frozen_at": utc_now(),
        "calibration_sources": sources,
        "task_models": models,
        "plot_data": build_plot_data(study, models),
        "predictions": predictions,
        "prediction_scope": "Condition holdout with shared paired seeds; no claim of seed or scene generalization.",
        "calibration_method": "Appendix B.2 binomial MLE with fixed task families. Shared Ada quality (logistic or constant), anchored fine delay (logistic or linear)."
        + (" Coarse delay uses effective-bin lookup." if "coarse" in modes else ""),
    }
    output.mkdir()
    write_csv(output / "cells.csv", cells)
    write_csv(output / "predictions.csv", predictions)
    write_json(output / "frozen-model.json", result)
    write_calibration(output, models)
    print(f"Frozen {len(predictions)} predictions before mapped validation: {output}")


def analyze(args):
    directory = args.study_dir.expanduser().resolve()
    status = json.loads((directory / "status.json").read_text())
    if status["phases"].get("validation") != "completed":
        raise ValueError("Complete all validation jobs before final analysis")
    frozen_path = directory / "calibration/frozen-model.json"
    frozen = json.loads(frozen_path.read_text())
    study, cells, rows, sources = collect(
        directory, {"quality", "calibration", "validation"}
    )
    predictions = {
        row["condition_id"]: row["predicted_success"] for row in frozen["predictions"]
    }
    for cell in cells:
        cell["predicted_success"] = predictions.get(cell["id"])
    metrics = evaluate(
        study, cells, rows, bootstrap=args.bootstrap, bootstrap_seed=args.bootstrap_seed
    )
    output = directory / "analysis"
    output.mkdir(exist_ok=True)
    result = {
        "format": "kinetix-latency-analysis-v2",
        "status": "complete",
        "created_at": utc_now(),
        "episodes_per_cell": study["episodes_per_cell"],
        "tasks": study["tasks"],
        "unique_new_cells": len(study["executions"]),
        "new_episodes": len(study["executions"]) * study["episodes_per_cell"],
        "bootstrap_replicates": args.bootstrap,
        "bootstrap_seed": args.bootstrap_seed,
        "uncertainty_scope": "Wilson intervals for observed rates; paired-seed bootstrap selection gaps conditional on frozen predictions. Fit and hardware-profile uncertainty are not included.",
        "metrics": metrics,
        "cells": cells,
        "sources": sources,
    }
    write_json(output / "analysis.json", result)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "validation.csv", metrics)
    write_report(output, study, result)
    if args.plots:
        make_plots(output, study, frozen, cells)
    print(f"Complete analysis: {output / 'report.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    calibrate = commands.add_parser(
        "freeze", help="Fit calibration and freeze predictions before validation"
    )
    calibrate.add_argument("--study-dir", type=Path, required=True)
    calibrate.set_defaults(handler=freeze)
    report = commands.add_parser(
        "report", help="Verify complete coverage and analyze frozen predictions"
    )
    report.add_argument("--study-dir", type=Path, required=True)
    report.add_argument("--bootstrap", type=int, default=2000)
    report.add_argument("--bootstrap-seed", type=int, default=20260927)
    report.add_argument("--plots", action="store_true")
    report.set_defaults(handler=analyze)
    args = parser.parse_args()
    if getattr(args, "bootstrap", 1) < 1:
        parser.error("bootstrap must be positive")
    args.handler(args)


if __name__ == "__main__":
    main()
