"""Plan and run paired native-physics latency studies with explicit data reuse."""

import argparse
import csv
import json
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robotics_bench.case_run import utc_now, write_json  # noqa: E402
from studies.design import (  # noqa: E402
    DEFAULT_ARCHIVE,
    DEFAULT_EPISODES,
    DEFAULT_POINT,
    DEFAULT_TASKS,
    make_matrix,
    read_profiles,
)
from studies.records import verify_baseline  # noqa: E402
from studies.orchestration import interpreter_path, run_phase  # noqa: E402


def create_study(args):
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        raise ValueError("Study directory already exists; use run to resume it")
    tasks = args.tasks.split(",")
    profiles = read_profiles(args.hardware_profiles)
    matrix = make_matrix(
        tasks,
        profiles,
        calibration=getattr(args, "calibration_json", None),
        include_coarse=args.include_coarse,
    )
    if (
        args.episodes < 2
        or not 0 <= args.start_seed < args.start_seed + args.episodes <= 2**32
    ):
        raise ValueError("Use at least two paired seeds within unsigned32 range")
    baseline = verify_baseline(
        args.quality_run.expanduser().resolve(),
        tasks,
        args.policy_dir.expanduser().resolve(),
        episodes=args.episodes,
        start_seed=args.start_seed,
    )
    manifest = {
        "format": "kinetix-latency-study-v2",
        "created_at": utc_now(),
        "tasks": tasks,
        "episodes_per_cell": args.episodes,
        "start_seed": args.start_seed,
        "policy_dir": str(args.policy_dir.expanduser().resolve()),
        "baseline": baseline,
        "hardware_profiles": profiles,
        "hardware_profile_file": str(args.hardware_profiles.resolve()),
        "hardware_interpretation": "Historical PyTorch FP16 architecture latency replay with a trained JAX FP32 policy; not hardware-in-the-loop.",
        **matrix,
    }
    manifest["verification_jobs"] = [
        {
            "id": f"{task}/verify-{mode}",
            "task": task,
            "mode": mode,
            "phase": "verification",
            "execution_ids": [],
            "hardware": "none",
        }
        for task in tasks
        for mode in matrix["modes"]
    ]
    output.mkdir(parents=True)
    (output / "profiles").mkdir()
    for hardware, values in profiles.items():
        with (output / "profiles" / f"{hardware}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["sampling_steps", "latency_ms"])
            writer.writerows(values.items())
    write_json(output / "study.json", manifest)
    print(
        json.dumps(
            {
                "study": str(output),
                "tasks": tasks,
                "modes": matrix["modes"],
                "logical_cells": len(matrix["conditions"]),
                "unique_new_cells": len(matrix["executions"]),
                "new_episodes": len(matrix["executions"]) * args.episodes,
                "reused_zero_delay_episodes": len(tasks)
                * len(matrix["quality_steps"])
                * args.episodes,
                "jobs": len(matrix["jobs"]),
            },
            indent=2,
        )
    )


def show_status(args):
    directory = args.study_dir.expanduser().resolve()
    status = json.loads((directory / "status.json").read_text())
    rows = []
    for name, record in status["jobs"].items():
        ledger = Path(record["output"]) / "episodes.jsonl"
        count = sum(1 for _ in ledger.open()) if ledger.exists() else 0
        rows.append(
            {
                "job": name,
                "status": record["status"],
                "episodes": count,
                "gpu": record["gpu"],
                "pid": record.get("pid"),
            }
        )
    print(
        json.dumps(
            {"checked_at": utc_now(), "phases": status["phases"], "jobs": rows},
            indent=2,
        )
    )


def finish_study(args):
    """Complete verification, calibration, freezing, validation and reporting."""
    directory = args.study_dir.expanduser().resolve()
    analysis_python = interpreter_path(args.analysis_python)
    analyzer = Path(__file__).with_name("analyze_latency_study.py")
    for phase in ("verification", "calibration"):
        args.phase = phase
        run_phase(args)
    frozen = directory / "calibration/frozen-model.json"
    if not frozen.exists():
        subprocess.run(
            [
                str(analysis_python),
                str(analyzer),
                "freeze",
                "--study-dir",
                str(directory),
            ],
            check=True,
        )
    args.phase = "validation"
    run_phase(args)
    subprocess.run(
        [
            str(analysis_python),
            str(analyzer),
            "report",
            "--study-dir",
            str(directory),
            "--plots",
        ],
        check=True,
    )
    write_json(
        directory / "completion.json",
        {
            "status": "complete",
            "completed_at": utc_now(),
            "report": "analysis/report.md",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser(
        "plan", help="Validate resources and create an immutable study"
    )
    plan.add_argument("--quality-run", type=Path, required=True)
    plan.add_argument("--policy-dir", type=Path, required=True)
    plan.add_argument("--hardware-profiles", type=Path, default=DEFAULT_ARCHIVE)
    plan.add_argument(
        "--calibration-json", type=json.loads, help="Resolved study calibration grid"
    )
    plan.add_argument(
        "--tasks",
        default=",".join(DEFAULT_TASKS),
        help="Comma-separated tasks (default: %(default)s)",
    )
    plan.add_argument(
        "--episodes",
        type=int,
        default=DEFAULT_EPISODES,
        help="Paired seeds per cell (default: %(default)s)",
    )
    plan.add_argument(
        "--include-coarse",
        action="store_true",
        default=None,
        help="Also run the coarse delay comparison alongside the §4.5 fine protocol",
    )
    plan.add_argument(
        "--start-seed", "--seed", type=int, default=DEFAULT_POINT["params"]["seed"]
    )
    plan.add_argument("--output-dir", type=Path, required=True)
    plan.set_defaults(handler=create_study)
    run = commands.add_parser("run", help="Run or resume a study phase")
    run.add_argument("--study-dir", type=Path, required=True)
    run.add_argument(
        "--phase", choices=("verification", "calibration", "validation"), required=True
    )
    run.add_argument(
        "--python",
        type=Path,
        required=True,
        help="Compatible KINETIX runtime interpreter",
    )
    run.add_argument(
        "--gpus",
        required=True,
        help="Explicit physical GPU indices; no automatic expansion",
    )
    run.add_argument("--cpus-per-worker", type=int, default=16)
    run.add_argument(
        "--reuse-study",
        type=Path,
        help="Explicitly reuse matching completed or active jobs from another study",
    )
    run.set_defaults(handler=run_phase)
    finish = commands.add_parser(
        "finish",
        help="Run or resume the complete study, including frozen prediction and plots",
    )
    finish.add_argument("--study-dir", type=Path, required=True)
    finish.add_argument("--python", type=Path, required=True)
    finish.add_argument("--analysis-python", type=Path, required=True)
    finish.add_argument("--gpus", required=True)
    finish.add_argument("--cpus-per-worker", type=int, default=16)
    finish.add_argument("--reuse-study", type=Path)
    finish.set_defaults(handler=finish_study)
    status = commands.add_parser(
        "status", help="Report progress without importing the model runtime"
    )
    status.add_argument("--study-dir", type=Path, required=True)
    status.set_defaults(handler=show_status)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
