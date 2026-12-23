"""Run a paired sampling-step quality sweep without changing native simulation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[4]
RUN_SCRIPT = Path(__file__).resolve().parents[1] / "run.py"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(RUN_SCRIPT.parent))
from studies.design import (  # noqa: E402
    DEFAULT_EPISODES,
    DEFAULT_POINT,
    DEFAULT_TASKS,
    QUALITY_STEPS,
)
from robotics_bench.progress import LedgerCounts, follow  # noqa: E402
from robotics_bench.summary import read_object  # noqa: E402
from robotics_bench.case_run import utc_now, write_json  # noqa: E402
from robotics_bench.dynamic.kinetix.protocol import LEVELS  # noqa: E402


def ensure_sweep(root, params, gpus, invoke):
    """Reuse a complete sweep or collect into a fresh attempt directory."""
    from robotics_bench.study.points import flags

    attempt, output = 1, root / "quality"
    while output.exists():
        manifest = output / "sweep-manifest.json"
        if manifest.is_file() and read_object(manifest).get("status") == "completed":
            return output
        attempt += 1
        output = root / f"quality-{attempt}"
    options = dict(
        levels=",".join(params["levels"]),
        sampling_steps=",".join(map(str, params["sampling_steps"])),
        episodes=params["episodes"],
        seed=params["seed"],
        gpus=gpus,
        output_dir=output,
    )
    invoke("quality", *flags(options))
    return output


def sweep_status(root):
    latest = max(
        root.glob("quality*/sweep-manifest.json"),
        key=lambda p: p.stat().st_mtime,
        default=None,
    )
    if latest is None:
        return "Native study has not started"
    sweep = read_object(latest)
    jobs = sweep["jobs"]
    count = sum(job.get("status") == "completed" for job in jobs)
    return f"Quality sweep: {sweep['status']}, {count}/{len(jobs)} jobs completed"


def make_jobs(
    *, python, policy_dir, output_dir, levels, sampling_steps, episodes, start_seed
):
    if (
        not levels
        or len(set(levels)) != len(levels)
        or any(t not in LEVELS for t in levels)
    ):
        raise ValueError("Select distinct supported levels")
    if (
        not sampling_steps
        or len(set(sampling_steps)) != len(sampling_steps)
        or min(sampling_steps) < 1
    ):
        raise ValueError("Sampling steps (s) must be distinct positive integers")
    if episodes < 1 or not 0 <= start_seed < start_seed + episodes <= 2**32:
        raise ValueError("Invalid paired seed range")
    jobs = []
    for level in levels:
        args = [
            "--policy-dir",
            str(policy_dir),
            "--levels",
            level,
            "--sampling-steps",
            ",".join(map(str, sampling_steps)),
            "--episodes",
            str(episodes),
            "--seed",
            str(start_seed),
            "--latencies-ms",
            "0",
            "--mapping",
            "fine",
            "--execute-horizon",
            "4",
            "--action-noise-std",
            "0.1",
            "--validate-native",
            "--output-dir",
            str(Path(output_dir) / level),
        ]
        jobs.append(
            {
                "task": level,
                "output_dir": str(Path(output_dir) / level),
                "args": args,
                "command_prefix": [
                    str(python),
                    "-B",
                    "-u",
                    str(RUN_SCRIPT),
                ],
            }
        )
    return jobs


def preflight(jobs):
    spec = importlib.util.spec_from_file_location("kinetix_native_case", RUN_SCRIPT)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    for job in jobs:
        entry.build_plan(entry.build_parser().parse_args([*job["args"], "--dry-run"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy-dir", type=Path, required=True)
    p.add_argument("--python", type=Path, default=Path(sys.executable))
    p.add_argument(
        "--levels",
        default=",".join(DEFAULT_TASKS),
        help="Comma-separated levels or all (default: %(default)s)",
    )
    p.add_argument(
        "--sampling-steps",
        "--flow-steps",
        default=",".join(map(str, QUALITY_STEPS)),
    )
    p.add_argument(
        "--episodes",
        type=int,
        default=DEFAULT_EPISODES,
        help="Paired seeds per cell (default: %(default)s)",
    )
    p.add_argument(
        "--seed", "--start-seed", type=int, default=DEFAULT_POINT["params"]["seed"]
    )
    p.add_argument("--gpus", default="1,2,3")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    levels = list(LEVELS) if args.levels == "all" else args.levels.split(",")
    sampling_grid = [int(s) for s in args.sampling_steps.split(",")]
    gpus = [int(n) for n in args.gpus.split(",")]
    if not gpus or len(set(gpus)) != len(gpus) or min(gpus) < 0:
        p.error("Select distinct nonnegative GPU indices")
    output = args.output_dir.expanduser().absolute()
    if output.exists():
        p.error("Output directory already exists; use a new directory")
    interpreter = shutil.which(str(args.python.expanduser()))
    if interpreter is None:
        p.error("Python interpreter was not found or is not executable")
    jobs = make_jobs(
        python=Path(interpreter).absolute(),
        policy_dir=args.policy_dir.expanduser().resolve(),
        output_dir=output,
        levels=levels,
        sampling_steps=sampling_grid,
        episodes=args.episodes,
        start_seed=args.seed,
    )
    preflight(jobs)
    plan = {
        "format": "kinetix-flow-quality-sweep-v2",
        "status": "planned",
        "levels": levels,
        "sampling_steps": sampling_grid,
        "episodes_per_cell": args.episodes,
        "start_seed": args.seed,
        "expected_episodes": len(levels) * len(sampling_grid) * args.episodes,
        "gpus": gpus,
        "jobs": jobs,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    output.mkdir(parents=True)
    (output / "logs").mkdir()
    lock, pending = threading.Lock(), queue.Queue()
    for job in jobs:
        pending.put(job)
    start = time.perf_counter()
    plan.update(status="running", started_at=utc_now())

    def save():
        write_json(output / "sweep-manifest.json", plan)

    save()

    def worker(gpu):
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            command = [*job["command_prefix"], *job["args"], "--gpu", str(gpu)]
            started = time.perf_counter()
            with lock:
                job.update(status="running", gpu=gpu, command=command)
                save()
            progress.log(f"Starting {job['task']} on GPU {gpu}")
            try:
                with (output / "logs" / f"{job['task']}.log").open("x") as log:
                    result = subprocess.run(
                        command,
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                code = result.returncode
                if code == 0:
                    result_manifest = json.loads(
                        (Path(job["output_dir"]) / "case-manifest.json").read_text()
                    )
                    if (
                        result_manifest["status"] != "completed"
                        or result_manifest["completed_episodes"]
                        != len(sampling_grid) * args.episodes
                    ):
                        raise ValueError(
                            "Child exited without complete evaluation coverage"
                        )
                error = None
            except Exception as exc:
                code = -1
                error = f"{type(exc).__name__}: {exc}"
            with lock:
                job.update(
                    status="completed" if code == 0 else "failed",
                    returncode=code,
                    host_seconds=time.perf_counter() - started,
                )
                if error:
                    job["error"] = error
                save()
            progress.log(
                f"Finished {job['task']}: status={job['status']} wall_seconds={job['host_seconds']:.3f}"
            )
            pending.task_done()

    rows = LedgerCounts()
    ledgers = [Path(job["output_dir"]) / "episodes.jsonl" for job in jobs]
    with (
        follow(
            "KINETIX quality",
            plan["expected_episodes"],
            lambda: sum(map(rows, ledgers)),
        ) as progress,
        ThreadPoolExecutor(max_workers=len(gpus)) as pool,
    ):
        futures = [pool.submit(worker, gpu) for gpu in gpus]
        for future in futures:
            future.result()
    plan.update(
        status="completed"
        if all(j["status"] == "completed" for j in jobs)
        else "failed",
        host_seconds=time.perf_counter() - start,
        finished_at=utc_now(),
    )
    save()
    if plan["status"] != "completed":
        raise SystemExit(
            "One or more tasks failed; inspect logs and do not treat this as a complete sweep"
        )
    print(f"Completed {plan['expected_episodes']} episodes. Results: {output}")


if __name__ == "__main__":
    main()
