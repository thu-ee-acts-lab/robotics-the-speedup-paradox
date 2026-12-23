"""Schedule resumable study jobs. Each worker runs the standard KINETIX CLI."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from robotics_bench.case_run import utc_now, write_json
from robotics_bench.progress import LedgerCounts, follow
from .design import QUALITY_STEPS, ROOT
from .records import job_cells

RUN_SCRIPT = Path(__file__).resolve().parents[1] / "run.py"


def study(point, root, args, invoke):
    """Use the paired sweep and native predictor phases for a YAML study."""
    from robotics_bench.study.points import flags

    from .flow_quality import ensure_sweep, sweep_status

    directory = root / "predictor"
    if args.command != "run":
        if (directory / "status.json").is_file():
            if args.command == "status":
                invoke("predictor", "status", "--study-dir", str(directory))
            else:
                analyzer = Path(__file__).with_name("analyze_latency_study.py")
                invoke(
                    "python",
                    "core",
                    str(analyzer.relative_to(ROOT)),
                    "report",
                    "--study-dir",
                    str(directory),
                )
        elif args.command == "report":
            raise ValueError("No study results available")
        else:
            print(sweep_status(root))
        return
    if not (directory / "study.json").exists():
        params = point["params"]
        options = dict(
            quality_run=args.quality_run
            or ensure_sweep(root, params, args.gpus, invoke),
            tasks=",".join(params["levels"]),
            calibration_json=json.dumps(point["calibration"], separators=(",", ":")),
            episodes=params["episodes"],
            start_seed=params["seed"],
            output_dir=directory,
        )
        invoke("predictor", "plan", *flags(options))
    invoke("predictor", "finish", "--study-dir", str(directory), "--gpus", args.gpus)


def interpreter_path(path):
    # Resolving a venv's python symlink bypasses its pyvenv.cfg and dependencies.
    path = Path(path).expanduser().absolute()
    if not path.is_file():
        raise ValueError(f"Python interpreter does not exist: {path}")
    return path


def job_command(study, job, directory, *, python, gpu, output):
    count = 2 if job["phase"] == "verification" else study["episodes_per_cell"]
    command = [
        str(python),
        str(RUN_SCRIPT),
        "--policy-dir",
        study["policy_dir"],
        "--levels",
        job["task"],
        "--mapping",
        job["mode"],
        "--episodes",
        str(count),
        "--seed",
        str(study["start_seed"]),
        "--gpu",
        str(gpu),
        "--output-dir",
        str(output),
    ]
    if job["phase"] == "verification":
        return command + [
            "--sampling-steps",
            ",".join(map(str, study.get("quality_steps", QUALITY_STEPS))),
            "--latencies-ms",
            "0",
            "--validate-native",
        ]
    executions = {row["id"]: row for row in study["executions"]}
    cells = [executions[key] for key in job["execution_ids"]]
    sampling_grid = sorted({row["sampling_steps"] for row in cells})
    command += ["--sampling-steps", ",".join(map(str, sampling_grid))]
    if job["mode"] == "fine" and job["phase"] == "validation":
        profile = directory / "profiles" / f"{job['hardware']}.csv"
        return command + ["--latency-profile", str(profile)]
    latencies = sorted({row["latency_ms"] for row in cells})
    return command + ["--latencies-ms", ",".join(map(repr, latencies))]


def gpu_is_empty(gpu):
    status = (
        subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu}",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .split(",")
    )
    processes = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={gpu}",
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    return not processes and float(status[0]) <= 5 and float(status[1]) <= 500


def worker_is_alive(record):
    if not record.get("pid") or not record.get("output"):
        return False
    try:
        arguments = Path(f"/proc/{record['pid']}/cmdline").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError):
        return False
    return str(record["output"]).encode() in arguments


def attach_live_worker(record):
    if record.get("status") in {"running", "external_running"} and worker_is_alive(
        record
    ):
        record.update(status="external_running", attached_existing_worker=True)
        return True
    return False


def check_phase(directory, phase, phases):
    if phase != "verification" and phases.get("verification") != "completed":
        raise ValueError("Complete zero-delay verification before experiments")
    if phase == "validation":
        if (
            phases.get("calibration") != "completed"
            or not (directory / "calibration/frozen-model.json").is_file()
        ):
            raise ValueError(
                "Complete calibration and freeze predictions before validation"
            )


def pending_jobs(study, jobs, records, reuse_study):
    """Reuse only completed paired cells or an identified live process."""
    previous = {}
    if reuse_study:
        previous = json.loads((reuse_study / "status.json").read_text())["jobs"]
    pending = []
    for job in jobs:
        name = job["id"]
        if name not in records and previous.get(name, {}).get("status") in {
            "completed",
            "running",
            "external_running",
        }:
            origin = previous[name]
            records[name] = {
                key: origin[key]
                for key in ("pid", "gpu", "status", "output")
                if key in origin
            }
            records[name]["reused_from_study"] = str(reuse_study.resolve())
        record = records.get(name)
        if record:
            output = Path(record["output"])
            path = output / "case-manifest.json"
            if record["status"] == "completed" or (
                path.exists() and json.loads(path.read_text())["status"] == "completed"
            ):
                job_cells(study, job, output)
                record["status"] = "completed"
                continue
            if attach_live_worker(record):
                continue
        pending.append(job)
    return pending


def wait_for_existing(study, jobs, records, save):
    for job in jobs:
        record = records.get(job["id"], {})
        if record.get("status") != "external_running":
            continue
        output = Path(record["output"])
        while worker_is_alive(record):
            time.sleep(5)
        job_cells(study, job, output)
        record.update(status="completed", finished_at=utc_now())
        save()


def phase_progress(study, jobs, records, phase):
    # Count unique executions, not logical conditions that reuse identical runs.
    totals = {
        job["id"]: 2 * len(study.get("quality_steps", QUALITY_STEPS))
        if phase == "verification"
        else len(job["execution_ids"]) * study["episodes_per_cell"]
        for job in jobs
    }
    rows = LedgerCounts()

    def completed():
        count = 0
        for name, total in totals.items():
            record = records.get(name)
            if not record:
                continue
            if record["status"] == "completed":
                count += total
            elif record["status"] in ("running", "external_running"):
                count += rows(Path(record["output"]) / "episodes.jsonl")
        return count

    return follow(f"KINETIX {phase}", sum(totals.values()), completed)


def run_phase(args):
    directory = args.study_dir.expanduser().resolve()
    args.python = interpreter_path(args.python)
    gpus = [int(value) for value in args.gpus.split(",")]
    if min(gpus) < 0 or len(gpus) != len(set(gpus)) or args.cpus_per_worker < 1:
        raise ValueError(
            "Choose distinct nonnegative GPU indices and positive CPU counts"
        )
    with (directory / "controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        study = json.loads((directory / "study.json").read_text())
        status_path = directory / "status.json"
        status = (
            json.loads(status_path.read_text())
            if status_path.exists()
            else {"jobs": {}, "phases": {}}
        )
        check_phase(directory, args.phase, status["phases"])
        jobs = (
            study["verification_jobs"]
            if args.phase == "verification"
            else [job for job in study["jobs"] if job["phase"] == args.phase]
        )
        pending = pending_jobs(study, jobs, status["jobs"], args.reuse_study)

        def save():
            status["updated_at"] = utc_now()
            write_json(status_path, status)

        status["phases"][args.phase] = "running"
        save()
        try:
            with phase_progress(study, jobs, status["jobs"], args.phase):
                launch_jobs(args, directory, study, gpus, pending, status["jobs"], save)
                wait_for_existing(study, jobs, status["jobs"], save)
        except BaseException:
            status["phases"][args.phase] = "failed"
            raise
        else:
            status["phases"][args.phase] = "completed"
            print(f"Phase {args.phase} completed", flush=True)
        finally:
            save()


def launch_jobs(args, directory, study, gpus, pending, records, save):
    mutex, stopped = threading.Lock(), threading.Event()
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []

    def worker(lane, gpu):
        assigned = cpus[lane * args.cpus_per_worker : (lane + 1) * args.cpus_per_worker]
        while not stopped.is_set():
            with mutex:
                if not pending:
                    return
            if not gpu_is_empty(gpu):
                stopped.wait(10)
                continue
            with mutex:
                if not pending or stopped.is_set():
                    return
                job = pending.pop(0)
                name = job["id"]
                attempt = records.get(name, {}).get("attempt", 0) + 1
                output = directory / "executions" / name / f"attempt-{attempt:03d}"
                output.parent.mkdir(parents=True, exist_ok=True)
                log_path = output.with_suffix(".log")
                command = job_command(
                    study, job, directory, python=args.python, gpu=gpu, output=output
                )
                if assigned:
                    command = ["taskset", "-c", ",".join(map(str, assigned)), *command]
                with log_path.open("x") as log:
                    process = subprocess.Popen(
                        command,
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                record = records[name] = dict(
                    status="running",
                    attempt=attempt,
                    gpu=gpu,
                    pid=process.pid,
                    output=str(output),
                    log=str(log_path),
                    started_at=utc_now(),
                )
                save()
            if not sys.stderr.isatty():
                print(f"Started {name} on GPU {gpu}", flush=True)
            try:
                if process.wait():
                    raise RuntimeError(f"Worker failed. See {log_path}")
                job_cells(study, job, output)
            except Exception as error:
                stopped.set()
                with mutex:
                    record.update(status="failed", error=str(error))
                    save()
                raise
            with mutex:
                record.update(status="completed", finished_at=utc_now())
                save()
            if not sys.stderr.isatty():
                print(f"Completed {name}", flush=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker, lane, gpu) for lane, gpu in enumerate(gpus)]
        for future in futures:
            future.result()
