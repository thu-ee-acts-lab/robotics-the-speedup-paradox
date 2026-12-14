"""Shared stdlib-only case runner helpers: atomic JSON, console logging, GPU/EGL, and summaries."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
import os
import traceback
from pathlib import Path
import subprocess
import sys


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def environment(overrides):
    """Limit device selection and offline settings to the current run."""
    saved = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def run_context(plan, overrides, *, manifest_name="case-manifest.json"):
    """Own the output directory, environment, log and final run status."""
    output = Path(plan["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    manifest = {**plan, "status": "running", "started_at": utc_now()}
    path = output / manifest_name
    write_json(path, manifest)
    try:
        with environment(overrides), console_log(output / "run.log"):
            if "paper_async" in plan:
                write_json(output / "paper-async.json", plan["paper_async"])
            yield manifest
        manifest["status"] = "completed"
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(
            output / "failure.json",
            {"error": manifest["error"], "traceback": traceback.format_exc()},
        )
        raise
    finally:
        manifest["finished_at"] = utc_now()
        write_json(path, manifest)


def append_json(stream, row):
    stream.write(json.dumps(row, allow_nan=False) + "\n")
    stream.flush()


def write_json(path: Path, value, *, default=None) -> None:
    target = Path(path)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False, default=default) + "\n"
    )
    temporary.replace(target)


class Tee:
    def __init__(self, original, log):
        self.original, self.log = original, log

    def write(self, text: str) -> int:
        self.log.write(text)
        self.log.flush()
        return self.original.write(text)

    def flush(self) -> None:
        self.log.flush()
        self.original.flush()

    def __getattr__(self, name: str):
        return getattr(self.original, name)


@contextmanager
def console_log(path: Path):
    with Path(path).open("x", encoding="utf-8", buffering=1) as log:
        with (
            redirect_stdout(Tee(sys.stdout, log)),
            redirect_stderr(Tee(sys.stderr, log)),
        ):
            yield


def egl_index(selector: str) -> str:
    if selector.isdigit():
        return selector
    listing = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    for line in listing.splitlines():
        index, uuid = (part.strip() for part in line.split(",", 1))
        if uuid == selector:
            return index
    raise ValueError("GPU UUID is not present in the NVIDIA device list")


def coverage_report(planned, rows, max_steps, status, error=None):
    expected = {}
    for item in planned:
        expected.setdefault(item["task"], []).append(item["init_state_id"])
    tasks = {}
    for task, ids in expected.items():
        finished = [row for row in rows if row["task"] == task]
        tasks[task] = {
            "episodes": len(finished),
            "successes": sum(row["success"] for row in finished),
            "init_state_ids": sorted(row["init_state_id"] for row in finished),
            "expected_init_state_ids": ids,
        }
    value = {
        "status": status,
        "expected_episodes": len(planned),
        "completed_episodes": len(rows),
        "successes": sum(row["success"] for row in rows),
        "max_primitive_steps": max_steps,
        "tasks": tasks,
        "updated_at": utc_now(),
    }
    if error:
        value["error"] = error
    return value


def evaluation_results(rows):
    results = {}
    for task in ["overall", *sorted({row["task"] for row in rows})]:
        selected = (
            rows if task == "overall" else [row for row in rows if row["task"] == task]
        )
        results[task] = {
            "episodes": len(selected),
            "successes": sum(row["success"] for row in selected),
            "pc_successes": 100
            * sum(row["success"] for row in selected)
            / len(selected),
            "avg_episode_length": sum(row["primitive_steps"] for row in selected)
            / len(selected),
        }
    return results
