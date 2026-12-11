"""Shared stdlib-only case runner helpers: atomic JSON, console logging, GPU/EGL, and summaries."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys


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
        "updated_at": datetime.now(timezone.utc).isoformat(),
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
