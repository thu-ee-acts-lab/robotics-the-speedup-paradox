"""Shared static case runner boundary protocols and lifecycle helpers (stdlib only)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from robotics_bench.provenance import (
    console_log as console_log,
    egl_index as egl_index,
    write_json as write_json,
)


@runtime_checkable
class PolicyEngine(Protocol):
    """Minimal inference boundary: consumes a prepared observation and returns actions."""

    def predict(
        self, observation: Any, *, description: str, seed: int
    ) -> dict[str, Any]: ...

    def close(self) -> None: ...


@runtime_checkable
class SimulatorEnv(Protocol):
    """Minimal simulator boundary: manages environment reset, stepping, and cleanup."""

    def reset(self, init_state_id: int) -> Any: ...

    def step(self, action: Any) -> tuple[Any, bool, bool]: ...

    def close(self) -> None: ...


@contextmanager
def scoped_env(updates: dict[str, str]):
    """Temporarily apply environment variables and restore the prior state on exit."""
    previous = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def package_versions(names: tuple[str, ...] | list[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def require_audit_passed(path: Path) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise RuntimeError(f"Checkpoint audit file is missing: {target}")
    audit = json.loads(target.read_text(encoding="utf-8"))
    if audit.get("status") != "passed":
        raise RuntimeError(f"Checkpoint audit did not pass: {target}")
    return audit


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
