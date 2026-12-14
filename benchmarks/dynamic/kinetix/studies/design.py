"""Paired sampling-step and latency grid for predictive TISED (Appendix B.2)."""

import csv
import math
from pathlib import Path
import struct

from robotics_bench.dynamic.kinetix.protocol import LEVELS, delay_plan

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ARCHIVE = ROOT / "docs/data/kinetix-hardware-latencies-20260811.csv"
DEFAULT_TASKS = ("mjc_walker", "catapult", "trampoline", "mjc_half_cheetah")
HARDWARE = ("local_ada", "rtx3090", "agx15", "agx30")


def read_profiles(path):
    profiles = {name: {} for name in HARDWARE}
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            hardware = row["profile_id"]
            if hardware not in profiles:
                raise ValueError(f"Unsupported hardware profile: {hardware}")
            sampling_steps, latency = (
                int(row.get("sampling_steps") or row["flow_steps"]),
                float(row["latency_ms"]),
            )
            if sampling_steps in profiles[hardware]:
                raise ValueError("Duplicate hardware/sampling-step profile row")
            if not math.isfinite(latency) or latency < 0:
                raise ValueError("Profile latency must be finite and nonnegative")
            profiles[hardware][sampling_steps] = latency
    if any(set(values) != set(range(1, 6)) for values in profiles.values()):
        raise ValueError("Each hardware profile must contain exactly s=1..5")
    return profiles


def study_delay(latency_ms, mode):
    return delay_plan(
        latency_ms, physics_dt=1 / 60, frame_skip=2, execute_horizon=4, mapping=mode
    )


def cell_key(task, sampling_steps, plan):
    """Match conditions by the float32 command weights consumed by the runner."""
    weights = [w for pair in plan["old_weights"] for w in pair]
    return task, sampling_steps, struct.pack("8f", *weights)


def make_matrix(tasks, profiles):
    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) - set(LEVELS):
        raise ValueError("Select distinct supported tasks")
    conditions, executions, jobs, sources = [], {}, {}, {}

    def add(task, role, mode, sampling_steps, latency, hardware="none"):
        plan = study_delay(latency, mode)
        key = cell_key(task, sampling_steps, plan)
        if key not in sources:
            if role == "quality":
                source = {"kind": "baseline", "id": f"{task}/s{sampling_steps}"}
            else:
                execution_id = f"e{len(executions):04d}"
                if role == "calibration":
                    group = f"{task}/delay"
                elif mode == "fine":
                    group = f"{task}/hardware-{hardware}"
                else:
                    # A custom hardware grid can have different step sets per delay bin.
                    delay_steps = round(plan["effective_latency_ms"] / (1000 / 30))
                    group = f"{task}/coarse-d{delay_steps}"
                execution = {
                    "id": execution_id,
                    "task": task,
                    "sampling_steps": sampling_steps,
                    "mode": mode,
                    "latency_ms": (
                        plan["effective_latency_ms"] if mode == "coarse" else latency
                    ),
                    "effective_latency_ms": plan["effective_latency_ms"],
                    "job": group,
                    "phase": "calibration" if role == "calibration" else "validation",
                }
                executions[execution_id] = execution
                job = jobs.setdefault(
                    group,
                    {
                        "id": group,
                        "task": task,
                        "mode": mode,
                        "phase": execution["phase"],
                        "hardware": hardware,
                        "execution_ids": [],
                    },
                )
                job["execution_ids"].append(execution_id)
                source = {"kind": "execution", "id": execution_id}
            sources[key] = (source, role)
        source, original_role = sources[key]
        conditions.append(
            {
                "id": f"c{len(conditions):04d}",
                "task": task,
                "role": role,
                "mode": mode,
                "sampling_steps": sampling_steps,
                "hardware": hardware,
                "requested_latency_ms": latency,
                "effective_latency_ms": plan["effective_latency_ms"],
                "source": source,
                "calibration_overlap": role == "validation"
                and original_role in {"quality", "calibration"},
            }
        )

    for task in tasks:
        for sampling_steps in range(1, 6):
            add(task, "quality", "fine", sampling_steps, 0.0, "zero_delay")
        for k in range(9):
            add(task, "calibration", "fine", 5, k * (1000 / 120))
        for k in range(3):
            add(task, "calibration", "coarse", 5, k * (1000 / 30))
        for mode in ("fine", "coarse"):
            for hardware, values in profiles.items():
                for sampling_steps, latency in values.items():
                    add(task, "validation", mode, sampling_steps, latency, hardware)
    return {
        "conditions": conditions,
        "executions": list(executions.values()),
        "jobs": list(jobs.values()),
    }
