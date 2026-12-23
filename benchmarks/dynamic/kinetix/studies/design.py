"""Paired sampling-step and latency grid for predictive TISED (Appendix B.2)."""

import csv
import math
from pathlib import Path
import struct

from robotics_bench.dynamic.kinetix.protocol import LEVELS, delay_plan
from robotics_bench.study.spec import load_plan, validate_calibration

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ARCHIVE = ROOT / "docs/data/kinetix-hardware-latencies-20260811.csv"
DEFAULT_POINT = load_plan(ROOT / "configs/studies/predictive_tised.yaml")["points"][0]
DEFAULT_TASKS = tuple(DEFAULT_POINT["params"]["levels"])
DEFAULT_EPISODES = DEFAULT_POINT["params"]["episodes"]
QUALITY_STEPS = tuple(DEFAULT_POINT["params"]["sampling_steps"])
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
    if any(set(values) != set(QUALITY_STEPS) for values in profiles.values()):
        raise ValueError("Each hardware profile must contain exactly s=1..5")
    if profiles["local_ada"][5] <= 0:
        raise ValueError("Ada reference latency at s=5 must be positive")
    return profiles


def study_delay(latency_ms, mode):
    return delay_plan(
        latency_ms, physics_dt=1 / 60, frame_skip=2, execute_horizon=4, mapping=mode
    )


def cell_key(task, sampling_steps, plan):
    """Match conditions by the float32 command weights consumed by the runner."""
    weights = [w for pair in plan["old_weights"] for w in pair]
    return task, sampling_steps, struct.pack("8f", *weights)


def make_matrix(tasks, profiles, *, calibration=None, include_coarse=None):
    grid = validate_calibration(
        DEFAULT_POINT["calibration"] if calibration is None else calibration
    )
    if include_coarse is not None:
        grid = {**grid, "include_coarse": include_coarse}
    modes = ["fine", "coarse"] if grid["include_coarse"] else ["fine"]
    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) - set(LEVELS):
        raise ValueError("Select distinct supported tasks")
    for mode in modes:
        delays = [study_delay(ms, mode) for ms in grid[f"{mode}_ms"]]
        if len(
            {cell_key(tasks[0], grid["sampling_steps"], delay) for delay in delays}
        ) != len(delays):
            raise ValueError(f"Duplicate effective {mode} calibration delays")
        limit = delays[-1]["effective_latency_ms"]
        for values in profiles.values():
            for ms in values.values():
                if study_delay(ms, mode)["effective_latency_ms"] > limit + 1e-8:
                    raise ValueError(
                        f"{mode} calibration does not cover hardware delays"
                    )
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
                    group = (
                        f"{task}/delay" if mode == "fine" else f"{task}/delay-coarse"
                    )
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
        for sampling_steps in QUALITY_STEPS:
            add(task, "quality", "fine", sampling_steps, 0.0, "zero_delay")
        for mode in modes:
            for ms in grid[f"{mode}_ms"]:
                add(task, "calibration", mode, grid["sampling_steps"], ms)
        for mode in modes:
            for hardware, values in profiles.items():
                for sampling_steps, latency in values.items():
                    add(task, "validation", mode, sampling_steps, latency, hardware)
    return {
        "calibration": grid,
        "quality_steps": list(QUALITY_STEPS),
        "modes": modes,
        "conditions": conditions,
        "executions": list(executions.values()),
        "jobs": list(jobs.values()),
    }
