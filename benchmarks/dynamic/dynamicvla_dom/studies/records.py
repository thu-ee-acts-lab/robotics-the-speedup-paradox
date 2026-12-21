"""Read acknowledged DOM-CR trials from immutable attempt directories."""

from itertools import islice
import json

from robotics_bench.dynamic.dynamicvla_dom.results import attach_chunk_counts, read
from .design import condition, settings

CONDITION_FIELDS = (
    "hardware",
    "sampling_steps",
    "object_speed_scale",
    "mode",
    "delay_mode",
    "latency_ms",
    "rendering_mode",
    "on_demand_render",
)
EPISODE_FIELDS = (
    "task",
    "env_seed",
    "episode_id",
    "init_state_id",
    "success",
    "termination_reason",
    "chunk_count",
    "applied_chunks",
    "primitive_steps",
    "max_primitive_steps",
    "control_dt_s",
    "sim_duration_s",
    "wall_duration_s",
    "policy_starved",
    "held_control_steps",
    "camera_samples",
)


def confirmed_rows(folder, manifest):
    opts = manifest["options"]
    complete = manifest["status"] == "completed"
    count = opts["episodes"] if complete else manifest.get("completed_episodes", 0)
    if not count:
        return []
    if complete:
        coverage = read(folder / "coverage.json")
        if coverage["status"] != "passed" or coverage["completed_episodes"] != count:
            raise ValueError(f"Invalid episode coverage in {folder}")
    elif not 0 < count < opts["episodes"]:
        raise ValueError(f"Invalid checkpoint in {folder}")

    # An interruption can leave an unacknowledged row or partial JSON at the end.
    with (folder / "episodes.jsonl").open("rb") as stream:
        rows = list(map(json.loads, stream if complete else islice(stream, count)))
    with (folder / "requests.jsonl").open("rb") as stream:
        events = (
            json.loads(line) for line in stream if complete or line.endswith(b"\n")
        )
        if not complete:
            events = (event for event in events if event.get("episode_id", 0) < count)
        attach_chunk_counts(rows, events, count)
    return rows


def collect(root, study):
    """Return one row per planned identity, independent of local episode numbering."""
    grid = {condition(c): c for c in study["conditions"]}
    done = {}
    failures = []
    for scene in study["scenes"]:
        task = scene["task"]
        for attempt in sorted((root / "runs" / task).glob("attempt-*")):
            sweep = attempt / "sweep-manifest.json"
            if sweep.is_file() and read(sweep)["status"] == "failed":
                failures.append(str(attempt.relative_to(root)))
            for path in sorted(attempt.glob("*/case-manifest.json")):
                manifest = read(path)
                opts = manifest["options"]
                cell = condition(opts)
                if (
                    settings(opts) != grid.get(cell)
                    or manifest["resources"]["env_cfg"] != scene["env_cfg"]
                ):
                    raise ValueError(f"Unplanned condition in {path}")
                for row in confirmed_rows(path.parent, manifest):
                    seed = row["env_seed"]
                    if (
                        row["task"] != task
                        or seed != opts["seed"] + row["episode_id"]
                        or seed not in scene["seeds"]
                    ):
                        raise ValueError(f"Unexpected task or seed in {path}")
                    key = task, seed, cell
                    if key in done:
                        raise ValueError(f"Duplicate trial {key} in {path}")
                    done[key] = {
                        **{name: opts[name] for name in CONDITION_FIELDS},
                        **{name: row[name] for name in EPISODE_FIELDS},
                        "run_dir": str(path.parent.relative_to(root)),
                    }
    expected = study["expected_episodes"]
    status = dict(
        status="completed" if len(done) == expected else "incomplete",
        expected_episodes=expected,
        completed_episodes=len(done),
        pending_episodes=expected - len(done),
        failed_attempts=failures,
    )
    return done, status
