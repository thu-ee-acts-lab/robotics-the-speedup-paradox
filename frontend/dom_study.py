"""Export the same confirmed DOM trials and metrics used by the study CLI."""

from collections import defaultdict
import json
from pathlib import Path
import sys
import time

from build_real_cases import read_jsonl
from dom_timeline import study_timeline

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks/dynamic")]

from robotics_bench.case_run import utc_now  # noqa: E402
from robotics_bench.dynamic.dynamicvla_dom.results import read  # noqa: E402
from dynamicvla_dom.studies.design import condition  # noqa: E402
from dynamicvla_dom.studies.records import collect  # noqa: E402
from dynamicvla_dom.studies.reporting import tables  # noqa: E402


def requests(folder):
    events = defaultdict(list)
    with (folder / "requests.jsonl").open("rb") as stream:
        for line in stream:
            # The next trial may be writing its final packet during a refresh.
            if line.endswith(b"\n"):
                event = json.loads(line)
                events[event["episode_id"]].append(event)
    return events


def replay(folder, row, events):
    name = f"episode-{row['episode_id']:06d}"
    controls = read_jsonl(folder / f"{name}-controls.jsonl")
    if len(controls) != row["primitive_steps"]:
        raise ValueError(f"Inconsistent DOM control log in {folder / name}")
    virtual = row["delay_mode"] == "virtual"
    timeline = study_timeline(
        controls,
        events,
        row["control_dt_s"] * 1000,
        virtual_ms=row["latency_ms"] if virtual else None,
    )
    return dict(
        **timeline,
        videoSyncMode="sim_linear",
        virtual=virtual,
        reason=row["termination_reason"],
        success=row["success"],
        held=row["held_control_steps"],
        chunks=row["chunk_count"],
        applied=row["applied_chunks"],
        wallSeconds=row["wall_duration_s"],
    )


def snapshots(root, video, *, watch=False):
    study = read(root / "study.json")
    indices = {condition(c): i for i, c in enumerate(study["conditions"])}
    trials = {
        (s["task"], seed): dict(task=s["task"], seed=seed, runs={})
        for s in study["scenes"]
        for seed in s["seeds"]
    }
    trial_ids = {key: i for i, key in enumerate(trials)}
    previous = None
    while True:
        done, status = collect(root, study)
        if status != previous:
            summary, per_scene, rows = tables(study, done)
            new = defaultdict(list)
            for row in rows:
                trial = trials[row["task"], row["env_seed"]]
                index = indices[condition(row)]
                if index not in trial["runs"]:
                    new[row["run_dir"]].append((trial, index, row))
            for directory, group in new.items():
                folder = root / directory
                events = requests(folder)
                for trial, index, row in group:
                    side = replay(folder, row, events[row["episode_id"]])
                    number = trial_ids[row["task"], row["env_seed"]]
                    source = folder / f"episode-{row['episode_id']:06d}.mp4"
                    side["video"] = (
                        video(source, f"dom-study-{number}-{index}")
                        if source.is_file()
                        else None
                    )
                    trial["runs"][index] = side
            yield dict(
                id="dom-study",
                label={"zh": "DynamicVLA · 正式实验", "en": "DynamicVLA · Study"},
                completed=len(done),
                expected=status["expected_episodes"],
                failedAttempts=len(status["failed_attempts"]),
                created=study.get("created_at"),
                updated=utc_now(),
                watching=watch and bool(status["pending_episodes"]),
                summary=summary,
                perScene=per_scene,
                trials=list(trials.values()),
            )
            previous = status
        if not watch or not status["pending_episodes"]:
            return
        time.sleep(10)
