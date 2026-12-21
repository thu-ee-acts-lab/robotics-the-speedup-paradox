"""Episode-weighted DOM-CR tables, with wall and simulation time kept separate."""

import csv
from statistics import fmean

from robotics_bench.case_run import write_json
from robotics_bench.statistics import summarize_episodes, wilson
from .design import condition
from .plotting import write_plot
from .records import collect, CONDITION_FIELDS, EPISODE_FIELDS


def mean(rows, field):
    return fmean(r[field] for r in rows) if rows else None


def metrics(rows, expected):
    good = [r for r in rows if r["success"]]
    budgets = {r["task"]: r["max_primitive_steps"] for r in rows}
    if rows:
        stats = summarize_episodes(rows, task_max_steps=budgets)["overall"]
        low, high = wilson(stats["successes"], stats["episodes"])
    return dict(
        expected_episodes=expected,
        episodes=len(rows),
        successes=len(good),
        timeouts=sum(r["termination_reason"] == "timeout" for r in rows),
        native_failures=sum(r["termination_reason"] == "native_failure" for r in rows),
        success_rate=stats["success_rate"] if rows else None,
        ci95_low=low if rows else None,
        ci95_high=high if rows else None,
        mean_chunks=mean(rows, "chunk_count"),
        mean_applied_chunks=mean(rows, "applied_chunks"),
        mean_chunks_success=mean(good, "chunk_count"),
        mean_applied_chunks_success=mean(good, "applied_chunks"),
        mean_sim_s=mean(rows, "sim_duration_s"),
        mean_wall_s=mean(rows, "wall_duration_s"),
        mean_sim_s_success=mean(good, "sim_duration_s"),
        mean_wall_s_success=mean(good, "wall_duration_s"),
        mean_penalized_steps=stats["failure_penalized"]["mean_control_steps"]
        if rows
        else None,
        mean_penalized_sim_s=fmean(
            r["sim_duration_s"]
            if r["success"]
            else r["max_primitive_steps"] * r["control_dt_s"]
            for r in rows
        )
        if rows
        else None,
    )


def paired(rows, done):
    """Compare common successes at the same scene, seed, profile and speed."""
    current, reference = [], []
    for r in rows:
        key = r["task"], r["env_seed"], (r["hardware"], 10, r["object_speed_scale"])
        other = done.get(key)
        if r["success"] and other and other["success"]:
            current.append(r)
            reference.append(other)
    return dict(
        common_successes_vs_s10=len(current),
        paired_mean_sim_s=mean(current, "sim_duration_s"),
        paired_s10_mean_sim_s=mean(reference, "sim_duration_s"),
        paired_mean_wall_s=mean(current, "wall_duration_s"),
        paired_s10_mean_wall_s=mean(reference, "wall_duration_s"),
        paired_mean_chunks=mean(current, "chunk_count"),
        paired_s10_mean_chunks=mean(reference, "chunk_count"),
    )


def tables(study, done):
    overall, per_scene, episodes = [], [], []
    expected = sum(len(scene["seeds"]) for scene in study["scenes"])
    budgets = {}
    for row in done.values():
        budget = row["max_primitive_steps"], row["control_dt_s"]
        if budgets.setdefault(row["task"], budget) != budget:
            raise ValueError(f"Control budget changed for {row['task']}")
    compare = any(c["sampling_steps"] == 10 for c in study["conditions"])
    for options in study["conditions"]:
        fields = {k: options[k] for k in CONDITION_FIELDS}
        group = []
        for scene in study["scenes"]:
            task = scene["task"]
            keys = [(task, seed, condition(options)) for seed in scene["seeds"]]
            rows = [done[key] for key in keys if key in done]
            per_scene.append(dict(task=task, **fields, **metrics(rows, len(keys))))
            group.extend(rows)
        summary = dict(**fields, **metrics(group, expected))
        if compare:
            summary.update(paired(group, done))
        overall.append(summary)
        episodes.extend(group)
    return overall, per_scene, episodes


def write_csv(path, rows, fields=None):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields or list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def report(root, study):
    done, status = collect(root, study)
    summary, per_scene, episodes = tables(study, done)
    write_csv(
        root / "episodes.csv", episodes, (*CONDITION_FIELDS, *EPISODE_FIELDS, "run_dir")
    )
    write_csv(root / "per_scene.csv", per_scene)
    write_csv(root / "summary.csv", summary)
    write_json(root / "summary.json", dict(**status, conditions=summary))
    write_plot(root / "report.html", summary, status)
    return status
