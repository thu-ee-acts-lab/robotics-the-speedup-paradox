"""Read DOM trial ledgers and summarize a single condition."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

from robotics_bench.case_run import write_json
from robotics_bench.statistics import summarize_episodes


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]


def attach_chunk_counts(episodes, requests, expected_episodes):
    """Join one complete batch or an acknowledged prefix of the two ledgers."""
    if len(episodes) != expected_episodes or {
        row["episode_id"] for row in episodes
    } != set(range(expected_episodes)):
        raise ValueError("Incomplete episode coverage")
    generated = defaultdict(int)
    seen = set()
    for event in requests:
        if event.get("kind") != "chunk_generated":
            continue
        key = event["episode_id"], event["chunk_id"]
        if key in seen or event["episode_id"] not in range(expected_episodes):
            raise ValueError("Duplicate or unknown chunk event identity")
        seen.add(key)
        generated[event["episode_id"]] += 1
    for row in episodes:
        episode_id = row["episode_id"]
        if row.get("policy_starved") and not generated[episode_id]:
            raise ValueError("No model generation for starved episode")
        row["chunk_count"] = generated[episode_id]
        if "applied_chunk_ids" in row:
            ids = row["applied_chunk_ids"]
            if len(set(ids)) != len(ids) or row["applied_chunks"] != len(ids):
                raise ValueError("Applied chunk ledger is inconsistent")
            if any((row["episode_id"], chunk_id) not in seen for chunk_id in ids):
                raise ValueError("Applied chunk has no matching model generation event")


def cell_metrics(episodes):
    """Use the same success, budget and chunk accounting across study attempts."""
    budgets = {row["task"]: row["max_primitive_steps"] for row in episodes}
    if any(row["max_primitive_steps"] != budgets[row["task"]] for row in episodes):
        raise ValueError("Per-task episode budgets differ")
    stats = summarize_episodes(episodes, task_max_steps=budgets)["overall"]
    successful = [row for row in episodes if row["success"]]
    return {
        **stats,
        "mean_chunks_success": stats["successful_episodes"]["mean_chunk_count"],
        "generated_chunks": sum(row["chunk_count"] for row in episodes),
        "mean_applied_chunks_success": fmean(
            row["applied_chunks"] for row in successful
        )
        if successful and all("applied_chunks" in row for row in successful)
        else None,
    }


def summarize(output, expected_episodes):
    output = Path(output)
    episodes = lines(output / "episodes.jsonl")
    requests = lines(output / "requests.jsonl")
    attach_chunk_counts(episodes, requests, expected_episodes)
    samples = defaultdict(list)
    for event in requests:
        if event.get("kind") != "chunk_generated":
            continue
        for field in (
            "worker_compute_ms",
            "model_compute_ms",
            "native_pacing_ms",
            "release_wait_ms",
            "effective_service_ms",
            "overshoot_ms",
        ):
            if event.get(field) is not None:
                samples[field].append(event[field])
    for row in episodes:
        episode_id = row["episode_id"]
        controls = output / f"episode-{episode_id:06d}-controls.jsonl"
        if controls.exists():
            applied = set()
            for control in lines(controls):
                chunk = control.get("chunk_id")
                if chunk is None:
                    continue
                for domain in ("wall", "sim"):
                    age = control.get(f"action_age_{domain}_ms")
                    if age is not None:
                        samples[f"observation_age_{domain}_ms"].append(age)
                        if not control["held"] and chunk not in applied:
                            samples[f"action_delay_{domain}_ms"].append(age)
                if not control["held"]:
                    applied.add(chunk)
    stats = cell_metrics(episodes)
    manifest = output / "case-manifest.json"
    options = read(manifest)["options"] if manifest.is_file() else {}
    result = {
        **stats,
        "options": options,
        "policy_starved_episodes": sum(
            bool(row.get("policy_starved")) for row in episodes
        ),
        "camera_samples": sum(row["camera_samples"] for row in episodes)
        if all("camera_samples" in row for row in episodes)
        else None,
        "held_control_steps": sum(row.get("held_control_steps", 0) for row in episodes),
        "expired_chunks": sum(row.get("expired_chunks", 0) for row in episodes),
        "expired_actions": sum(row.get("expired_actions", 0) for row in episodes),
        "timing": {
            field: {"count": len(values), "mean": fmean(values)}
            for field, values in samples.items()
        },
    }
    write_json(output / "summary.json", result)
    write_json(
        output / "coverage.json",
        dict(
            status="passed",
            expected_episodes=expected_episodes,
            completed_episodes=len(episodes),
            successes=stats["successes"],
        ),
    )

    def fmt(value):
        return "N/A" if value is None else f"{value:.6f}"

    rows = [
        "# DynamicVLA + DOM",
        f"Episodes = {len(episodes)}",
        f"Schedule = {options.get('mode')}, sampling steps = {options.get('sampling_steps')}, "
        f"speed scale = {options.get('object_speed_scale')}, "
        f"delay = {options.get('delay_mode')} ({options.get('latency_ms')} ms)",
        f"Success rate = {stats['success_rate']:.6f}",
        f"Mean generated chunks (successful episodes) = {fmt(result['mean_chunks_success'])}",
        f"Mean applied chunks (successful episodes) = {fmt(result['mean_applied_chunks_success'])}",
        f"Mean control steps (failure budget) = {fmt(stats['failure_penalized']['mean_control_steps'])}",
        f"Mean control steps (successful episodes) = {fmt(stats['successful_episodes']['mean_control_steps'])}",
        f"Starved episodes = {result['policy_starved_episodes']}, expired chunks = {result['expired_chunks']}, held steps = {result['held_control_steps']}",
        "Action delay counts the first application per chunk. Observation age also includes held controls.",
        "| Timing (ms) | Samples | Mean |\n| --- | ---: | ---: |\n"
        + "\n".join(
            f"| {name} | {sample['count']} | {sample['mean']:.3f} |"
            for name, sample in result["timing"].items()
        ),
    ]
    (output / "summary.md").write_text("\n\n".join(rows) + "\n")
    return result
