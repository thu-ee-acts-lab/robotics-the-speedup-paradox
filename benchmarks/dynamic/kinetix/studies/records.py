"""Read paired KINETIX rollouts and match each study condition to its source."""

from collections import defaultdict
import json
from pathlib import Path

from robotics_bench.dynamic.kinetix.protocol import normalize_mapping
from robotics_bench.dynamic.kinetix.results import cell_metrics
from .reporting import wilson
from .design import cell_key, study_delay


def read_episodes(path, *, partial=False):
    """Normalize older run ledgers at the I/O boundary."""
    rows = []
    with Path(path).open() as stream:
        for line in stream:
            if not line.strip() or (partial and not line.endswith("\n")):
                continue
            row = json.loads(line)
            if "sampling_steps" not in row:
                row["sampling_steps"] = row.pop("flow_steps")
            if "chunk_count" not in row:
                row["chunk_count"] = row.pop("inference_calls")
            row["delay_mapping"] = normalize_mapping(row["delay_mapping"])
            rows.append(row)
    return rows


def check_coverage(rows, sampling_grid, *, start_seed, episodes):
    expected = {
        (s, seed)
        for s in sampling_grid
        for seed in range(start_seed, start_seed + episodes)
    }
    actual = {(row["sampling_steps"], row["env_seed"]) for row in rows}
    if len(actual) != len(rows):
        raise ValueError("Duplicate episode key")
    if expected != actual:
        raise ValueError(
            "Episode coverage differs from the paired sampling-step and seed grid"
        )


def read_run(
    directory, task, *, mode, episodes, start_seed, policy_dir=None, allow_partial=False
):
    """Only compare settings that affect the rollout. Older manifests used flat options."""
    manifest = json.loads((directory / "case-manifest.json").read_text())
    options = manifest.get("options", manifest)
    meta = manifest["tasks"][task]
    if (
        policy_dir is not None
        and Path(meta["checkpoint"]).resolve()
        != (Path(policy_dir) / f"worlds_l_{task}.pkl").resolve()
    ):
        raise ValueError(f"Different checkpoint path for {task}")
    if (
        options.get("episodes", options.get("episodes_per_cell")) != episodes
        or options.get("seed", options.get("start_seed")) != start_seed
        or options["execute_horizon"] != 4
        or options["action_noise_std"] != 0.1
        or normalize_mapping(options["mapping"]) != mode
        or meta["max_steps"] != 256
    ):
        raise ValueError(f"Incompatible paired evaluation settings for {task}")
    if "parameter_dtypes" in meta and meta["parameter_dtypes"] != ["float32"]:
        raise ValueError(f"Expected FP32 policy for {task}")
    if manifest["status"] != "completed" and not allow_partial:
        raise ValueError(f"Incomplete evaluation in {directory}")
    return manifest


def check_trials(rows, task, mode):
    for row in rows:
        if (
            row["task"] != task
            or row["delay_mapping"] != mode
            or type(row["success"]) is not bool
            or row["max_primitive_steps"] != 256
            or not 1 <= row["primitive_steps"] <= 256
            or row["physics_steps"] != 2 * row["primitive_steps"]
        ):
            raise ValueError(f"Invalid native {mode} trial for {task}")


def quality_rows(directory, task, policy_dir, *, episodes, start_seed):
    read_run(
        directory,
        task,
        mode="fine",
        policy_dir=policy_dir,
        episodes=episodes,
        start_seed=start_seed,
    )
    rows = read_episodes(directory / "episodes.jsonl")
    check_trials(rows, task, "fine")
    check_coverage(rows, range(1, 6), start_seed=start_seed, episodes=episodes)
    if any(row["requested_latency_ms"] or row["effective_latency_ms"] for row in rows):
        raise ValueError(f"Quality baseline must use zero delay for {task}")
    return rows


def verify_baseline(directory, tasks, policy_dir, *, episodes, start_seed):
    baseline = {}
    for task in tasks:
        quality_rows(
            directory / task, task, policy_dir, episodes=episodes, start_seed=start_seed
        )
        baseline[task] = {"episodes": str(directory / task / "episodes.jsonl")}
    return baseline


def verify_parity(study, task, rows):
    """Both delay modes must reproduce the paired zero-delay outcomes."""
    baseline = read_episodes(study["baseline"][task]["episodes"])
    prior = {(r["sampling_steps"], r["env_seed"]): r for r in baseline}
    check_coverage(rows, range(1, 6), start_seed=study["start_seed"], episodes=2)
    fields = (
        "success",
        "primitive_steps",
        "physics_steps",
        "chunk_count",
        "episode_return",
        "termination_reason",
    )
    for row in rows:
        key = row["sampling_steps"], row["env_seed"]
        if (
            row["requested_latency_ms"]
            or row["effective_latency_ms"]
            or any(row[field] != prior[key][field] for field in fields)
        ):
            raise ValueError(
                f"Zero-delay parity failed for {task}, s={key[0]}, seed={key[1]}"
            )


def job_cells(study, job, output):
    """Load an execution once, matching actual delay slots and paired seeds."""
    task, mode = job["task"], job["mode"]
    verification = job["phase"] == "verification"
    episodes = 2 if verification else study["episodes_per_cell"]
    read_run(
        output,
        task,
        mode=mode,
        policy_dir=study["policy_dir"],
        episodes=episodes,
        start_seed=study["start_seed"],
    )
    rows = read_episodes(output / "episodes.jsonl")
    check_trials(rows, task, mode)
    if verification:
        verify_parity(study, task, rows)
        return {}

    expected = {
        cell_key(
            task, cell["sampling_steps"], study_delay(cell["latency_ms"], mode)
        ): cell["id"]
        for cell in study["executions"]
        if cell["id"] in job["execution_ids"]
    }
    grouped = defaultdict(list)
    for row in rows:
        plan = study_delay(row["requested_latency_ms"], mode)
        key = cell_key(task, row["sampling_steps"], plan)
        if (
            key not in expected
            or row["effective_latency_ms"] != plan["effective_latency_ms"]
        ):
            raise ValueError(f"Unexpected delay or sampling steps for {job['id']}")
        grouped[expected[key]].append(row)
    for key, execution_id in expected.items():
        check_coverage(
            grouped[execution_id],
            [key[1]],
            start_seed=study["start_seed"],
            episodes=episodes,
        )
    return grouped


def summarize_cell(condition, rows):
    metrics = cell_metrics(rows)
    low, high = wilson(metrics["successes"], metrics["episodes"])
    return {**condition, **metrics, "ci95_low": low, "ci95_high": high}


def collect(directory, roles):
    """Join logical conditions to paired trials without reading held-out jobs at fit time."""
    study = json.loads((directory / "study.json").read_text())
    status = json.loads((directory / "status.json").read_text())
    sources = {}
    for task, source in study["baseline"].items():
        root = Path(source["episodes"]).parent
        rows = quality_rows(
            root,
            task,
            study["policy_dir"],
            episodes=study["episodes_per_cell"],
            start_seed=study["start_seed"],
        )
        for s in range(1, 6):
            sources[f"{task}/s{s}"] = [r for r in rows if r["sampling_steps"] == s]
    paths = [record["episodes"] for record in study["baseline"].values()]
    for job in study["jobs"]:
        if job["phase"] not in roles:
            continue
        record = status["jobs"].get(job["id"], {})
        if record.get("status") != "completed":
            raise ValueError(f"Required job is incomplete: {job['id']}")
        output = Path(record["output"])
        paths.append(str(output / "episodes.jsonl"))
        sources.update(job_cells(study, job, output))

    cells, paired = [], {}
    for condition in study["conditions"]:
        if condition["role"] in roles:
            rows = sorted(
                sources[condition["source"]["id"]], key=lambda row: row["env_seed"]
            )
            cells.append(summarize_cell(condition, rows))
            paired[condition["id"]] = rows
    return study, cells, paired, paths
