"""Run Cosmos Policy on LIBERO (sync or paper_async)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from robotics_bench import summary as summaries  # noqa: E402
from robotics_bench.engines.cosmos import resolve_cosmos_assets  # noqa: E402
from robotics_bench.optimizations.entry import (  # noqa: E402
    add_arguments,
    configuration,
    from_dict,
)
from robotics_bench.protocols.case_run import (  # noqa: E402
    console_log,
    coverage_report,
    egl_index,
    evaluation_results,
    write_json,
)
from robotics_bench.protocols.paper_async import paper_async_contract  # noqa: E402
from robotics_bench.protocols.static_runner import run_episode  # noqa: E402
from robotics_bench.protocols.video_recorder import EpisodeVideoRecorder  # noqa: E402
from robotics_bench.simulators.libero import SUITE_STEP_LIMITS  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--cosmos-source", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Cosmos .pt checkpoint file or policy directory containing stats/embeddings",
    )
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path)
    parser.add_argument("--text-embeddings", type=Path)
    parser.add_argument(
        "--libero-config-dir", type=Path, default=Path.home() / ".libero"
    )
    add_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", help="Physical GPU index or UUID")
    parser.add_argument("--suite", choices=SUITE_STEP_LIMITS, default="libero_object")
    parser.add_argument("--task-ids", default="all", help="Comma-separated IDs or all")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument("--env-seed", type=int, default=0)
    parser.add_argument("--n-action-steps", type=int, default=16)
    parser.add_argument("--num-inference-steps", type=int, default=5)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--schedule", choices=("sync", "paper_async"))
    parser.add_argument("--overlap-actions", type=int, default=0)
    parser.add_argument("--model-config")
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-fps", type=float, default=30.0)
    parser.add_argument("--paper-action-time-ms", type=float, default=50.0)
    parser.add_argument("--paper-inference-time-ms", type=float)
    parser.add_argument("--paper-inference-time-source")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _parse_task_ids(value: str) -> list[int] | None:
    if value == "all":
        return None
    if not re.fullmatch(r"[0-9]+(?:\s*,\s*[0-9]+)*", value):
        raise ValueError("task_ids must be comma-separated IDs or all")
    ids = [int(item) for item in value.split(",")]
    if len(set(ids)) != len(ids) or any(task >= 10 for task in ids):
        raise ValueError("task_ids must be unique IDs in 0..9")
    return ids


def allocate_episodes(
    tasks: list[dict], count: int, selected_ids: list[int] | None = None
) -> list[dict]:
    """Distribute the episode budget across selected tasks without repeating states."""
    available = {task["id"]: task for task in tasks}
    ids = list(available) if selected_ids is None else list(selected_ids)
    if not ids or len(set(ids)) != len(ids) or any(k not in available for k in ids):
        raise ValueError("Task selection contains missing or duplicate task IDs")
    if count < 1:
        raise ValueError("episodes must be >= 1")
    capacities = {k: available[k]["initial_states"] for k in ids}
    if count > sum(capacities.values()):
        raise ValueError("Requested episodes exceed available selected initial states")
    allocation = dict.fromkeys(ids, 0)
    remaining = count
    while remaining:
        for key in ids:
            if remaining and allocation[key] < capacities[key]:
                allocation[key] += 1
                remaining -= 1
    return [
        {
            "task_id": key,
            "task": available[key]["name"],
            "description": available[key]["description"],
            "init_state_id": initial,
        }
        for key in ids
        for initial in range(allocation[key])
    ]


def build_plan(args: argparse.Namespace) -> dict:
    output = args.output_dir.expanduser()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output directory already exists: {output}")
    if not args.dry_run and args.gpu is None:
        raise ValueError("Actual execution requires --gpu")
    if args.episodes < 1 or args.num_inference_steps < 1:
        raise ValueError("episodes and num_inference_steps must be >= 1")
    if not 1 <= args.n_action_steps <= 16:
        raise ValueError("n_action_steps must be in 1..16")
    if args.overlap_actions < 0 or args.seed < 0 or args.env_seed < 0:
        raise ValueError("overlap_actions, seed, and env_seed must be >= 0")
    if not math.isfinite(args.video_fps) or args.video_fps <= 0:
        raise ValueError("video_fps must be finite and positive")

    max_steps = (
        args.max_steps if args.max_steps is not None else SUITE_STEP_LIMITS[args.suite]
    )
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")

    schedule = args.schedule or ("paper_async" if args.overlap_actions > 0 else "sync")
    cosmos_source = args.cosmos_source.expanduser().resolve()
    vae_checkpoint = args.vae_checkpoint.expanduser().resolve()
    libero_config_dir = args.libero_config_dir.expanduser().resolve()
    for flag, path in (
        ("--cosmos-source", cosmos_source),
        ("--vae-checkpoint", vae_checkpoint),
        ("--libero-config-dir", libero_config_dir),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing required path {flag}: {path}")
    checkpoint, dataset_stats, text_embeddings = resolve_cosmos_assets(
        args.checkpoint, args.dataset_stats, args.text_embeddings
    )
    resources = {
        "cosmos_source": str(cosmos_source),
        "checkpoint": str(checkpoint),
        "dataset_stats": str(dataset_stats),
        "text_embeddings": str(text_embeddings),
        "vae_checkpoint": str(vae_checkpoint),
        "libero_config_dir": str(libero_config_dir),
    }

    options = {
        "suite": args.suite,
        "task_ids": _parse_task_ids(args.task_ids),
        "episodes": args.episodes,
        "seed": args.seed,
        "env_seed": args.env_seed,
        "n_action_steps": args.n_action_steps,
        "num_inference_steps": args.num_inference_steps,
        "max_steps": max_steps,
        "action_horizon": 16,
        "settle_steps": 10,
        "delay_state_with_observation": True,
        "schedule": schedule,
        "overlap_actions": args.overlap_actions,
        "model_config": args.model_config,
        "model_runtime": args.model_runtime,
        "optimizations": configuration(args, model="cosmos").to_dict(),
        "record_video": args.record_video,
        "video_fps": args.video_fps,
        "paper_action_time_ms": args.paper_action_time_ms,
        "paper_inference_time_ms": args.paper_inference_time_ms,
        "paper_inference_time_source": args.paper_inference_time_source,
    }
    return {
        "case_id": "cosmos_libero",
        "output_dir": str(output.resolve()),
        "gpu": args.gpu,
        "resources": resources,
        "options": options,
        "paper_async": paper_async_contract(options),
    }


def _make_video_recorder(
    output: Path, max_episodes: int, fps: float
) -> EpisodeVideoRecorder:
    import imageio.v2 as imageio

    return EpisodeVideoRecorder(
        output,
        max_episodes,
        fps,
        lambda path, frames, fps: imageio.mimsave(path, frames, fps=fps),
    )


def _request_logger(requests_file, task: str, init_state_id: int, env_seed: int):
    def log(request: dict) -> None:
        requests_file.write(
            json.dumps(
                {
                    "task": task,
                    "init_state_id": init_state_id,
                    "env_seed": env_seed,
                    **request,
                }
            )
            + "\n"
        )
        requests_file.flush()

    return log


def execute(plan: dict, *, engine_type=None, suite_type=None) -> None:
    """Execute the case; injectable adapters allow CPU lifecycle verification."""
    if engine_type is None:
        from robotics_bench.engines.cosmos import CosmosEngine

        engine_type = CosmosEngine
    if suite_type is None:
        from robotics_bench.simulators.libero import LiberoSuite

        suite_type = LiberoSuite

    output = Path(plan["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    options, assets = plan["options"], plan["resources"]
    manifest = {
        **plan,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / "case-manifest.json", manifest)
    write_json(output / "paper-async.json", plan["paper_async"])

    env_overrides = {
        "CUDA_VISIBLE_DEVICES": plan["gpu"],
        "MUJOCO_GL": "egl",
        "LIBERO_CONFIG_PATH": assets["libero_config_dir"],
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "WANDB_MODE": "disabled",
        "TOKENIZERS_PARALLELISM": "false",
    }
    saved_env = {
        key: os.environ.get(key) for key in (*env_overrides, "MUJOCO_EGL_DEVICE_ID")
    }
    engine = simulator = active_task = None
    planned: list[dict] = []
    rows: list[dict] = []

    with console_log(output / "run.log"):
        try:
            env_overrides["MUJOCO_EGL_DEVICE_ID"] = egl_index(plan["gpu"])
            os.environ.update(env_overrides)

            suite = suite_type(options["suite"])
            planned = allocate_episodes(
                suite.tasks(), options["episodes"], options["task_ids"]
            )
            manifest["planned_episodes"] = planned
            write_json(output / "case-manifest.json", manifest)
            write_json(
                output / "coverage.json",
                coverage_report(planned, rows, options["max_steps"], "running"),
            )

            engine = engine_type(
                assets["cosmos_source"],
                assets["checkpoint"],
                assets["dataset_stats"],
                assets["text_embeddings"],
                assets["vae_checkpoint"],
                config_name=options["model_config"],
                num_inference_steps=options["num_inference_steps"],
                action_horizon=16,
            )
            engine.load(
                sorted({item["description"] for item in planned}),
                output / "checkpoint-load.json",
            )
            if "optimizations" in options:
                engine.configure_optimizations(
                    from_dict(options["optimizations"]),
                    runtime=options["model_runtime"],
                )
            manifest["engine"] = engine.metadata
            write_json(output / "case-manifest.json", manifest)

            video = (
                _make_video_recorder(output, len(planned), options["video_fps"])
                if options.get("record_video")
                else None
            )
            started = time.perf_counter()
            with (
                (output / "episodes.jsonl").open("x") as episode_file,
                (output / "requests.jsonl").open("x") as requests_file,
            ):
                for index, item in enumerate(planned):
                    if active_task != item["task_id"]:
                        if simulator is not None:
                            simulator.close()
                        simulator = suite.make_simulator(
                            item["task_id"],
                            env_seed=options["env_seed"],
                            settle_steps=10,
                        )
                        active_task = item["task_id"]
                    on_frame = (
                        video.start_single(item["task"], item["init_state_id"])
                        if video
                        else None
                    )
                    on_request = _request_logger(
                        requests_file,
                        item["task"],
                        item["init_state_id"],
                        options["env_seed"],
                    )
                    row = run_episode(
                        engine,
                        simulator,
                        task=item["task"],
                        init_state_id=item["init_state_id"],
                        env_seed=options["env_seed"],
                        sampling_seed=options["seed"],
                        max_steps=options["max_steps"],
                        n_action_steps=options["n_action_steps"],
                        schedule=options["schedule"],
                        overlap_actions=options["overlap_actions"],
                        on_frame=on_frame,
                        on_request=on_request,
                    )
                    row["task_id"] = item["task_id"]
                    row["control_dt_seconds"] = simulator.control_dt
                    episode_file.write(json.dumps(row, allow_nan=False) + "\n")
                    episode_file.flush()
                    rows.append(row)
                    if video:
                        video.finish([row])
                    write_json(
                        output / "coverage.json",
                        coverage_report(planned, rows, options["max_steps"], "running"),
                    )
                    print(
                        f"Episode {index + 1}/{len(planned)}: {row['task']} "
                        f"init={row['init_state_id']} success={row['success']} "
                        f"steps={row['primitive_steps']}",
                        flush=True,
                    )

            result = evaluation_results(rows)
            result["eval_s"] = time.perf_counter() - started
            if video:
                result["video_paths"] = video.paths
                result["video_metadata"] = video.records
            write_json(output / "eval_results.json", result)
            write_json(
                output / "coverage.json",
                coverage_report(planned, rows, options["max_steps"], "passed"),
            )
            report = summaries.write_run_summary(
                output, rows, max_steps=options["max_steps"]
            )
            print(summaries.markdown_report(report))
            manifest["status"] = "completed"
        except BaseException as exc:
            manifest["status"] = "failed"
            manifest["error"] = f"{type(exc).__name__}: {exc}"
            print(f"Run failed: {manifest['error']}", file=sys.stderr, flush=True)
            write_json(
                output / "failure.json",
                {"error": manifest["error"], "traceback": traceback.format_exc()},
            )
            write_json(
                output / "coverage.json",
                coverage_report(
                    planned, rows, options["max_steps"], "failed", manifest["error"]
                ),
            )
            raise
        finally:
            for resource in (simulator, engine):
                if resource is not None:
                    try:
                        resource.close()
                    except Exception as exc:
                        manifest.setdefault("cleanup_errors", []).append(str(exc))
            for key, value in saved_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
            write_json(output / "case-manifest.json", manifest)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args)
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    execute(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
