"""Run Cosmos Policy on RoboCasa (sync or paper_async)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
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
from robotics_bench.protocols import case_run as shared  # noqa: E402
from robotics_bench.protocols.paper_async import paper_async_contract  # noqa: E402
from robotics_bench.protocols.static_runner import run_episode  # noqa: E402
from robotics_bench.protocols.video_recorder import EpisodeVideoRecorder  # noqa: E402
from robotics_bench.simulators.robocasa import TASK_MAX_STEPS  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--cosmos-source", type=Path, required=True)
    parser.add_argument("--robocasa-source", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Cosmos .pt checkpoint file or policy directory containing stats/embeddings",
    )
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--controller-config", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path)
    parser.add_argument("--text-embeddings", type=Path)
    add_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", help="Physical GPU index or UUID")
    parser.add_argument("--task", choices=TASK_MAX_STEPS, default="TurnOffMicrowave")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--layout-id", type=int, default=1)
    parser.add_argument("--style-id", type=int, default=1)
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument("--env-seed", type=int, default=0)
    parser.add_argument("--n-action-steps", type=int, default=16)
    parser.add_argument("--num-inference-steps", type=int, default=5)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--schedule", choices=("sync", "paper_async"))
    parser.add_argument("--overlap-actions", type=int, default=0)
    parser.add_argument(
        "--reference-run",
        type=Path,
        help="Optional completed run directory for initial-state matching",
    )
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-fps", type=float, default=30.0)
    parser.add_argument("--paper-action-time-ms", type=float, default=50.0)
    parser.add_argument("--paper-inference-time-ms", type=float)
    parser.add_argument("--paper-inference-time-source")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def build_plan(args: argparse.Namespace) -> dict:
    output = args.output_dir.expanduser()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output directory already exists: {output}")
    if not args.dry_run and args.gpu is None:
        raise ValueError("Actual execution requires --gpu")
    if args.episodes < 1 or args.num_inference_steps < 1:
        raise ValueError("episodes and num_inference_steps must be >= 1")
    if not 1 <= args.n_action_steps <= 32:
        raise ValueError("n_action_steps must be in 1..32")
    if any(
        getattr(args, k) < 0
        for k in ("layout_id", "style_id", "seed", "env_seed", "overlap_actions")
    ):
        raise ValueError("layout_id, style_id, seeds, and overlap_actions must be >= 0")
    if not math.isfinite(args.video_fps) or args.video_fps <= 0:
        raise ValueError("video_fps must be finite and positive")

    max_steps = (
        args.max_steps if args.max_steps is not None else TASK_MAX_STEPS[args.task]
    )
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")

    cosmos_source = args.cosmos_source.expanduser().resolve()
    robocasa_source = args.robocasa_source.expanduser().resolve()
    vae_checkpoint = args.vae_checkpoint.expanduser().resolve()
    controller_config = args.controller_config.expanduser().resolve()
    for flag, path in (
        ("--cosmos-source", cosmos_source),
        ("--robocasa-source", robocasa_source),
        ("--vae-checkpoint", vae_checkpoint),
        ("--controller-config", controller_config),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing required path {flag}: {path}")
    checkpoint, dataset_stats, text_embeddings = resolve_cosmos_assets(
        args.checkpoint, args.dataset_stats, args.text_embeddings
    )
    resources = {
        "cosmos_source": str(cosmos_source),
        "robocasa_source": str(robocasa_source),
        "checkpoint": str(checkpoint),
        "dataset_stats": str(dataset_stats),
        "text_embeddings": str(text_embeddings),
        "vae_checkpoint": str(vae_checkpoint),
        "controller_config": str(controller_config),
    }

    reference = (
        args.reference_run.expanduser().resolve() if args.reference_run else None
    )
    if reference is not None and not (reference / "case-manifest.json").is_file():
        raise FileNotFoundError(f"Missing reference manifest: {reference}")

    schedule = args.schedule or ("paper_async" if args.overlap_actions > 0 else "sync")
    options = {
        "task": args.task,
        "episodes": args.episodes,
        "layout_id": args.layout_id,
        "style_id": args.style_id,
        "seed": args.seed,
        "env_seed": args.env_seed,
        "n_action_steps": args.n_action_steps,
        "num_inference_steps": args.num_inference_steps,
        "max_steps": max_steps,
        "action_horizon": 32,
        "settle_steps": 10,
        "delay_state_with_observation": True,
        "schedule": schedule,
        "overlap_actions": args.overlap_actions,
        "model_runtime": args.model_runtime,
        "optimizations": configuration(args, model="cosmos").to_dict(),
        "record_video": args.record_video,
        "video_fps": args.video_fps,
        "paper_action_time_ms": args.paper_action_time_ms,
        "paper_inference_time_ms": args.paper_inference_time_ms,
        "paper_inference_time_source": args.paper_inference_time_source,
    }
    return {
        "case_id": "cosmos_robocasa",
        "output_dir": str(output.resolve()),
        "gpu": args.gpu,
        "resources": resources,
        "options": options,
        "reference_run": str(reference) if reference else None,
        "paper_async": paper_async_contract(options),
    }


def check_reference(reference: str | Path, index: int, actual: dict) -> None:
    expected = json.loads(
        (
            Path(reference) / "initializations" / f"{index:06d}" / "episode.json"
        ).read_text()
    )
    keys = (
        "task",
        "init_state_id",
        "env_seed",
        "layout_id",
        "style_id",
        "description",
        "initial_state_sha256",
        "initial_xml_sha256",
        "initial_observation_sha256",
    )
    mismatch = [key for key in keys if expected.get(key) != actual.get(key)]
    if mismatch:
        raise RuntimeError(f"Episode initialization differs from reference: {mismatch}")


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


def _request_handler(
    requests_file,
    simulator,
    output: Path,
    reference_run: str | None,
    index: int,
    item: dict,
):
    def on_request(request: dict) -> None:
        if request["inference_index"] == 1:
            simulator.save_initialization(output / "initializations" / f"{index:06d}")
            if reference_run:
                check_reference(reference_run, index, simulator.episode_metadata)
        requests_file.write(json.dumps({**item, **request}) + "\n")
        requests_file.flush()

    return on_request


def execute(plan: dict) -> None:
    from robotics_bench.engines.cosmos import CosmosEngine
    from robotics_bench.simulators.robocasa import NativeRoboCasaSimulator

    output = Path(plan["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    opts, paths = plan["options"], plan["resources"]
    planned = [
        {
            "task": opts["task"],
            "init_state_id": i,
            "env_seed": opts["env_seed"] + i,
            "layout_id": opts["layout_id"],
            "style_id": opts["style_id"],
        }
        for i in range(opts["episodes"])
    ]
    manifest = {
        **plan,
        "planned_episodes": planned,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    shared.write_json(output / "case-manifest.json", manifest)
    shared.write_json(output / "paper-async.json", plan["paper_async"])

    env_overrides = {
        "CUDA_VISIBLE_DEVICES": plan["gpu"],
        "MUJOCO_GL": "egl",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "WANDB_MODE": "disabled",
        "TOKENIZERS_PARALLELISM": "false",
    }
    saved_env = {
        key: os.environ.get(key) for key in (*env_overrides, "MUJOCO_EGL_DEVICE_ID")
    }
    engine = simulator = None
    rows: list[dict] = []

    with shared.console_log(output / "run.log"):
        try:
            env_overrides["MUJOCO_EGL_DEVICE_ID"] = shared.egl_index(plan["gpu"])
            os.environ.update(env_overrides)
            shared.write_json(
                output / "coverage.json",
                shared.coverage_report(planned, rows, opts["max_steps"], "running"),
            )

            engine = CosmosEngine(
                paths["cosmos_source"],
                paths["checkpoint"],
                paths["dataset_stats"],
                paths["text_embeddings"],
                paths["vae_checkpoint"],
                suite="robocasa",
                action_horizon=32,
                num_inference_steps=opts["num_inference_steps"],
            )
            engine.load(None, output / "checkpoint-load.json")
            engine.configure_optimizations(
                from_dict(opts["optimizations"]), runtime=opts["model_runtime"]
            )
            manifest["engine"] = engine.metadata
            shared.write_json(output / "case-manifest.json", manifest)

            simulator = NativeRoboCasaSimulator(
                paths["robocasa_source"],
                paths["controller_config"],
                opts["task"],
                layout_id=opts["layout_id"],
                style_id=opts["style_id"],
            )
            video = (
                _make_video_recorder(output, opts["episodes"], opts["video_fps"])
                if opts["record_video"]
                else None
            )
            started = time.perf_counter()
            with (
                (output / "episodes.jsonl").open("x") as ledger,
                (output / "requests.jsonl").open("x") as requests_file,
            ):
                for index, item in enumerate(planned):
                    on_frame = (
                        video.start_single(item["task"], index) if video else None
                    )
                    on_request = _request_handler(
                        requests_file,
                        simulator,
                        output,
                        plan["reference_run"],
                        index,
                        item,
                    )
                    row = run_episode(
                        engine,
                        simulator,
                        task=item["task"],
                        init_state_id=index,
                        env_seed=item["env_seed"],
                        sampling_seed=opts["seed"],
                        max_steps=opts["max_steps"],
                        n_action_steps=opts["n_action_steps"],
                        schedule=opts["schedule"],
                        overlap_actions=opts["overlap_actions"],
                        on_frame=on_frame,
                        on_request=on_request,
                    )
                    row.update(
                        layout_id=opts["layout_id"],
                        style_id=opts["style_id"],
                        description=simulator.description,
                        control_dt_seconds=simulator.control_dt,
                        initial_state_sha256=simulator.episode_metadata[
                            "initial_state_sha256"
                        ],
                        initial_observation_sha256=simulator.episode_metadata[
                            "initial_observation_sha256"
                        ],
                    )
                    ledger.write(json.dumps(row, allow_nan=False) + "\n")
                    ledger.flush()
                    rows.append(row)
                    if video:
                        video.finish([row])
                    shared.write_json(
                        output / "coverage.json",
                        shared.coverage_report(
                            planned, rows, opts["max_steps"], "running"
                        ),
                    )
                    print(
                        f"Episode {index + 1}/{len(planned)}: {item['task']} "
                        f"success={row['success']} steps={row['primitive_steps']}",
                        flush=True,
                    )

            result = shared.evaluation_results(rows)
            result["eval_s"] = time.perf_counter() - started
            if video:
                result["video_paths"] = video.paths
                result["video_metadata"] = video.records
            shared.write_json(output / "eval_results.json", result)
            shared.write_json(
                output / "coverage.json",
                shared.coverage_report(planned, rows, opts["max_steps"], "passed"),
            )
            report = summaries.write_run_summary(
                output, rows, max_steps=opts["max_steps"]
            )
            print(summaries.markdown_report(report))
            manifest["status"] = "completed"
        except BaseException as exc:
            manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            shared.write_json(
                output / "failure.json",
                {"error": manifest["error"], "traceback": traceback.format_exc()},
            )
            shared.write_json(
                output / "coverage.json",
                shared.coverage_report(
                    planned, rows, opts["max_steps"], "failed", manifest["error"]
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
            shared.write_json(output / "case-manifest.json", manifest)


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
