"""Run LingBot-VA on RoboTwin (sync or paper_async) across two local environments."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from robotics_bench import summary as summaries  # noqa: E402
from robotics_bench.protocols import case_run as common  # noqa: E402
from robotics_bench.protocols import lingbot_runner as protocol  # noqa: E402
from robotics_bench.protocols.video_recorder import EpisodeVideoRecorder  # noqa: E402

RESOURCE_FLAGS = (
    "lingbot_source",
    "robotwin_source",
    "checkpoint",
    "model_python",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in RESOURCE_FLAGS:
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=Path,
            required=True,
        )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", help="Physical GPU index")
    parser.add_argument("--task", default="adjust_bottle")
    parser.add_argument(
        "--task-config", choices=("demo_clean", "demo_randomized"), default="demo_clean"
    )
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0, help="Model sampling seed")
    parser.add_argument(
        "--env-seed", type=int, default=10000, help="Starting RoboTwin episode seed"
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-initialization-attempts", type=int, default=32)
    parser.add_argument("--schedule", choices=("sync", "paper_async"))
    parser.add_argument(
        "--overlap-actions",
        type=int,
        default=0,
        help="n_prime in accepted control commands (0..16); sync requires 0",
    )
    parser.add_argument(
        "--cpu-offload",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-fps", type=float, default=15.0)
    parser.add_argument("--startup-timeout", type=int, default=600)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _native_step_limit(robotwin_source: Path, task: str) -> int:
    limit_file = robotwin_source / "task_config/_eval_step_limit.yml"
    limits = dict(
        re.findall(r"^([a-zA-Z0-9_]+):\s*(\d+)\s*$", limit_file.read_text(), re.M)
    )
    if task not in limits:
        raise ValueError(f"Task {task!r} has no step limit in {limit_file}")
    return int(limits[task])


def build_plan(args: argparse.Namespace) -> dict:
    output = args.output_dir.expanduser()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output directory already exists: {output}")
    if not args.dry_run and args.gpu is None:
        raise ValueError("Actual execution requires --gpu")
    if not args.task.isidentifier():
        raise ValueError("task must be a Python identifier")
    if any(
        getattr(args, k) < 1
        for k in ("episodes", "max_initialization_attempts", "startup_timeout")
    ):
        raise ValueError(
            "episodes, max_initialization_attempts, and startup_timeout must be >= 1"
        )
    if args.seed < 0 or args.env_seed < 0:
        raise ValueError("seed and env_seed must be >= 0")
    if not math.isfinite(args.video_fps) or args.video_fps <= 0:
        raise ValueError("video_fps must be finite and positive")

    schedule = args.schedule or ("paper_async" if args.overlap_actions > 0 else "sync")
    paper = protocol.paper_async_contract(schedule, args.overlap_actions)

    paths = {}
    for name in ("lingbot_source", "robotwin_source", "checkpoint"):
        path = getattr(args, name).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(
                f"Missing required path --{name.replace('_', '-')}: {path}"
            )
        paths[name] = path
    # Keep venv python path without dereferencing symlinks to base interpreter.
    model_python = args.model_python.expanduser().absolute()
    if not model_python.is_file() or not os.access(model_python, os.X_OK):
        raise ValueError(f"model_python is not executable: {model_python}")
    paths["model_python"] = model_python

    native_limit = _native_step_limit(paths["robotwin_source"], args.task)
    max_steps = native_limit if args.max_steps is None else args.max_steps
    if not 0 < max_steps <= native_limit:
        raise ValueError(f"max_steps must be in 1..{native_limit}")

    options = {
        "task": args.task,
        "task_config": args.task_config,
        "episodes": args.episodes,
        "seed": args.seed,
        "env_seed": args.env_seed,
        "max_steps": max_steps,
        "max_initialization_attempts": args.max_initialization_attempts,
        "schedule": schedule,
        "overlap_actions": args.overlap_actions,
        "cpu_offload": args.cpu_offload,
        "record_video": args.record_video,
        "video_fps": args.video_fps,
        "startup_timeout": args.startup_timeout,
        "frame_chunk_size": 2,
        "action_per_frame": 16,
        "keyframe_interval": 4,
    }
    return {
        "case_id": "lingbot_robotwin",
        "output_dir": str(output.resolve()),
        "gpu": args.gpu,
        "resources": {k: str(v) for k, v in paths.items()},
        "options": options,
        "paper_async": paper,
    }


def _free_port() -> int:
    with socket.socket() as connection:
        connection.bind(("127.0.0.1", 0))
        return connection.getsockname()[1]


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


def _event_logger(requests_file, task: str, seed: int):
    def on_event(event: dict) -> None:
        requests_file.write(
            json.dumps({"task": task, "init_state_id": seed, **event}) + "\n"
        )
        requests_file.flush()

    return on_event


def _start_model_worker(
    paths: dict[str, str], options: dict, output: Path, port: int, server_log
) -> subprocess.Popen:
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
    }
    command = [
        paths["model_python"],
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=1",
        f"--master_port={_free_port()}",
        "--module",
        "robotics_bench.engines.lingbot_server",
        "--source",
        paths["lingbot_source"],
        "--checkpoint",
        paths["checkpoint"],
        "--port",
        str(port),
        "--seed",
        str(options["seed"]),
        "--output-dir",
        str(output),
        "--cpu-offload" if options["cpu_offload"] else "--no-cpu-offload",
    ]
    print("Starting LingBot model worker; details: server.log", flush=True)
    worker = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=server_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    deadline = time.monotonic() + options["startup_timeout"]
    while not (output / "server-ready.json").is_file():
        if worker.poll() is not None:
            raise RuntimeError("LingBot model worker exited; see server.log")
        if time.monotonic() > deadline:
            raise TimeoutError("LingBot model startup timed out")
        time.sleep(0.5)
    return worker


def execute(plan: dict) -> None:
    from robotics_bench.engines.lingbot import LingBotEngine
    from robotics_bench.simulators.robotwin import RoboTwinSimulator

    output = Path(plan["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    options, paths = plan["options"], plan["resources"]
    manifest = {
        **plan,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    common.write_json(output / "case-manifest.json", manifest)
    common.write_json(output / "paper-async.json", plan["paper_async"])

    env_overrides = {
        "CUDA_VISIBLE_DEVICES": plan["gpu"],
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "WANDB_MODE": "disabled",
    }
    saved_env = {key: os.environ.get(key) for key in env_overrides}
    rows: list[dict] = []
    planned: list[dict] = []
    worker = engine = simulator = None

    with (
        common.console_log(output / "run.log"),
        (output / "server.log").open("x") as server_log,
    ):
        try:
            os.environ.update(env_overrides)
            port = _free_port()
            worker = _start_model_worker(paths, options, output, port, server_log)

            for _ in range(50):
                try:
                    engine = LingBotEngine(paths["lingbot_source"], port)
                    break
                except ConnectionRefusedError:
                    time.sleep(0.1)
            if engine is None:
                raise RuntimeError("LingBot WebSocket endpoint did not become ready")

            simulator = RoboTwinSimulator(
                paths["robotwin_source"],
                options["task"],
                task_config=options["task_config"],
                output_dir=output,
                max_initialization_attempts=options["max_initialization_attempts"],
            )
            video = (
                _make_video_recorder(output, options["episodes"], options["video_fps"])
                if options["record_video"]
                else None
            )
            next_seed = options["env_seed"]
            started = time.perf_counter()
            with (
                (output / "episodes.jsonl").open("x") as ledger,
                (output / "requests.jsonl").open("x") as requests_file,
            ):
                for index in range(options["episodes"]):
                    observation = simulator.prepare(next_seed, index)
                    seed = simulator.metadata["accepted_seed"]
                    planned.append({"task": options["task"], "init_state_id": seed})
                    manifest["planned_episodes"] = planned
                    common.write_json(output / "case-manifest.json", manifest)
                    on_frame = (
                        video.start_single(options["task"], seed) if video else None
                    )
                    on_event = _event_logger(requests_file, options["task"], seed)
                    row = protocol.run_episode(
                        engine,
                        simulator,
                        observation,
                        max_steps=options["max_steps"],
                        schedule=options["schedule"],
                        overlap_actions=options["overlap_actions"],
                        on_frame=on_frame,
                        on_event=on_event,
                    )
                    row.update(
                        task=options["task"],
                        init_state_id=seed,
                        env_seed=seed,
                        description=simulator.description,
                        initial_observation_sha256=simulator.metadata[
                            "initial_observation_sha256"
                        ],
                    )
                    ledger.write(json.dumps(row, allow_nan=False) + "\n")
                    ledger.flush()
                    rows.append(row)
                    if video:
                        video.finish([row])
                    next_seed = seed + 1
                    common.write_json(
                        output / "coverage.json",
                        common.coverage_report(
                            planned, rows, options["max_steps"], "running"
                        ),
                    )
                    print(
                        f"Episode {index + 1}/{options['episodes']}: seed={seed} "
                        f"success={row['success']} commands={row['primitive_steps']}",
                        flush=True,
                    )

            results = common.evaluation_results(rows)
            results["eval_s"] = time.perf_counter() - started
            if video:
                results["video_paths"] = video.paths
                results["video_metadata"] = video.records
            common.write_json(output / "eval_results.json", results)
            common.write_json(
                output / "coverage.json",
                common.coverage_report(planned, rows, options["max_steps"], "passed"),
            )
            report = summaries.write_run_summary(
                output, rows, max_steps=options["max_steps"]
            )
            print(summaries.markdown_report(report))
            manifest["status"] = "completed"
        except BaseException as exc:
            manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            common.write_json(
                output / "failure.json",
                {"error": manifest["error"], "traceback": traceback.format_exc()},
            )
            common.write_json(
                output / "coverage.json",
                common.coverage_report(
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
            if worker is not None and worker.poll() is None:
                try:
                    os.killpg(worker.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    worker.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(worker.pid, signal.SIGKILL)
                    worker.wait()
            for key, value in saved_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
            common.write_json(output / "case-manifest.json", manifest)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    execute(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
