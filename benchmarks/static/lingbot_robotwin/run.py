"""Run LingBot-VA on RoboTwin (sync or paper_async) across two local environments."""

from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
for _path in (str(ROOT / "src"), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import lingbot_runner as protocol  # noqa: E402
from robotics_bench.static.lifecycle import static_run  # noqa: E402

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
        help="History offset n′ in accepted control commands (0..16)",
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

    schedule = args.schedule or ("paper_async" if args.overlap_actions > 0 else "sync")
    paper = protocol.schedule_metadata(schedule, args.overlap_actions)

    paths = {
        name: getattr(args, name).expanduser().resolve()
        for name in ("lingbot_source", "robotwin_source", "checkpoint")
    }
    # Keep venv python path without dereferencing symlinks to base interpreter.
    paths["model_python"] = args.model_python.expanduser().absolute()

    native_limit = _native_step_limit(paths["robotwin_source"], args.task)
    max_steps = native_limit if args.max_steps is None else args.max_steps
    if args.episodes < 1 or not 1 <= max_steps <= native_limit:
        raise ValueError(
            "Require positive episodes and a budget within the native step limit"
        )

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


@contextmanager
def model_worker(
    paths: dict[str, str], options: dict, output: Path, port: int, server_log
):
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
        "robotics_bench.static.engines.lingbot_server",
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
    try:
        deadline = time.monotonic() + options["startup_timeout"]
        while not (output / "server-ready.json").is_file():
            if worker.poll() is not None:
                raise RuntimeError("LingBot model worker exited. See server.log")
            if time.monotonic() > deadline:
                raise TimeoutError("LingBot model startup timed out")
            time.sleep(0.5)
        yield
    finally:
        if worker.poll() is None:
            try:
                os.killpg(worker.pid, signal.SIGTERM)
                worker.wait(timeout=20)
            except ProcessLookupError:
                worker.wait()
            except subprocess.TimeoutExpired:
                os.killpg(worker.pid, signal.SIGKILL)
                worker.wait()


def connect_engine(source, port):
    from robotics_bench.static.engines.lingbot import LingBotEngine

    for _ in range(50):
        try:
            return LingBotEngine(source, port)
        except ConnectionRefusedError:
            time.sleep(0.1)
    raise RuntimeError("LingBot WebSocket endpoint did not become ready")


def execute(plan):
    from robotics_bench.static.simulators.robotwin import RoboTwinSimulator

    options, paths = plan["options"], plan["resources"]
    output = Path(plan["output_dir"])
    port = _free_port()
    with (
        static_run(plan) as run,
        (output / "server.log").open("x") as server_log,
        model_worker(paths, options, output, port, server_log),
        closing(connect_engine(paths["lingbot_source"], port)) as engine,
        closing(
            RoboTwinSimulator(
                paths["robotwin_source"],
                options["task"],
                task_config=options["task_config"],
                output_dir=output,
                max_initialization_attempts=options["max_initialization_attempts"],
            )
        ) as simulator,
    ):
        run.start()
        next_seed = options["env_seed"]
        for index in range(options["episodes"]):
            observation = simulator.prepare(next_seed, index)
            seed = simulator.metadata["accepted_seed"]
            item = {"task": options["task"], "init_state_id": seed}
            run.planned.append(item)
            run.save_manifest()
            row = protocol.run_episode(
                engine,
                simulator,
                observation,
                max_steps=options["max_steps"],
                schedule=options["schedule"],
                overlap_actions=options["overlap_actions"],
                on_frame=run.frames(item),
                on_event=run.events(item),
            )
            run.record(
                {
                    **item,
                    **row,
                    "env_seed": seed,
                    "description": simulator.description,
                    "initial_observation_sha256": simulator.metadata[
                        "initial_observation_sha256"
                    ],
                }
            )
            next_seed = seed + 1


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
