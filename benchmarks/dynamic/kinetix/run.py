"""Run Kinetix dynamic policy evaluation with coarse or fine virtual-delay control."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from robotics_bench.kinetix.protocol import (  # noqa: E402
    DELAY_ALIASES,
    DELAY_MODES,
    LEVELS,
    delay_plan,
)
from robotics_bench.protocols.case_run import console_log, write_json  # noqa: E402

# Dynamic delay control protocol switch (--mapping):
#   coarse : round latency to whole control periods (33.33 ms); pure native step_env, no blend.
#   fine   : keep continuous latency on the native 1/60 s grid; blend processed actuator commands.
DEFAULT_MAPPING = "fine"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=int, help="Physical GPU index")
    device.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--levels", default="car_launch", help="Comma-separated level names, or all"
    )
    parser.add_argument(
        "--flow-steps", default="5", help="Comma-separated flow-sampler step counts"
    )
    delays = parser.add_mutually_exclusive_group()
    delays.add_argument(
        "--latencies-ms", help="Comma-separated virtual delays in ms (default: 0)"
    )
    delays.add_argument(
        "--latency-profile",
        type=Path,
        help="CSV with flow_steps,latency_ms columns",
    )
    parser.add_argument(
        "--mapping",
        choices=(*DELAY_MODES, *DELAY_ALIASES),
        metavar="{coarse,fine}",
        default=DEFAULT_MAPPING,
        help="coarse: round delay to control steps; fine: sub-step actuator command blend (default)",
    )
    parser.add_argument("--execute-horizon", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0, help="Starting paired seed")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--action-noise-std", type=float, default=0.1)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--validate-native", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _load_latency_profile(path: Path, flows: list[int]) -> dict[int, float]:
    profile: dict[int, float] = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            flow, latency = int(row["flow_steps"]), float(row["latency_ms"])
            if flow in profile:
                raise ValueError(f"Duplicate flow_steps in latency profile: {flow}")
            profile[flow] = latency
    missing = [flow for flow in flows if flow not in profile]
    if missing:
        raise ValueError(f"Latency profile is missing flow_steps: {missing}")
    return profile


def build_plan(args: argparse.Namespace) -> dict:
    if not args.dry_run and sys.version_info < (3, 11):
        raise ValueError("Kinetix execution requires Python 3.11 or newer")
    output = args.output_dir.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output directory already exists: {output}")
    if args.gpu is not None and args.gpu < 0:
        raise ValueError("gpu must be >= 0")
    if not args.dry_run and args.gpu is None and not args.cpu:
        raise ValueError("Actual execution requires --gpu INDEX or --cpu")

    levels = list(LEVELS) if args.levels == "all" else args.levels.split(",")
    if (
        not levels
        or len(set(levels)) != len(levels)
        or any(lv not in LEVELS for lv in levels)
    ):
        raise ValueError("Select distinct supported level names or all")
    flows = [int(n) for n in args.flow_steps.split(",")]
    if not flows or min(flows) < 1 or len(set(flows)) != len(flows):
        raise ValueError("flow_steps must be distinct positive integers")
    if args.episodes < 1 or not 0 <= args.seed < args.seed + args.episodes <= 2**32:
        raise ValueError("seed/episodes must form a nonempty uint32 range")
    if not math.isfinite(args.action_noise_std) or args.action_noise_std < 0:
        raise ValueError("action_noise_std must be finite and >= 0")

    policies = args.policy_dir.expanduser().resolve()
    if not policies.is_dir():
        raise FileNotFoundError(f"Missing policy directory: {policies}")

    profile: dict[int, float] = {}
    delays: list[float] = []
    latency_profile_path = None
    if args.latency_profile:
        latency_profile_path = args.latency_profile.expanduser().resolve()
        profile = _load_latency_profile(latency_profile_path, flows)
    else:
        delays = [float(n) for n in (args.latencies_ms or "0").split(",")]
        if len(set(delays)) != len(delays):
            raise ValueError("latencies_ms values must be distinct")

    source = ROOT / "src/robotics_bench/kinetix"
    tasks: dict[str, dict] = {}
    cells: list[dict] = []
    for level in levels:
        level_path = source / "levels" / f"{level}.json"
        checkpoint = policies / f"worlds_l_{level}.pkl"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
        payload = json.loads(level_path.read_text())
        env_params, static_params = payload["env_params"], payload["static_env_params"]
        budget = (
            int(env_params["max_timesteps"])
            if args.max_steps is None
            else args.max_steps
        )
        if not 0 < budget <= int(env_params["max_timesteps"]):
            raise ValueError("max_steps must be within native task budget")
        tasks[level] = {
            "level_path": str(level_path),
            "checkpoint": str(checkpoint),
            "max_steps": budget,
        }
        for flow in flows:
            for latency in [profile[flow]] if args.latency_profile else delays:
                cell_delay = delay_plan(
                    latency,
                    physics_dt=float(env_params["dt"]),
                    frame_skip=int(static_params["frame_skip"]),
                    execute_horizon=args.execute_horizon,
                    mapping=args.mapping,
                )
                cells.append({"task": level, "flow_steps": flow, **cell_delay})

    options = {
        "levels": levels,
        "flow_steps": flows,
        "mapping": args.mapping,
        "execute_horizon": args.execute_horizon,
        "episodes": args.episodes,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "action_noise_std": args.action_noise_std,
        "record_video": args.record_video,
        "validate_native": args.validate_native,
        "cpu": args.cpu,
    }
    resources = {"policy_dir": str(policies)}
    if latency_profile_path is not None:
        resources["latency_profile"] = str(latency_profile_path)
    return {
        "case_id": "kinetix_rtc",
        "output_dir": str(output),
        "gpu": args.gpu,
        "resources": resources,
        "options": options,
        "tasks": tasks,
        "cells": cells,
    }


def _open_video_writer(video_path: Path, control_dt: float):
    import imageio.v2 as imageio

    video_path.parent.mkdir(exist_ok=True)
    return imageio.get_writer(video_path, fps=1.0 / control_dt, macro_block_size=1)


def _event_logger(events_file, cell_index: int, task: str, seed: int):
    def on_event(event: dict) -> None:
        events_file.write(
            json.dumps(
                {"cell_index": cell_index, "task": task, "seed": seed, **event},
                allow_nan=False,
            )
            + "\n"
        )
        events_file.flush()

    return on_event


def execute(plan: dict) -> None:
    output = Path(plan["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    options = plan["options"]
    manifest = {
        **plan,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / "case-manifest.json", manifest)

    os.environ.update(
        JAX_PLATFORMS="cpu" if options["cpu"] else "cuda",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        WANDB_MODE="disabled",
        HF_HUB_OFFLINE="1",
        SDL_VIDEODRIVER="dummy",
        PYTHONDONTWRITEBYTECODE="1",
        IMAGEIO_FFMPEG_NO_PREVENT_SIGINT="1",
    )
    if plan["gpu"] is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(plan["gpu"])

    rows: list[dict] = []
    with console_log(output / "run.log"):
        try:
            import jax
            import numpy as np
            from robotics_bench.kinetix.environment import KinetixEnvironment
            from robotics_bench.kinetix.policy import KinetixFlowPolicy
            from robotics_bench.kinetix.results import write_summary
            from robotics_bench.kinetix.runner import run_episode

            if not options["cpu"] and not all(
                d.platform == "gpu" for d in jax.devices()
            ):
                raise RuntimeError(
                    "Requested GPU execution but JAX did not select a GPU"
                )

            loaded: dict[str, tuple] = {}
            with (
                (output / "episodes.jsonl").open("x") as ledger,
                (output / "requests.jsonl").open("x") as events_file,
            ):
                for cell_index, cell in enumerate(plan["cells"]):
                    task = cell["task"]
                    if task not in loaded:
                        print(f"Loading Kinetix level and policy: {task}", flush=True)
                        env = KinetixEnvironment(
                            task, action_noise_std=options["action_noise_std"]
                        )
                        env.reset(options["seed"])
                        policy = KinetixFlowPolicy(
                            plan["tasks"][task]["checkpoint"],
                            observation_dim=env.observation_dim,
                            action_dim=env.action_dim,
                        )
                        loaded[task] = (env, policy)
                        manifest["tasks"][task]["model_config"] = asdict(policy.config)
                        if options["validate_native"]:
                            from robotics_bench.kinetix.validation import (
                                validate_native,
                            )

                            manifest["tasks"][task]["native_validation"] = (
                                validate_native(env)
                            )
                        write_json(output / "case-manifest.json", manifest)

                    env, policy = loaded[task]
                    for seed in range(
                        options["seed"], options["seed"] + options["episodes"]
                    ):
                        print(
                            f"Cell {cell_index + 1}/{len(plan['cells'])}: "
                            f"task={task} flow_steps={cell['flow_steps']} "
                            f"delay_ms={cell['requested_latency_ms']:g} "
                            f"mapping={options['mapping']} seed={seed}",
                            flush=True,
                        )
                        video = None
                        video_path = None
                        frame_count = 0
                        if options["record_video"]:
                            video_path = (
                                output
                                / "videos"
                                / f"cell-{cell_index:04d}_{task}_seed-{seed}.mp4"
                            )
                            video = _open_video_writer(
                                video_path, cell["control_dt_seconds"]
                            )

                        def on_frame(frame):
                            nonlocal frame_count
                            h, w = frame.shape[:2]
                            padded = np.pad(
                                frame, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge"
                            )
                            video.append_data(padded)
                            frame_count += 1

                        on_event = _event_logger(events_file, cell_index, task, seed)
                        try:
                            row = run_episode(
                                policy,
                                env,
                                seed=seed,
                                flow_steps=cell["flow_steps"],
                                latency_ms=cell["requested_latency_ms"],
                                execute_horizon=options["execute_horizon"],
                                mapping=options["mapping"],
                                max_steps=plan["tasks"][task]["max_steps"],
                                on_event=on_event,
                                on_frame=on_frame if video else None,
                            )
                        finally:
                            if video is not None:
                                video.close()
                        row.update(task=task, cell_index=cell_index)
                        if video_path is not None:
                            row.update(
                                video_path=str(video_path.relative_to(output)),
                                video_frames=frame_count,
                            )
                        ledger.write(json.dumps(row, allow_nan=False) + "\n")
                        ledger.flush()
                        rows.append(row)
                        write_summary(output, rows, complete=False)
                        print(
                            f"Episode completed: success={row['success']} "
                            f"controls={row['primitive_steps']} "
                            f"reason={row['termination_reason']}",
                            flush=True,
                        )

            write_summary(output, rows, complete=True)
            manifest["status"] = "completed"
            print((output / "summary.md").read_text(), flush=True)
        except BaseException as exc:
            manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            write_json(
                output / "failure.json",
                {"error": manifest["error"], "traceback": traceback.format_exc()},
            )
            raise
        finally:
            manifest["completed_episodes"] = len(rows)
            manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
            write_json(output / "case-manifest.json", manifest)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(plan, indent=2, allow_nan=False))
        return 0
    execute(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
