"""Run Kinetix dynamic policy evaluation with coarse or fine virtual-delay control."""

from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from robotics_bench.dynamic.kinetix.protocol import (  # noqa: E402
    DELAY_ALIASES,
    DELAY_MODES,
    LEVELS,
    delay_plan,
)
from robotics_bench.progress import Progress  # noqa: E402
from robotics_bench.case_run import append_json, run_context, write_json  # noqa: E402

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
        "--sampling-steps",
        "--flow-steps",
        default="5",
        help="Sampling steps per policy call (s), comma-separated",
    )
    delays = parser.add_mutually_exclusive_group()
    delays.add_argument(
        "--latencies-ms", help="Comma-separated virtual delays in ms (default: 0)"
    )
    delays.add_argument(
        "--latency-profile",
        type=Path,
        help="CSV with sampling_steps,latency_ms columns",
    )
    parser.add_argument(
        "--mapping",
        choices=(*DELAY_MODES, *DELAY_ALIASES),
        metavar="{coarse,fine}",
        default=DEFAULT_MAPPING,
        help="coarse: round delay to control steps; fine: sub-step actuator command blend (default)",
    )
    parser.add_argument(
        "--execute-horizon",
        type=int,
        default=4,
        help="Control intervals per policy call (n)",
    )
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument(
        "--seed", "--start-seed", type=int, default=0, help="Starting paired seed"
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--action-noise-std", type=float, default=0.1)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--validate-native", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _load_latency_profile(path: Path) -> dict[int, float]:
    profile = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            sampling_steps = int(row.get("sampling_steps") or row["flow_steps"])
            if sampling_steps in profile:
                raise ValueError(
                    "Provide a single hardware profile with one latency per sampling step"
                )
            profile[sampling_steps] = float(row["latency_ms"])
    return profile


def build_plan(args: argparse.Namespace) -> dict:
    output = args.output_dir.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output directory already exists: {output}")
    if not args.dry_run and args.gpu is None and not args.cpu:
        raise ValueError("Actual execution requires --gpu INDEX or --cpu")

    levels = list(LEVELS) if args.levels == "all" else args.levels.split(",")
    sampling_grid = [int(s) for s in args.sampling_steps.split(",")]
    policies = args.policy_dir.expanduser().resolve()
    if args.episodes < 1 or min(sampling_grid) < 1:
        raise ValueError("Require positive episodes and sampling steps")

    latency_profile_path = (
        args.latency_profile.expanduser().resolve() if args.latency_profile else None
    )
    profile = (
        _load_latency_profile(latency_profile_path) if latency_profile_path else {}
    )
    delays = (
        []
        if latency_profile_path
        else [float(value) for value in (args.latencies_ms or "0").split(",")]
    )

    if any(len(set(axis)) != len(axis) for axis in (levels, sampling_grid, delays)):
        raise ValueError(
            "Duplicate levels, sampling steps or delays would repeat paired trials"
        )
    source = ROOT / "src/robotics_bench/dynamic/kinetix"
    tasks: dict[str, dict] = {}
    cells: list[dict] = []
    for level in levels:
        level_path = source / "levels" / f"{level}.json"
        checkpoint = policies / f"worlds_l_{level}.pkl"
        payload = json.loads(level_path.read_text())
        env_params, static_params = payload["env_params"], payload["static_env_params"]
        budget = (
            int(env_params["max_timesteps"])
            if args.max_steps is None
            else args.max_steps
        )
        tasks[level] = {
            "level_path": str(level_path),
            "checkpoint": str(checkpoint),
            "max_steps": budget,
        }
        for sampling_steps in sampling_grid:
            for latency in (
                [profile[sampling_steps]] if latency_profile_path else delays
            ):
                cell_delay = delay_plan(
                    latency,
                    physics_dt=float(env_params["dt"]),
                    frame_skip=int(static_params["frame_skip"]),
                    execute_horizon=args.execute_horizon,
                    mapping=args.mapping,
                )
                cells.append(
                    {"task": level, "sampling_steps": sampling_steps, **cell_delay}
                )

    options = {
        "levels": levels,
        "sampling_steps": sampling_grid,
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


@contextmanager
def episode_video(output, path, control_dt):
    """Pad only the encoded image edges. Keep the simulator grid unchanged."""
    if path is None:
        yield None, {}
        return
    import imageio.v2 as imageio
    import numpy as np

    path.parent.mkdir(exist_ok=True)
    metadata = {"video_path": str(path.relative_to(output)), "video_frames": 0}
    with closing(
        imageio.get_writer(path, fps=1.0 / control_dt, macro_block_size=1)
    ) as writer:

        def capture(frame):
            height, width = frame.shape[:2]
            writer.append_data(
                np.pad(frame, ((0, height % 2), (0, width % 2), (0, 0)), mode="edge")
            )
            metadata["video_frames"] += 1

        yield capture, metadata


def load_task(manifest, task):
    from robotics_bench.dynamic.kinetix.environment import KinetixEnvironment
    from robotics_bench.dynamic.kinetix.policy import KinetixFlowPolicy
    from robotics_bench.dynamic.kinetix.validation import validate_native

    options, metadata = manifest["options"], manifest["tasks"][task]
    env = KinetixEnvironment(task, action_noise_std=options["action_noise_std"])
    env.reset(options["seed"])
    policy = KinetixFlowPolicy(
        metadata["checkpoint"],
        observation_dim=env.observation_dim,
        action_dim=env.action_dim,
    )
    metadata.update(
        model_config=asdict(policy.config),
        parameter_dtypes=policy.metadata["parameter_dtypes"],
    )
    if options["validate_native"]:
        metadata["native_validation"] = validate_native(env)
    write_json(Path(manifest["output_dir"]) / "case-manifest.json", manifest)
    return env, policy


def evaluate_trial(plan, env, policy, cell_index, seed, events):
    from robotics_bench.dynamic.kinetix.runner import run_episode

    options, cell = plan["options"], plan["cells"][cell_index]
    task = cell["task"]
    identity = {"cell_index": cell_index, "task": task, "seed": seed}

    def log_event(event):
        append_json(events, {**identity, **event})

    video = None
    if options["record_video"]:
        video = (
            Path(plan["output_dir"])
            / "videos"
            / f"cell-{cell_index:04d}_{task}_seed-{seed}.mp4"
        )
    with episode_video(plan["output_dir"], video, cell["control_dt_seconds"]) as (
        on_frame,
        metadata,
    ):
        row = run_episode(
            policy,
            env,
            seed=seed,
            sampling_steps=cell["sampling_steps"],
            latency_ms=cell["requested_latency_ms"],
            execute_horizon=options["execute_horizon"],
            mapping=options["mapping"],
            max_steps=plan["tasks"][task]["max_steps"],
            on_event=log_event,
            on_frame=on_frame,
        )
    return {**row, "task": task, "cell_index": cell_index, **metadata}


def execute(plan: dict) -> None:
    output = Path(plan["output_dir"])
    options = plan["options"]
    overrides = dict(
        JAX_PLATFORMS="cpu" if options["cpu"] else "cuda",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        WANDB_MODE="disabled",
        HF_HUB_OFFLINE="1",
        SDL_VIDEODRIVER="dummy",
        PYTHONDONTWRITEBYTECODE="1",
        IMAGEIO_FFMPEG_NO_PREVENT_SIGINT="1",
    )
    if plan["gpu"] is not None:
        overrides["CUDA_VISIBLE_DEVICES"] = str(plan["gpu"])

    from robotics_bench.dynamic.kinetix.results import write_summary

    rows = []
    loaded = {}
    with (
        run_context(plan, overrides) as manifest,
        (output / "episodes.jsonl").open("x") as ledger,
        (output / "requests.jsonl").open("x") as events,
        Progress("KINETIX", len(plan["cells"]) * options["episodes"]) as progress,
    ):
        manifest["completed_episodes"] = 0
        for cell_index, cell in enumerate(plan["cells"]):
            task = cell["task"]
            if task not in loaded:
                loaded[task] = load_task(manifest, task)
            env, policy = loaded[task]
            for seed in range(options["seed"], options["seed"] + options["episodes"]):
                progress.log(
                    f"Cell {cell_index + 1}/{len(plan['cells'])} {task} s={cell['sampling_steps']} "
                    f"delay_ms={cell['requested_latency_ms']:g} mapping={options['mapping']} seed={seed}"
                )
                row = evaluate_trial(plan, env, policy, cell_index, seed, events)
                append_json(ledger, row)
                rows.append(row)
                manifest["completed_episodes"] = len(rows)
                progress.update(len(rows), f"{task} s={cell['sampling_steps']}")
            write_summary(output, rows, complete=cell_index + 1 == len(plan["cells"]))
        print((output / "summary.md").read_text(), flush=True)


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
