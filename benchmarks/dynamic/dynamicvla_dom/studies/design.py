"""Resolve the paired DOM-CR scene, seed and latency grid."""

import argparse
import csv
from itertools import product
from pathlib import Path

from robotics_bench.case_run import utc_now
from robotics_bench.dynamic.dynamicvla_dom import runner


def scene_seeds(args, path):
    if args.seeds:
        if args.seed is not None or args.episodes is not None:
            raise ValueError("Choose --seeds or --seed with --episodes")
        seeds = args.seeds
    else:
        base = args.seed if args.seed is not None else runner.read(path).get("seed")
        if type(base) is not int:
            raise ValueError(f"Missing scene seed in {path}, supply --seed or --seeds")
        count = 5 if args.episodes is None else args.episodes
        seeds = list(range(base, base + count))
    if (
        not seeds
        or not 0 <= min(seeds) <= max(seeds) < 2**32
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Expected unique uint32 seeds and a positive episode count")
    return seeds


def condition(options):
    return options["hardware"], options["sampling_steps"], options["object_speed_scale"]


def settings(options):
    return {k: v for k, v in options.items() if k not in ("seed", "episodes")}


def session_plan(config, scene, output, seeds, grid):
    args = argparse.Namespace(**config)
    args.env_cfg = scene["env_cfg"]
    args.output_dir = output
    args.seed, args.episodes = seeds[0], len(seeds)
    if args.latency_profile:
        args.latency_profile = Path(args.latency_profile)
    return runner.build_sweep(args, grid)


def source_velocity(session):
    motion = session["conditions"][0]["object_motion"]
    return motion["source_lin_vel_mps"] if motion else None


def create_plan(args):
    paths = args.env_cfg or sorted(args.tests_dir.expanduser().glob("1-1_*.json"))
    if not paths or len({p.stem for p in paths} - {".", ".."}) != len(paths):
        raise ValueError("Expected at least one scene with unique task names")
    scenes = [
        dict(
            task=p.stem,
            env_cfg=str(p.expanduser().absolute()),
            seeds=scene_seeds(args, p.expanduser()),
        )
        for p in paths
    ]
    profiles = args.hardware
    if args.latency_profile and not profiles:
        with args.latency_profile.expanduser().open(newline="") as stream:
            profiles = list(
                dict.fromkeys(row["profile_id"] for row in csv.DictReader(stream))
            )
        if not profiles or not all(profiles):
            raise ValueError("Expected named profiles in --latency-profile")
    grid = list(
        product(profiles or [None], args.sampling_steps, args.object_speed_scale)
    )
    config = {
        k: v
        for k, v in vars(args).items()
        if k
        not in (
            "tests_dir",
            "env_cfg",
            "seed",
            "seeds",
            "episodes",
            "hardware",
            "sampling_steps",
            "object_speed_scale",
            "output_dir",
            "command",
            "dry_run",
        )
    }
    for key in (
        "model_python",
        "sim_python",
        "scene_dir",
        "object_dir",
        "franka_usd",
        "checkpoint",
        "latency_profile",
    ):
        if config[key] is not None:
            config[key] = str(Path(config[key]).expanduser().absolute())
    for scene in scenes:
        session = session_plan(config, scene, args.output_dir, scene["seeds"], grid)
        scene["source_lin_vel_mps"] = source_velocity(session)
    conditions = [settings(c["options"]) for c in session["conditions"]]
    return dict(
        case_id="dynamicvla_dom",
        created_at=utc_now(),
        config=config,
        scenes=scenes,
        conditions=conditions,
        expected_episodes=len(conditions) * sum(len(s["seeds"]) for s in scenes),
    )
