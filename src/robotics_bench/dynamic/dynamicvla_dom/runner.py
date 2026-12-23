"""Offline, two-process launcher for the native single-environment DOM case."""

import argparse
from copy import copy
from datetime import datetime, timezone
from itertools import product
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from robotics_bench.case_run import write_json
from robotics_bench.progress import follow
from .protocol import observation_offsets, profile_latency, scale_object_speed
from .results import lines as lines, read, summarize


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_run_arguments(p)
    p.add_argument("--env-cfg", required=True)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--hardware", "--profile-id", help="Select profile_id from a multi-platform CSV"
    )
    return p


def add_run_arguments(p):
    """Arguments shared by single-scene runs and multi-scene study plans."""
    for name in (
        "model-python",
        "sim-python",
        "checkpoint",
        "scene-dir",
        "object-dir",
        "franka-usd",
    ):
        p.add_argument("--" + name, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--sampling-steps",
        "--num-steps",
        nargs="+",
        type=int,
        help="One or more sampling step counts. Multiple values reuse the session.",
    )
    p.add_argument(
        "--object-speed-scale",
        nargs="+",
        type=float,
        default=[1.0],
        help="One or more initial velocity multipliers, crossed with sampling steps",
    )
    timing = p.add_mutually_exclusive_group()
    timing.add_argument(
        "--extra-delay-ms", type=float, help="Add wall time after CPU action readiness"
    )
    timing.add_argument(
        "--target-latency-ms", type=float, help="Minimum wall time per generation"
    )
    timing.add_argument(
        "--virtual-latency-ms",
        "--latency-ms",
        type=float,
        help="Replay fixed policy latency in simulation time",
    )
    timing.add_argument(
        "--latency-profile",
        type=Path,
        help="Virtual replay CSV: profile_id,sampling_steps,latency_ms",
    )
    p.add_argument(
        "--episode-seed-mode",
        action="store_true",
        help="Pair model sampling with each simulator trial seed",
    )
    p.add_argument(
        "--measure-inference",
        action="store_true",
        help="Synchronize and time model generation separately",
    )
    p.add_argument("--rotation", choices=("euler", "rotvec", "quat"), default="euler")
    p.add_argument(
        "--streaming", action="store_true", help="Enable native DynamicVLA streaming"
    )
    p.add_argument(
        "--parallel-start",
        action="store_true",
        help="Build the scene while the policy loads",
    )
    p.add_argument(
        "--rendering-mode",
        choices=("balanced", "performance"),
        help="Isaac Lab rendering preset (default: balanced)",
    )
    p.add_argument(
        "--on-demand-render",
        action="store_true",
        help="Render only the required virtual sequential observations (incompatible with --record-video)",
    )
    p.add_argument(
        "--rgb-only",
        action="store_true",
        help="Use RGB sensors and transmit only policy cameras",
    )
    p.add_argument(
        "--fast-cache",
        action="store_true",
        help="Skip image preparation on sequential cache hits",
    )
    p.add_argument("--model-gpu", default="0")
    p.add_argument("--sim-gpu", default="1")
    p.add_argument("--img-port", type=int, default=3186)
    p.add_argument("--act-port", type=int, default=3188)
    p.add_argument(
        "--record-video",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save an MP4 for each episode (default: off)",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=600,
        help="Worker startup/no-message timeout in seconds",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate local paths and print commands; no GPU or output writes",
    )


def build_plan(args):
    steps = args.sampling_steps or [None]
    speeds = args.object_speed_scale
    if len(steps) == len(speeds) == 1:
        return _condition_plan(args, steps[0], speeds[0])
    return build_sweep(args, product([args.hardware], steps, speeds))


def build_sweep(args, grid):
    """Share one worker pair across a scene's selected conditions."""
    args = copy(args)
    args.episode_seed_mode = True
    conditions = []
    profiles = {}
    for hardware, n, speed in grid:
        args.hardware = hardware
        plan = _condition_plan(args, n, speed)
        options = plan["options"]
        name = f"s{options['sampling_steps']}-v{speed * 100:g}"
        profile = profiles.setdefault(hardware, len(profiles))
        if profile:
            name = f"h{profile}-{name}"
        if not conditions:
            launch = plan
        conditions.append(
            dict(name=name, options=options, object_motion=plan["object_motion"])
        )
    if len({c["name"] for c in conditions}) != len(conditions):
        raise ValueError("Duplicate sweep conditions")
    for command in launch["commands"].values():
        command.append("--sweep")
    del launch["options"], launch["object_motion"]
    return dict(**launch, conditions=conditions)


def _condition_plan(args, steps, speed):
    paths = {
        key: str(Path(getattr(args, key)).expanduser().absolute())
        for key in (
            "model_python",
            "sim_python",
            "checkpoint",
            "scene_dir",
            "object_dir",
            "env_cfg",
            "franka_usd",
        )
    }
    if args.img_port == args.act_port:
        raise ValueError("Use two different ports")
    config = read(Path(paths["checkpoint"]) / "config.json")
    if args.streaming and config.get("chunk_size") != config.get("n_action_steps"):
        raise ValueError("Native streaming requires chunk_size == n_action_steps")
    sampling_steps = steps if steps is not None else config.get("num_steps", 10)
    if sampling_steps < 1 or args.episodes < 1:
        raise ValueError("Require positive sampling steps and episodes")
    _, motion = scale_object_speed(read(paths["env_cfg"]), speed)
    hardware = args.hardware
    virtual_ms = args.virtual_latency_ms
    if args.latency_profile:
        profile = args.latency_profile.expanduser().resolve()
        paths["latency_profile"] = str(profile)
        hardware, virtual_ms = profile_latency(profile, hardware, sampling_steps)
    elif hardware:
        raise ValueError("--hardware requires --latency-profile")
    delay_mode, delay_ms = "measured", 0.0
    for mode, value in (
        ("additive", args.extra_delay_ms),
        ("target_total", args.target_latency_ms),
        ("virtual", virtual_ms),
    ):
        if value is not None:
            if not math.isfinite(value) or value < 0:
                raise ValueError("Latency must be finite and nonnegative")
            delay_mode, delay_ms = mode, value

    output = args.output_dir.expanduser().absolute()
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}")
    common = [
        "--host",
        "127.0.0.1",
        "--img-port",
        str(args.img_port),
        "--act-port",
        str(args.act_port),
        "--output-dir",
        str(output),
    ]
    launcher = [paths["sim_python"]]
    if Path(paths["sim_python"]).name == "isaaclab.sh":
        launcher.append("-p")
    server = [
        *launcher,
        "-m",
        "robotics_bench.dynamic.dynamicvla_dom.server",
        *common,
        "--scene-dir",
        paths["scene_dir"],
        "--object-dir",
        paths["object_dir"],
        "--env-cfg",
        paths["env_cfg"],
        "--franka-usd",
        paths["franka_usd"],
        "--seed",
        str(args.seed),
        "--episodes",
        str(args.episodes),
        "--device",
        "cuda:0",
        "--headless",
        "--enable_cameras",
    ]
    server.extend(["--object-speed-scale", str(speed)])
    if args.rendering_mode:
        server.extend(["--rendering_mode", args.rendering_mode])
    if args.streaming:
        server.append("--streaming")
    if delay_mode == "virtual":
        server.extend(
            ["--virtual-latency-ms", str(delay_ms), "--step-timeout", str(args.timeout)]
        )
    if args.on_demand_render:
        if delay_mode != "virtual" or args.streaming or args.record_video:
            raise ValueError(
                "--on-demand-render requires virtual sequential control and --no-record-video"
            )
        server.extend(["--render-offsets", *map(str, observation_offsets(config))])
    if args.rgb_only:
        cameras = [
            key.removeprefix("observation.images.")
            for key in config["input_features"]
            if key.startswith("observation.images.")
        ]
        if not cameras:
            raise ValueError("No policy cameras in checkpoint")
        server.extend(["--policy-cameras", *cameras])
    if args.parallel_start:
        server.append("--parallel-start")
    if args.record_video:
        server.append("--record-video")
    client = [
        paths["model_python"],
        "-m",
        "robotics_bench.dynamic.dynamicvla_dom.client",
        *common,
        "--checkpoint",
        paths["checkpoint"],
        "--device",
        "cuda:0",
        "--seed",
        str(args.seed),
        "--episodes",
        str(args.episodes),
        "--timeout",
        str(args.timeout),
        "--rotation",
        args.rotation,
    ]
    if args.streaming:
        client.append("--streaming")
    client.extend(["--num-steps", str(sampling_steps)])
    if delay_mode == "virtual":
        client.append("--virtual")
    elif delay_mode == "target_total":
        client.extend(["--target-latency-ms", str(delay_ms)])
    elif delay_mode == "additive":
        client.extend(["--extra-delay-ms", str(delay_ms)])
    if args.fast_cache:
        if args.streaming or delay_mode == "virtual":
            raise ValueError("--fast-cache requires realtime sequential control")
        client.append("--fast-cache")
    if args.episode_seed_mode:
        client.append("--episode-seed-mode")
    if args.measure_inference:
        client.append("--measure-inference")
    source = Path(__file__).resolve().parents[3]
    env = {
        "PYTHONPATH": str(source),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
    }
    options = dict(
        mode=("virtual" if delay_mode == "virtual" else "native")
        + ("-streaming" if args.streaming else "-non-streaming"),
        episodes=args.episodes,
        seed=args.seed,
        rotation=args.rotation,
        sampling_steps=sampling_steps,
        object_speed_scale=speed,
        delay_mode=delay_mode,
        latency_ms=delay_ms,
        hardware=hardware,
        episode_seed_mode=args.episode_seed_mode,
        measure_inference=args.measure_inference,
        n_action_steps=config["n_action_steps"],
        action_horizon=config["chunk_size"],
        n_obs_steps=config["n_obs_steps"],
        record_video=args.record_video,
        rendering_mode=args.rendering_mode or "balanced",
        on_demand_render=args.on_demand_render,
        parallel_start=args.parallel_start,
        rgb_only=args.rgb_only,
        fast_cache=args.fast_cache,
        model_gpu=args.model_gpu,
        sim_gpu=args.sim_gpu,
    )
    return dict(
        case_id="dynamicvla_dom",
        object_motion=motion,
        status="planned",
        options=options,
        resources=paths,
        output_dir=str(output),
        commands=dict(server=server, client=client),
        environments=dict(
            client={**env, "CUDA_VISIBLE_DEVICES": args.model_gpu},
            server={**env, "CUDA_VISIBLE_DEVICES": args.sim_gpu},
        ),
    )


def stop(process):
    # The owned process group may outlive its leader (streaming worker/manager).
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def execute(plan):
    output = Path(plan["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        **plan,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    sweep = "conditions" in plan
    manifest_path = output / ("sweep-manifest.json" if sweep else "case-manifest.json")
    if sweep:
        for cell in plan["conditions"]:
            (output / cell["name"]).mkdir()
    write_json(manifest_path, manifest)
    processes = {}
    streams = []
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def terminate(signum, frame):
        raise KeyboardInterrupt("Launcher received SIGTERM")

    signal.signal(signal.SIGTERM, terminate)
    try:
        for role in ("server", "client"):
            stream = (output / f"{role}.log").open("x")
            streams.append(stream)
            env = {**os.environ, **plan["environments"][role]}
            if role == "server" and Path(plan["resources"]["sim_python"]).name in (
                "isaaclab.sh",
                "python.sh",
            ):
                for key in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "PYTHONHOME"):
                    env.pop(key, None)
            processes[role] = subprocess.Popen(
                plan["commands"][role],
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        pending = dict(processes)
        while pending:
            for role, process in list(pending.items()):
                code = process.poll()
                if code is None:
                    continue
                if code != 0:
                    raise RuntimeError(
                        f"{role} exited with {code}; see {output / (role + '.log')}"
                    )
                status = read(output / f"{role}-status.json")
                if status["status"] != "completed":
                    raise RuntimeError(
                        f"{role} did not complete: {status.get('error')}"
                    )
                del pending[role]
            if pending:
                time.sleep(0.5)
        if not sweep:
            summarize(output, plan["options"]["episodes"])
        manifest["status"] = "completed"
    except BaseException as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        for process in processes.values():
            stop(process)
        for stream in streams:
            stream.close()
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)
        signal.signal(signal.SIGTERM, previous_sigterm)


def confirmed_count(plan):
    """Count only episodes acknowledged by both workers in this session."""
    try:
        return read(Path(plan["output_dir"]) / "server-status.json")[
            "completed_episodes"
        ]
    except FileNotFoundError:
        return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        plan = build_plan(args)
        if args.dry_run:
            print(json.dumps(plan, indent=2))
        else:
            total = sum(
                cell["options"]["episodes"] for cell in plan.get("conditions", [plan])
            )
            with follow("DynamicVLA DOM", total, lambda: confirmed_count(plan)):
                execute(plan)
            print(f"Completed: {plan['output_dir']}")
        return 0
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
