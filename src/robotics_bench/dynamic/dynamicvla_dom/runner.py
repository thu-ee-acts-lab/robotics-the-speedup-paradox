"""Offline, two-process launcher for the native single-environment DOM case."""

import argparse
from collections import defaultdict
from copy import copy
from datetime import datetime, timezone
from itertools import product
import json
import math
import os
from pathlib import Path
import signal
from statistics import fmean
import subprocess
import sys
import time

from robotics_bench.case_run import write_json
from robotics_bench.statistics import summarize_episodes
from .protocol import observation_offsets, profile_latency, scale_object_speed


def read(path):
    return json.loads(Path(path).read_text())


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
        help="Render only the required virtual sequential observations (requires --no-record-video)",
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
        "--record-video", action=argparse.BooleanOptionalAction, default=True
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
    budgets = {row["task"]: row["max_primitive_steps"] for row in episodes}
    if any(row["max_primitive_steps"] != budgets[row["task"]] for row in episodes):
        raise ValueError("Per-task episode budgets differ")
    stats = summarize_episodes(episodes, task_max_steps=budgets)["overall"]
    successful = [row for row in episodes if row["success"]]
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
        "mean_chunks_success": sum(row["chunk_count"] for row in successful)
        / len(successful)
        if successful
        else None,
        "generated_chunks": sum(row["chunk_count"] for row in episodes),
        "mean_applied_chunks_success": sum(row["applied_chunks"] for row in successful)
        / len(successful)
        if successful and all("applied_chunks" in row for row in successful)
        else None,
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


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        plan = build_plan(args)
        if args.dry_run:
            print(json.dumps(plan, indent=2))
        else:
            execute(plan)
            print(f"Completed: {plan['output_dir']}")
        return 0
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
