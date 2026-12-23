"""Single-environment, native hold-last-control DOM server.

Isaac imports are deferred until SimulationApp is running. Upstream scene, IK,
camera and termination helpers live in ``native`` with their original license.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

from robotics_bench.dynamic import dynamicvla_dom
from robotics_bench.case_run import utc_now, write_json
from .native.camera_io import step_without_render
from .protocol import ChunkQueue, conditions, scale_object_speed


NATIVE_DT = 0.04
INITIAL_ACTION = [0.465906, 0.0, 0.382970, 0.008583, 0.921765, 0.020404, 0.387116, 1.0]


def select_action(
    messages, episode_id, current_index, previous_index=-1, *, with_metadata=False
):
    """Select latest valid same-episode target, rejecting stale cross-reset traffic."""
    import numpy as np

    selected = None
    metadata = {}
    rejected = 0
    for message in messages:
        if not isinstance(message, dict) or "action" not in message:
            rejected += 1
            continue
        index = message.get("observation_index")
        if (
            type(message.get("episode_id")) is not int
            or message["episode_id"] != episode_id
            or type(index) is not int
            or not previous_index <= index <= current_index
        ):
            rejected += 1
            continue
        # Multiple streamed actions may legitimately share an observation index.
        try:
            action = np.asarray(message["action"], dtype=np.float32)
        except (ValueError, TypeError):
            rejected += 1
            continue
        if action.shape != (1, 8) or not np.isfinite(action).all():
            rejected += 1
            continue
        if np.linalg.norm(action[0, 3:7]) < 1e-8:
            rejected += 1
            continue
        selected = action
        metadata = {
            key: message[key]
            for key in (
                "chunk_id",
                "action_index",
                "action_index_in_chunk",
                "chunk_observation_index",
            )
            if key in message
        }
        previous_index = index
    result = (selected, previous_index, rejected)
    return (*result, metadata) if with_metadata else result


def dependency_versions():
    """Record installed package metadata without triggering simulator imports."""
    import importlib.metadata
    import platform

    versions = {"python": platform.python_version()}
    for label, packages in {
        "isaaclab": ("isaaclab",),
        "isaacsim": ("isaacsim", "isaacsim-app"),
        "torch": ("torch",),
    }.items():
        versions[label] = None
        for package in packages:
            try:
                versions[label] = importlib.metadata.version(package)
                break
            except importlib.metadata.PackageNotFoundError:
                pass
    return versions


def termination_reason(success, active_terms):
    """Separate the actual time budget from native truncated failure terms.

    DOM marks dropped objects as Isaac time_out=True too; the manager's aggregate
    time_outs therefore does not identify an exhausted episode budget.
    """
    if success:
        return "success"
    return "timeout" if "time_out" in active_terms else "native_failure"


def terminal_ack(message, episode_id):
    return (
        isinstance(message, dict)
        and message.get("ack") is True
        and type(message.get("episode_id")) is int
        and message["episode_id"] == episode_id
    )


def _drain(socket):
    import zmq

    messages = []
    while True:
        try:
            messages.append(socket.recv_pyobj(flags=zmq.NOBLOCK))
        except zmq.Again:
            return messages


def wait_for_ack(obs_socket, act_socket, terminal, timeout, app, *, reliable=False):
    """Republish terminal until its episode-specific ACK; never reset on timeout."""
    deadline = time.monotonic() + timeout
    sent = False
    while app.is_running() and time.monotonic() < deadline:
        if not reliable or not sent:
            obs_socket.send_pyobj(terminal)
            sent = True
        if any(terminal_ack(m, terminal["episode_id"]) for m in _drain(act_socket)):
            return
        time.sleep(0.05)
    raise TimeoutError(f"Terminal ACK missing for episode {terminal['episode_id']}")


def virtual_exchange(obs_socket, act_socket, queue, observation, timeout):
    """One reliable request/reply per control step, including history-only frames."""
    step = observation["index"]
    observation["predict"] = queue.virtual_request(step)
    obs_socket.send_pyobj(observation)
    if not act_socket.poll(int(timeout * 1000)):
        raise TimeoutError("Virtual DOM inference timed out")
    reply = act_socket.recv_pyobj()
    if (reply["episode_id"], reply["observation_index"]) != (queue.episode_id, step):
        raise RuntimeError("Virtual DOM reply does not match the current observation")
    if observation["predict"]:
        queue.schedule(reply, step)


def sample_observation(
    native,
    instruction,
    episode_id,
    seed,
    steps,
    dt_scale=1.0,
    policy_cameras=None,
    *,
    read_cameras=True,
):
    from robotics_bench.dynamic.dynamicvla_dom.native import simulation

    step_dt = float(native.step_dt)
    cameras = (
        simulation.get_camera_views(native.scene.sensors, ["rgb"])
        if read_cameras
        else {}
    )
    state = simulation.get_curr_state(
        ee_state=native.scene["ee_frame"].data,
        object_state=native.scene["object"].data,
        env_origins=native.scene["robot"].data.root_pos_w,
        robot_quat=native.scene["robot"].data.root_quat_w,
        device=native.device,
    )
    observation = {
        "task": instruction,
        "episode_id": episode_id,
        "trial_seed": seed,
        "index": steps,
        "step_dt_s": step_dt,
        "dt_scale": dt_scale,
        "sim_time_s": steps * step_dt,
        "wall_time_s": time.perf_counter(),
        "observation.state": {
            "end_effector": {
                k: v.cpu().numpy() for k, v in state["end_effector"].items()
            }
        },
        **{
            f"observation.images.{k}": v["rgb"]
            for k, v in cameras.items()
            if policy_cameras is None or k in policy_cameras
        },
    }
    return observation, cameras


def warmup_pipeline(
    env,
    obs_socket,
    act_socket,
    instruction,
    seed,
    *,
    virtual,
    timeout,
    policy_cameras=None,
):
    """Complete one disposable sensor-to-actuator pass before starting the clock."""
    import torch

    native = env.unwrapped
    observation, _ = sample_observation(
        native, instruction, -1, seed, 0, policy_cameras=policy_cameras
    )
    deadline = time.monotonic() + timeout
    obs_socket.send_pyobj(observation)
    while not act_socket.poll(500):
        if time.monotonic() >= deadline:
            raise TimeoutError("No action returned for DOM warmup")
        if not virtual:
            # PUB/SUB may drop the first frame while the subscription connects.
            obs_socket.send_pyobj(observation)
    reply = act_socket.recv_pyobj()
    if "chunk" in reply:
        queue = ChunkQueue(-1, native.step_dt, streaming=True)
        queue.receive(reply, 0)
        action, _ = queue.take(0)
    else:
        action, _, _ = select_action([reply], -1, 0)
    if action is None:
        raise RuntimeError("Missing DOM warmup action")
    env.step(torch.from_numpy(action).to(native.device))
    if torch.device(native.device).type == "cuda":
        torch.cuda.synchronize(native.device)


def run_episode(
    env,
    obs_socket,
    act_socket,
    app,
    episode_id,
    instruction,
    seed,
    record,
    *,
    streaming=False,
    virtual_ms=None,
    step_timeout=600,
    policy_cameras=None,
    render_offsets=None,
):
    import torch
    from robotics_bench.dynamic.dynamicvla_dom.native.configs.termination_cfg import (
        get_done_term,
    )

    native = env.unwrapped
    term_manager = native.termination_manager
    done_term = get_done_term(term_manager.active_terms)
    if done_term is None:
        raise ValueError("DOM configuration has no supported success termination")
    step_dt = float(native.step_dt)
    physics_dt = float(native.physics_dt)
    if not math.isclose(physics_dt, NATIVE_DT) or native.cfg.decimation != 1:
        raise ValueError(
            "Initial DOM adapter requires native 0.04 s physics and decimation=1"
        )
    virtual = virtual_ms is not None
    if render_offsets is not None:
        if not virtual or streaming or record:
            raise ValueError(
                "On-demand rendering requires virtual sequential control without video"
            )
        if native.cfg.sim.render_interval != 1:
            raise ValueError(
                "On-demand rendering requires the native render interval of 1"
            )
    queue = ChunkQueue(
        episode_id,
        step_dt,
        streaming=streaming,
        virtual_ms=virtual_ms,
        render_offsets=render_offsets,
    )
    last_action = torch.tensor([INITIAL_ACTION], device=native.device)
    frames, path = [], []
    steps = accepted = held = rejected = 0
    previous_index = -1
    last_metadata = {}
    applied_chunk_ids = []
    step_time = None
    started = time.perf_counter()
    trace = []
    read_cameras = True
    while app.is_running():
        tick = time.perf_counter()
        dt_scale = (
            1.0 if virtual or step_time is None else max(1.0, step_time / step_dt)
        )
        observation, cameras = sample_observation(
            native,
            instruction,
            episode_id,
            seed,
            steps,
            dt_scale,
            policy_cameras,
            read_cameras=read_cameras,
        )
        if record:
            frames.append(cameras)
        path.append(observation["observation.state"]["end_effector"]["pos"].tolist())
        if virtual:
            virtual_exchange(obs_socket, act_socket, queue, observation, step_timeout)
        else:
            obs_socket.send_pyobj(observation)
            messages = _drain(act_socket)
            if streaming:
                for packet in messages:
                    if not queue.receive(packet, steps):
                        rejected += 1
            else:
                action, previous_index, invalid, metadata = select_action(
                    messages, episode_id, steps, previous_index, with_metadata=True
                )
                rejected += invalid
        if streaming or virtual:
            action, metadata = queue.take(steps)
            if action is not None:
                previous_index = metadata["chunk_observation_index"]
        if action is None:
            held += 1
        else:
            last_action = torch.from_numpy(action).to(native.device)
            last_metadata = metadata
            accepted += 1
        applied_wall = time.perf_counter()
        source = last_metadata.get("chunk_observation_index")
        age_sim_ms = age_wall_ms = None
        if source is not None:
            sampled_wall = (
                observation["wall_time_s"]
                if source == steps
                else trace[source]["sample_wall_s"]
            )
            age_sim_ms = (steps - source) * step_dt * 1000
            age_wall_ms = (applied_wall - sampled_wall) * 1000
        trace.append(
            {
                "control_index": steps,
                "sim_time_s": steps * step_dt,
                "wall_time_s": applied_wall,
                "sample_wall_s": observation["wall_time_s"],
                "camera_sampled": bool(cameras),
                "action_age_sim_ms": age_sim_ms,
                "action_age_wall_ms": age_wall_ms,
                "held": action is None,
                "observation_index": previous_index if previous_index >= 0 else None,
                "action": last_action.cpu().numpy().tolist(),
                **last_metadata,
            }
        )
        # Rendering in step k supplies the camera data for observation k + 1.
        read_cameras = queue.camera_due(steps + 1)
        if read_cameras:
            env.step(last_action)
        else:
            step_without_render(env, last_action)
        # Count only the selected target actually handed to a successful env.step;
        # superseded queue messages and repeated hold steps add no new chunk.
        chunk_id = last_metadata.get("chunk_id")
        if chunk_id is not None and chunk_id not in applied_chunk_ids:
            applied_chunk_ids.append(chunk_id)
        steps += 1
        step_time = time.perf_counter() - tick
        if not virtual and step_time < step_dt:
            time.sleep(step_dt - step_time)
        success = bool(term_manager.get_term(done_term).all())
        if success or bool(term_manager.dones.all()):
            # The runner distinguishes a starved policy from missing generation
            # evidence after the client has drained any in-flight call at reset.
            termination_terms = [
                name
                for name in term_manager.active_terms
                if bool(term_manager.get_term(name).all())
            ]
            reason = termination_reason(success, termination_terms)
            return (
                {
                    "episode_id": episode_id,
                    "init_state_id": episode_id,
                    "env_seed": seed,
                    "success": success,
                    "primitive_steps": steps,
                    "camera_samples": sum(row["camera_sampled"] for row in trace),
                    "max_primitive_steps": int(native.max_episode_length),
                    "termination_reason": reason,
                    "termination_terms": termination_terms,
                    "actions_accepted": accepted,
                    "policy_starved": accepted == 0,
                    "expired_chunks": sum(
                        event["kind"] == "chunk_expired" for event in queue.arrivals
                    ),
                    "expired_actions": sum(
                        event["expired_actions"] for event in queue.arrivals
                    ),
                    "virtual_latency_ms": virtual_ms,
                    "applied_chunk_ids": applied_chunk_ids,
                    "applied_chunks": len(applied_chunk_ids),
                    "held_control_steps": held,
                    "actions_rejected": rejected,
                    "sim_duration_s": steps * step_dt,
                    "wall_duration_s": time.perf_counter() - started,
                    "physics_dt_s": physics_dt,
                    "control_dt_s": step_dt,
                    "instruction": instruction,
                    "ee_path": path,
                },
                frames,
                trace,
                queue.arrivals,
            )
    raise RuntimeError("Isaac application closed before episode termination")


def run(args, app):
    import zmq
    from robotics_bench.dynamic.dynamicvla_dom.native.environment import get_test_env

    output = Path(args.output_dir)
    source = json.loads(Path(args.env_cfg).read_text())
    if args.policy_cameras:
        from .native.camera_io import configure_rgb

        configure_rgb(source["scene"], args.policy_cameras, args.record_video)
    source["seed"] = args.seed
    config, _ = scale_object_speed(source, args.object_speed_scale)
    virtual = args.virtual_latency_ms is not None
    if not config["scene"]["robot"]["spawn"]["usd_path"].endswith(
        "panda_instanceable.usd"
    ):
        raise ValueError("Initial DOM adapter supports only Franka scenes")
    env = None
    context = zmq.Context()
    obs_socket = context.socket(zmq.PUSH if virtual else zmq.PUB)
    if virtual:
        obs_socket.setsockopt(zmq.SNDTIMEO, int(args.step_timeout * 1000))
    act_socket = context.socket(zmq.PULL)
    obs_socket.setsockopt(zmq.LINGER, 0)
    act_socket.setsockopt(zmq.LINGER, 0)
    completed = 0
    active_manifest = None
    try:
        obs_socket.bind(f"tcp://{args.host}:{args.img_port}")
        act_socket.bind(f"tcp://{args.host}:{args.act_port}")
        write_json(
            output / "ready.json",
            {"pid": os.getpid(), "img_port": args.img_port, "act_port": args.act_port},
        )

        def wait_for_model():
            if not act_socket.poll(int(args.connection_timeout * 1000)):
                raise TimeoutError(
                    "No model client handshake before connection timeout"
                )
            if "vla" not in act_socket.recv_pyobj():
                raise RuntimeError("Expected model client handshake")

        setup_started = time.perf_counter()
        if not args.parallel_start:
            wait_for_model()
        scene_started = time.perf_counter()
        env = get_test_env(
            config,
            1,
            args.scene_dir,
            args.object_dir,
            args.physics_time_step,
            args.tolerance,
            args.device,
            args.disable_fabric,
            args.path_tracing,
        )
        scene_ready = time.perf_counter()
        if args.parallel_start:
            wait_for_model()
        setup = {
            "policy_cameras": args.policy_cameras,
            "render_offsets": args.render_offsets,
            "scene_setup_s": scene_ready - scene_started,
            "model_wait_s": (scene_started - setup_started)
            + (time.perf_counter() - scene_ready),
            "ground_usd": env.unwrapped.cfg.scene.ground.spawn.usd_path,
            "physics_dt_s": float(env.unwrapped.physics_dt),
            "control_dt_s": float(env.unwrapped.step_dt),
            "decimation": env.unwrapped.cfg.decimation,
            "episode_length_s": config["episode_length_s"],
            "camera_update_periods_s": {
                k: float(s.cfg.update_period)
                for k, s in env.unwrapped.scene.sensors.items()
                if type(s).__name__ == "Camera"
            },
            "franka_usd": args.franka_usd,
            "control_protocol": "indexed_streaming" if args.streaming else "sequential",
            "clock_domain": "virtual" if virtual else "realtime",
            "video_fps": 24,
            "dependency_versions": dependency_versions(),
        }
        # Record the live RTX settings after Isaac Lab applies its preset.
        if getattr(args, "rendering_mode", None):
            settings = env.unwrapped.sim.carb_settings
            setup["rendering_mode"] = settings.get("/isaaclab/rendering/rendering_mode")
            setup["rtx_settings"] = {
                key: settings.get("/rtx/" + key)
                for key in (
                    "post/dlss/execMode",
                    "directLighting/sampledLighting/enabled",
                    "reflections/denoiser/enabled",
                )
            }
        for case in conditions(args):
            started = utc_now()
            config, motion = scale_object_speed(source, case.object_speed_scale)
            if args.sweep and motion:
                set_reset_velocity(env.unwrapped, motion["configured_lin_vel_mps"])
            folder = Path(case.output_dir)
            if args.sweep:
                active_manifest = folder / "case-manifest.json"
                case.manifest.update(started_at=started, status="running")
                write_json(active_manifest, case.manifest)
            write_json(
                folder / "effective-config.json",
                dict(
                    **setup,
                    input_config=config,
                    object_motion=motion,
                    object_speed_scale=case.object_speed_scale,
                    virtual_latency_ms=case.virtual_latency_ms,
                ),
            )
            trials = run_episodes(
                case, app, env, obs_socket, act_socket, config, motion
            )
            for count, _ in enumerate(trials, start=1):
                completed += 1
                # run_episodes yields only after both ledgers are flushed and ACKed.
                write_json(
                    output / "server-status.json",
                    {"status": "running", "completed_episodes": completed},
                )
                if args.sweep and count < case.episodes:
                    case.manifest["completed_episodes"] = count
                    write_json(active_manifest, case.manifest)
            if args.sweep:
                from .runner import summarize

                summarize(folder, case.episodes)
                case.manifest.update(
                    finished_at=utc_now(),
                    status="completed",
                    completed_episodes=case.episodes,
                )
                write_json(active_manifest, case.manifest)
                active_manifest = None
        write_json(
            output / "server-status.json",
            {"status": "completed", "completed_episodes": completed},
        )
    except BaseException as error:
        if active_manifest:
            case.manifest.update(
                finished_at=utc_now(), status="failed", error=str(error)
            )
            write_json(active_manifest, case.manifest)
        write_json(
            output / "server-status.json",
            {
                "status": "failed",
                "completed_episodes": completed,
                "error": f"{type(error).__name__}: {error}",
            },
        )
        raise
    finally:
        if env is not None:
            env.close()
        obs_socket.close()
        act_socket.close()
        context.term()


def set_reset_velocity(native, velocity):
    """Isaac Lab's reset event reads the rigid object's default root state."""
    state = native.scene["object"].data.default_root_state
    state[:, 7:10] = state.new_tensor(velocity)


def run_episodes(args, app, env, obs_socket, act_socket, config, object_motion):
    from robotics_bench.models.dynamicvla.streaming import seed_rng
    from robotics_bench.dynamic.dynamicvla_dom.native.instruction_generator import (
        InstructionGenerator,
    )
    from robotics_bench.dynamic.dynamicvla_dom.native import simulation

    output = Path(args.output_dir)
    virtual = args.virtual_latency_ms is not None

    def reset_trial(seed):
        seed_rng(seed)
        instruction = InstructionGenerator.generate_instruction(config["instruction"])
        env.reset(seed=seed)
        # Refresh RTX sensors before sampling a reused scene, without a physics step.
        if (
            args.sweep or args.render_offsets is not None
        ) and not env.unwrapped.cfg.rerender_on_reset:
            env.unwrapped.sim.render()
        return instruction

    warmup_started = time.perf_counter()
    warmup_pipeline(
        env,
        obs_socket,
        act_socket,
        reset_trial(args.seed),
        args.seed,
        virtual=virtual,
        timeout=args.connection_timeout,
        policy_cameras=args.policy_cameras,
    )
    warmup_s = time.perf_counter() - warmup_started
    for episode_id in range(args.episodes):
        # Preserve upstream manager reinitialization before the next explicit reset.
        manager = env.unwrapped.termination_manager
        manager.__init__(manager.cfg, env.unwrapped)
        seed = args.seed + episode_id
        instruction = reset_trial(seed)
        reset_velocity = (
            env.unwrapped.scene["object"].data.root_lin_vel_w[0].detach().cpu().tolist()
        )
        result, frames, trace, arrivals = run_episode(
            env,
            obs_socket,
            act_socket,
            app,
            episode_id,
            instruction,
            seed,
            args.record_video,
            streaming=args.streaming,
            virtual_ms=args.virtual_latency_ms,
            step_timeout=args.step_timeout,
            policy_cameras=args.policy_cameras,
            render_offsets=args.render_offsets,
        )
        result.update(
            warmup_s=warmup_s if episode_id == 0 else 0.0,
            object_speed_scale=args.object_speed_scale,
            object_motion={
                **(object_motion or {}),
                "reset_lin_vel_mps": reset_velocity,
            },
        )
        result["task"] = Path(args.env_cfg).stem
        result["video_path"] = None
        name = f"episode-{episode_id:06d}"
        if frames:
            views = {}
            for frame in frames:
                for camera, values in frame.items():
                    for sensor, image in values.items():
                        views.setdefault(f"{camera}_{sensor}", []).append(
                            image.squeeze(0)
                        )
            video = output / f"{name}.mp4"
            simulation.dump_video(simulation.get_frames(views, state_keys=[]), video)
            result["video_path"] = str(video)
            result["video_frames"] = len(frames)
        with (output / f"{name}-controls.jsonl").open("w") as stream:
            for row in trace:
                stream.write(json.dumps(row) + "\n")
        with (output / "episodes.jsonl").open("a") as stream:
            stream.write(json.dumps(result) + "\n")
            stream.flush()
        terminal = {
            "episode_id": episode_id,
            "success": result["success"],
            "arrivals": arrivals,
        }
        wait_for_ack(
            obs_socket,
            act_socket,
            terminal,
            args.ack_timeout,
            app,
            reliable=virtual,
        )
        yield result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("scene-dir", "object-dir", "env-cfg", "output-dir", "franka-usd"):
        result.add_argument(f"--{name}", required=True)
    result.add_argument("--streaming", action="store_true")
    result.add_argument("--policy-cameras", nargs="+")
    result.add_argument("--render-offsets", type=int, nargs="+")
    result.add_argument("--sweep", action="store_true")
    result.add_argument("--parallel-start", action="store_true")
    result.add_argument("--object-speed-scale", type=float, default=1.0)
    result.add_argument("--virtual-latency-ms", type=float)
    result.add_argument("--step-timeout", type=float, default=600)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--episodes", type=int, default=1)
    result.add_argument("--host", default="127.0.0.1")
    result.add_argument("--img-port", type=int, default=3186)
    result.add_argument("--act-port", type=int, default=3188)
    result.add_argument(
        "--physics-time-step", type=float, choices=[NATIVE_DT], default=NATIVE_DT
    )
    result.add_argument("--tolerance", type=float, default=0.07)
    result.add_argument("--disable-fabric", action="store_true")
    result.add_argument("--path-tracing", action="store_true")
    result.add_argument("--record-video", action="store_true")
    result.add_argument("--connection-timeout", type=float, default=600)
    result.add_argument("--ack-timeout", type=float, default=120)
    return result


def main(argv=None):
    argument_parser = parser()
    # Standard help remains available on CPU without importing Isaac.
    if argv is None:
        argv = sys.argv[1:]
    if "--help" in argv or "-h" in argv:
        argument_parser.add_argument("--device", default="cuda:0")
        argument_parser.add_argument("--headless", action="store_true")
        argument_parser.add_argument("--enable_cameras", action="store_true")
        argument_parser.parse_args(argv)
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(argument_parser)
    args = argument_parser.parse_args(argv)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "episodes.jsonl").exists():
        argument_parser.error("Output directory already contains episode records")
    if args.episodes < 1 or args.connection_timeout <= 0 or args.ack_timeout <= 0:
        argument_parser.error("Episode count and timeouts must be positive")
    if not Path(args.franka_usd).is_file():
        argument_parser.error(f"Missing --franka-usd file: {args.franka_usd}")
    dynamicvla_dom.FRANKA_USD_PATH = str(Path(args.franka_usd).resolve())
    if not args.enable_cameras:
        argument_parser.error("DOM policy observations require --enable_cameras")
    launcher = None
    try:
        launcher = AppLauncher(args)
        run(args, launcher.app)
    except BaseException as error:
        if not (output / "server-status.json").exists():
            write_json(
                output / "server-status.json",
                {
                    "status": "failed",
                    "completed_episodes": 0,
                    "error": f"{type(error).__name__}: {error}",
                },
            )
        raise
    finally:
        if launcher is not None:
            launcher.app.close()


if __name__ == "__main__":
    main()
