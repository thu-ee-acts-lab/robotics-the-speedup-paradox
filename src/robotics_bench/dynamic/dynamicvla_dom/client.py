"""Native DynamicVLA client with episode-safe transport and generation evidence."""

import argparse
import json
from pathlib import Path
import time
import traceback

from robotics_bench.case_run import write_json
from .observations import save_observations


def save_episode(output, episode, initial, window, ledgers):
    """No serialization or filesystem writes while the simulator is stepping."""
    snapshots = output / "observations"
    save_observations(snapshots / f"{episode:06d}.npz", [initial])
    if window:
        save_observations(snapshots / f"{episode:06d}-window.npz", window)
    for stream, rows in ledgers:
        stream.writelines(json.dumps(row, allow_nan=False) + "\n" for row in rows)
        stream.flush()
        rows.clear()


def run(args):
    import numpy as np
    import zmq

    from robotics_bench.dynamic.dynamicvla_dom.engine import DynamicVLAEngine

    output = args.output_dir
    engine = DynamicVLAEngine(
        args.checkpoint,
        streaming=args.streaming,
        device=args.device,
        num_steps=args.num_steps,
        rotation=args.rotation,
        seed=args.seed,
        virtual=args.virtual,
        extra_delay_ms=args.extra_delay_ms,
        target_latency_ms=args.target_latency_ms,
        measure_inference=args.measure_inference,
        episode_seed_mode=args.episode_seed_mode,
    )
    context = zmq.Context()
    obs = context.socket(zmq.PULL if args.virtual else zmq.SUB)
    if not args.virtual:
        obs.setsockopt_string(zmq.SUBSCRIBE, "")
    obs.setsockopt(zmq.RCVHWM, 32)
    obs.connect(f"tcp://{args.host}:{args.img_port}")
    actions = context.socket(zmq.PUSH)
    actions.setsockopt(zmq.LINGER, 1000)
    actions.setsockopt(zmq.SNDTIMEO, int(args.timeout * 1000))
    actions.connect(f"tcp://{args.host}:{args.act_port}")
    active = None
    warmed = False
    finished = set()
    started = time.monotonic()
    last_received = started
    try:
        engine.load()
        write_json(output / "engine.json", engine.describe())
        requests, delivered = [], []
        initial = None
        with (
            (output / "requests.jsonl").open("x") as request_file,
            (output / "client-actions.jsonl").open("x") as action_file,
        ):
            actions.send_pyobj({"vla": "dynamicvla-native", "epoch": 0})
            last_received = time.monotonic()
            while len(finished) < args.episodes:
                if engine.use_worker and active is not None:
                    packet = engine.poll_chunk()
                    if packet is not None:
                        actions.send_pyobj(packet)
                        delivered.append(
                            {
                                "kind": "chunk_sent",
                                "episode_id": active,
                                "chunk_id": packet["chunk_id"],
                                "observation_index": packet["observation_index"],
                                "sent_wall_s": time.perf_counter(),
                            },
                        )
                if not obs.poll(2 if engine.use_worker else 100):
                    if time.monotonic() - last_received > args.timeout:
                        raise TimeoutError(
                            "No simulator observation/terminal within timeout"
                        )
                    continue
                # Retain control messages. Only intermediate ordinary observations may be superseded.
                message = obs.recv_pyobj()
                if message.get("episode_id") == -1:
                    if not warmed:
                        actions.send_pyobj(engine.warmup(message, args.timeout))
                        warmed = True
                    last_received = time.monotonic()
                    continue
                if (
                    active is not None
                    and not args.virtual
                    and "success" not in message
                    and not message.get("completed")
                ):
                    while obs.poll(0):
                        newer = obs.recv_pyobj()
                        if message.get("episode_id") == active:
                            engine.remember(message)
                        message = newer
                        if "success" in newer or newer.get("completed"):
                            break
                last_received = time.monotonic()
                if message.get("completed"):
                    raise RuntimeError(
                        "Simulator completed before all terminal episodes were acknowledged"
                    )
                episode = message.get("episode_id")
                if type(episode) is not int or episode not in range(args.episodes):
                    raise ValueError("Invalid simulator episode identity")
                if episode in finished:
                    if "success" in message:
                        actions.send_pyobj({"ack": True, "episode_id": episode})
                    continue
                if "success" in message:
                    if active != episode:
                        raise RuntimeError(
                            "Episode terminated without a model observation"
                        )
                    window = engine.first_window
                    if episode + 1 < args.episodes:
                        engine.reset(episode + 1)
                        requests.extend(engine.drain_events())
                    else:
                        requests.extend(engine.finish_episode())
                    requests.extend(message.get("arrivals", []))
                    delivered.append(
                        {
                            "kind": "terminal",
                            "episode_id": episode,
                            "success": message["success"],
                            "received_wall_s": time.perf_counter(),
                        },
                    )
                    save_episode(
                        output,
                        episode,
                        initial,
                        window,
                        [(request_file, requests), (action_file, delivered)],
                    )
                    initial = None
                    finished.add(episode)
                    active = None
                    actions.send_pyobj({"ack": True, "episode_id": episode})
                    continue
                if episode != active:
                    if active is not None or episode != len(finished):
                        raise RuntimeError(
                            "Simulator advanced episode without terminal/reset handshake"
                        )
                    active = episode
                    initial = message
                begin = time.perf_counter()
                action = None
                if args.streaming or args.virtual:
                    packet = engine.submit(message)
                    if args.virtual:
                        actions.send_pyobj(
                            packet
                            or {
                                "episode_id": episode,
                                "observation_index": message["index"],
                            }
                        )
                else:
                    action = engine.select_action(message)
                end = time.perf_counter()
                requests.extend(engine.drain_events())
                selection = engine.last_action_metadata if action is not None else None
                if action is not None:
                    if action.shape != (1, 8) or not np.isfinite(action).all():
                        raise ValueError("Model returned invalid DOM action")
                    actions.send_pyobj(
                        {
                            "action": action,
                            "episode_id": episode,
                            "observation_index": message["index"],
                            **selection,
                        }
                    )
                delivered.append(
                    {
                        "kind": "observation_processed"
                        if args.streaming or args.virtual
                        else "action_selection",
                        "episode_id": episode,
                        "observation_index": message["index"],
                        "observation_sim_time_s": message["sim_time_s"],
                        "started_wall_s": begin,
                        "finished_wall_s": end,
                        "action_sent": action is not None,
                        "action": action.tolist() if action is not None else None,
                        "selected_action": selection,
                    },
                )
        write_json(output / "engine.json", engine.describe())
        write_json(
            output / "client-status.json",
            dict(
                status="completed",
                episodes=len(finished),
                elapsed_s=time.monotonic() - started,
            ),
        )
    finally:
        try:
            engine.close()
        finally:
            obs.close(linger=0)
            actions.close()
            context.term()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--img-port", type=int, default=3186)
    parser.add_argument("--act-port", type=int, default=3188)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-steps", type=int)
    parser.add_argument(
        "--rotation", choices=("euler", "rotvec", "quat"), default="euler"
    )
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--virtual", action="store_true")
    parser.add_argument("--extra-delay-ms", type=float, default=0.0)
    parser.add_argument("--target-latency-ms", type=float)
    parser.add_argument("--measure-inference", action="store_true")
    parser.add_argument("--episode-seed-mode", action="store_true")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    try:
        run(args)
    except BaseException as error:
        write_json(
            args.output_dir / "client-status.json",
            dict(status="failed", error=str(error)),
        )
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
