"""DOM-CR scene setup, hardware latency replay and indexed control."""

from collections import deque
from copy import copy, deepcopy
import csv
import json
import math
from pathlib import Path

from robotics_bench.models.dynamicvla.streaming import merge_chunk, pop_due_action


def observation_offsets(config):
    offsets = (config.get("delta_timestamps") or {}).get("observation", [0])
    if len(offsets) != config.get("n_obs_steps", 1) or any(
        type(x) is not int or x > 0 for x in offsets
    ):
        raise ValueError(
            "Observation timestamps must be nonpositive integer indices matching n_obs_steps"
        )
    return offsets


def conditions(args):
    """Both processes follow the same ordered grid, with local episode numbers."""
    if not getattr(args, "sweep", False):
        yield args
        return
    root = Path(args.output_dir)
    plan = json.loads((root / "sweep-manifest.json").read_text())
    for cell in plan["conditions"]:
        opts = cell["options"]
        case = copy(args)
        case.output_dir = root / cell["name"]
        case.num_steps = opts["sampling_steps"]
        case.object_speed_scale = opts["object_speed_scale"]
        if opts["delay_mode"] == "virtual":
            case.virtual_latency_ms = opts["latency_ms"]
        case.manifest = dict(
            case_id=plan["case_id"],
            options=opts,
            resources=plan["resources"],
            object_motion=cell["object_motion"],
            output_dir=str(case.output_dir),
        )
        yield case


def scale_object_speed(config, scale):
    """Scale only the target's initial linear velocity, preserving its direction."""
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("object_speed_scale must be finite and nonnegative")
    config = deepcopy(config)
    state = config.get("scene", {}).get("object", {}).get("init_state", {})
    if "lin_vel" not in state and scale == 1:
        return config, None
    velocity = state.get("lin_vel")
    if not isinstance(velocity, (list, tuple)) or len(velocity) != 3:
        raise ValueError(
            "Expected scene.object.init_state.lin_vel with three components"
        )
    scaled = [v * scale for v in velocity]
    if not all(math.isfinite(v) for v in scaled):
        raise ValueError("Object velocity must be finite")
    state["lin_vel"] = scaled
    return config, {"source_lin_vel_mps": velocity, "configured_lin_vel_mps": scaled}


def profile_latency(path, hardware, sampling_steps):
    """Read one DOM policy latency per (hardware, sampling steps) pair."""
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = {row["profile_id"] for row in rows}
    if hardware is None and len(labels) == 1:
        hardware = labels.pop()
    matches = [
        row
        for row in rows
        if row["profile_id"] == hardware
        and int(row["sampling_steps"]) == sampling_steps
    ]
    if not hardware or len(matches) != 1:
        raise ValueError(
            f"Select one --hardware row for sampling_steps={sampling_steps}"
        )
    return hardware, float(matches[0]["latency_ms"])


class ChunkQueue:
    """One episode's absolute action timeline, consumed only at env.step."""

    def __init__(
        self, episode_id, step_dt, *, streaming, virtual_ms=None, render_offsets=None
    ):
        self.episode_id = episode_id
        self.step_dt = step_dt
        self.streaming = streaming
        self.virtual_ms = virtual_ms
        self.pending = deque()
        self.inflight = None
        self.arrivals = []
        self.last_source = -1
        self.render_offsets = render_offsets
        self._camera_period = None

    def camera_due(self, step):
        """Keep the initial history intact until the first real chunk is known."""
        return (
            self._camera_period is None
            or step % self._camera_period in self._camera_phases
        )

    def virtual_request(self, step):
        # One in-flight call. Replan on a fresh observation once it is available.
        if self.inflight is not None and self.inflight["release_step"] <= step:
            self.receive(self.inflight, step)
            self.inflight = None
        return (
            step >= 3 and self.inflight is None and (self.streaming or not self.pending)
        )

    def schedule(self, packet, step):
        # Preserve continuous release time. A control cannot use a future result.
        packet["release_sim_seconds"] = step * self.step_dt + self.virtual_ms / 1000
        packet["release_step"] = step + math.ceil(
            self.virtual_ms / (1000 * self.step_dt)
        )
        if self.render_offsets is not None:
            # Sequential replay consumes the entire chunk starting at release.
            # Modulo also covers history spanning multiple fixed-length chunks.
            self._camera_period = packet["release_step"] - step + len(packet["chunk"])
            self._camera_phases = {
                (step + offset) % self._camera_period for offset in self.render_offsets
            }
        if packet["release_step"] == step:
            self.receive(packet, step)
        else:
            self.inflight = packet

    def receive(self, packet, step):
        import numpy as np

        if packet.get("episode_id") != self.episode_id or "chunk" not in packet:
            return False
        source = packet["observation_index"]
        if not self.last_source < source <= step:
            return False
        self.last_source = source
        chunk = np.asarray(packet["chunk"], dtype=np.float32)
        if (
            chunk.ndim != 2
            or chunk.shape[1] != 8
            or not np.isfinite(chunk).all()
            or np.any(np.linalg.norm(chunk[:, 3:7], axis=1) < 1e-8)
        ):
            raise ValueError("Invalid absolute DOM action chunk")
        skipped = min(step - source, len(chunk)) if self.streaming else 0
        self.arrivals.append(
            {
                "kind": "chunk_expired" if skipped == len(chunk) else "chunk_received",
                "episode_id": self.episode_id,
                "chunk_id": packet["chunk_id"],
                "observation_index": source,
                "receive_observation_index": step,
                "expired_actions": skipped,
                "release_sim_seconds": packet.get("release_sim_seconds"),
            }
        )
        # Each valid suffix starts at this tick. Trim skipped ticks in the old
        # queue even when the incoming result itself has completely expired.
        while self.pending and self.pending[0]["index"] < step:
            self.pending.popleft()
        merge_chunk(
            self.pending,
            [
                {
                    "index": step + i,
                    "action": action[None],
                    "chunk_id": packet["chunk_id"],
                    "chunk_observation_index": source,
                    "action_index_in_chunk": skipped + i,
                }
                for i, action in enumerate(chunk[skipped:])
            ],
        )
        return True

    def take(self, step):
        item = pop_due_action(self.pending, step)
        if item is None:
            return None, {}
        action = item.pop("action")
        item["action_index"] = item.pop("index")
        return action, item
