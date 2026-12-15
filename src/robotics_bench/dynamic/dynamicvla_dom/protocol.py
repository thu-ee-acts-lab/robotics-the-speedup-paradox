"""DOM-CR scene setup, hardware latency replay and indexed control."""

from collections import deque
from copy import deepcopy
import math

from robotics_bench.models.dynamicvla.streaming import merge_chunk, pop_due_action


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


class ChunkQueue:
    """One episode's absolute action timeline, consumed only at env.step."""

    def __init__(self, episode_id, step_dt, *, streaming):
        self.episode_id = episode_id
        self.step_dt = step_dt
        self.streaming = streaming
        self.pending = deque()
        self.arrivals = []
        self.last_source = -1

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
