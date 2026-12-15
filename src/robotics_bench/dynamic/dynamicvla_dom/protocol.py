"""DOM-CR scene setup, hardware latency replay and indexed control."""

from copy import deepcopy
import math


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
