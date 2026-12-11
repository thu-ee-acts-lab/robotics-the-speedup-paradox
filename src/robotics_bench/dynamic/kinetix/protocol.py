"""Dynamic delay control protocols (coarse vs fine) on a fixed native physics grid.

Fixed native physics grid:
  physics_dt = 1/60 s (16.667 ms), frame_skip = 2 -> control_dt = 33.333 ms (30 Hz).
  Each policy cycle spans `execute_horizon` control steps (= execute_horizon * frame_skip slots).

Two delay-mapping control protocols:
  - coarse (alias: legacy-round):
      Rounds virtual latency to whole control periods:
          effective_ms = round(latency_ms / control_ms) * control_ms
      Every physics slot in a control step is purely old (1.0) or purely new (0.0);
      always takes the unmodified native `step_env` path (no action blending).
  - fine (alias: native-blend, default):
      Keeps exact continuous latency on the same native physics grid:
          effective_ms = latency_ms
      Computes per-physics-slot old-action fraction `w_k = clip(q - k, 0, 1)` where
      `q = effective_ms / (physics_dt * 1000)`. At most one transition slot has
      `0 < w < 1`, blending processed actuator commands: `old + (new - old) * (1 - w)`.
"""

from __future__ import annotations

import math

DELAY_MODES = ("coarse", "fine")
DELAY_ALIASES = {"legacy-round": "coarse", "native-blend": "fine"}

LEVELS = (
    "grasp_easy",
    "catapult",
    "cartpole_thrust",
    "hard_lunar_lander",
    "mjc_half_cheetah",
    "mjc_swimmer",
    "mjc_walker",
    "h17_unicycle",
    "chain_lander",
    "catcher_v3",
    "trampoline",
    "car_launch",
)


def normalize_mapping(mapping: str) -> str:
    """Resolve historical aliases (`legacy-round`, `native-blend`) to `coarse` or `fine`."""
    mode = DELAY_ALIASES.get(mapping, mapping)
    if mode not in DELAY_MODES:
        raise ValueError("Delay mode must be coarse or fine")
    return mode


def effective_latency_ms(latency_ms: float, control_ms: float, mode: str) -> float:
    """Map requested virtual latency (ms) under the selected control protocol."""
    if mode == "coarse":
        # Snap to nearest integer control period (whole-step switch, no blending).
        return round(latency_ms / control_ms) * control_ms
    if mode == "fine":
        # Preserve continuous latency for sub-step actuator command blending.
        return latency_ms
    raise ValueError(f"Unsupported delay mode: {mode}")


def delay_plan(
    latency_ms: float,
    *,
    physics_dt: float,
    frame_skip: int,
    execute_horizon: int,
    action_horizon: int = 8,
    mapping: str = "fine",
) -> dict:
    """Compute per-physics-slot old-action weights on the fixed native physics grid."""
    if not math.isfinite(physics_dt) or physics_dt <= 0:
        raise ValueError("physics_dt must be finite and positive")
    for name, value in (
        ("frame_skip", frame_skip),
        ("execute_horizon", execute_horizon),
        ("action_horizon", action_horizon),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if execute_horizon > action_horizon:
        raise ValueError("Execution horizon exceeds the predicted action horizon")
    mode = normalize_mapping(mapping)
    latency_ms = float(latency_ms)
    if not math.isfinite(latency_ms) or latency_ms < 0:
        raise ValueError("latency_ms must be finite and nonnegative")

    control_ms = physics_dt * frame_skip * 1000.0
    limit = min(execute_horizon, action_horizon - execute_horizon) * control_ms
    if latency_ms > limit + 1e-9:
        raise ValueError(
            "Delay exceeds the execution horizon or available old-action tail"
        )

    effective = effective_latency_ms(latency_ms, control_ms, mode)
    slots = execute_horizon * frame_skip
    q = effective / (physics_dt * 1000.0)
    flat = [min(1.0, max(0.0, q - k)) for k in range(slots)]
    return {
        "mapping": mapping,
        "requested_latency_ms": latency_ms,
        "effective_latency_ms": effective,
        "physics_dt_seconds": physics_dt,
        "control_dt_seconds": physics_dt * frame_skip,
        "physics_steps_per_cycle": slots,
        "old_weights": [flat[k : k + frame_skip] for k in range(0, slots, frame_skip)],
    }


def mix_processed_commands(old, new, weights, xp):
    """Blend processed actuator commands with exact endpoints (0/1) and constant identity."""
    weights = xp.asarray(weights)[..., None]
    mixed = old + (new - old) * (1 - weights)
    return xp.where(weights == 1, old, xp.where(weights == 0, new, mixed))
