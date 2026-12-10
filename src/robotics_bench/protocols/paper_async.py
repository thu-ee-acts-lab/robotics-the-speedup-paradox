"""Steady-state cycle timing and static overlap metadata for paper_async."""

import math


def required_field(mapping: dict, key: str, context: str):
    if key not in mapping:
        raise ValueError(f"{context}.{key} is required")
    return mapping[key]


def nonempty_text(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def integer_at_least(value, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def positive_float(value, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def positive_product(left, right, name: str) -> float:
    return positive_float(left * right, name)


def positive_ratio(numerator: float, denominator: float, name: str) -> float:
    return positive_float(numerator / denominator, name)


def chunk_timing(inference_time_ms, n_actions, action_time_ms, overlap_actions) -> dict:
    """Compute steady-state hidden, residual, and total cycle time (ms)."""
    inference_ms = positive_float(inference_time_ms, "inference_time_ms")
    n_actions = integer_at_least(n_actions, "n_actions", 1)
    action_time_ms = positive_float(action_time_ms, "action_time_ms")
    overlap_actions = integer_at_least(overlap_actions, "overlap_actions")
    if overlap_actions > n_actions:
        raise ValueError("overlap_actions must be <= n_actions")
    action_ms = positive_product(n_actions, action_time_ms, "action execution time")
    overlap_ms = (
        positive_product(overlap_actions, action_time_ms, "overlap time")
        if overlap_actions
        else 0.0
    )
    hidden_ms = min(inference_ms, overlap_ms)
    residual_ms = inference_ms - hidden_ms
    cycle_ms = positive_float(action_ms + residual_ms, "cycle")
    return {
        "hidden_inference_time_ms": hidden_ms,
        "residual_inference_time_ms": residual_ms,
        "cycle_time_ms": cycle_ms,
    }


def paper_async_contract(options: dict) -> dict:
    """Validate paper_async options and return schedule metadata with cycle timing."""
    schedule = options["schedule"]
    if schedule not in {"sync", "paper_async"}:
        raise ValueError("schedule must be sync or paper_async")
    n_actions = integer_at_least(options["n_action_steps"], "n_action_steps", 1)
    overlap = integer_at_least(options["overlap_actions"], "overlap_actions")
    if overlap > n_actions:
        raise ValueError("overlap_actions must be <= n_action_steps")
    if schedule == "sync" and overlap != 0:
        raise ValueError("sync requires overlap_actions=0")
    action_ms = positive_float(options["paper_action_time_ms"], "paper_action_time_ms")
    positive_product(n_actions, action_ms, "action execution time")
    same_snapshot = bool(options["delay_state_with_observation"])

    inference_ms = options["paper_inference_time_ms"]
    source = options["paper_inference_time_source"]
    if inference_ms is None:
        status = "requires_inference_profile"
        timing = {
            "hidden_inference_time_ms": None,
            "residual_inference_time_ms": None,
            "cycle_time_ms": None,
        }
    else:
        inference_ms = positive_float(inference_ms, "paper_inference_time_ms")
        source = nonempty_text(source, "paper_inference_time_source")
        status = "estimated"
        timing = chunk_timing(inference_ms, n_actions, action_ms, overlap)

    return {
        "schedule": schedule,
        "n_prime": overlap,
        "n_actions": n_actions,
        "implementation": "history_observation"
        if schedule == "paper_async"
        else "sync",
        "state_policy": "same_snapshot" if same_snapshot else "current_state",
        "timing": {
            "status": status,
            "clock_domain": "paper_model",
            "inference_time_ms": inference_ms,
            "inference_time_source": source,
            "action_time_ms": action_ms,
            **timing,
        },
    }
