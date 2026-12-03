"""Paper steady-state cycle timing and static overlap contract; CPU only."""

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
        raise ValueError(
            f"{name} must be an integer >= {minimum}; bool is not a number"
        )
    return value


def positive_float(value, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(
            f"{name} must be a finite positive number; bool is not a number"
        )
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite positive number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return number


def positive_product(left, right, name: str) -> float:
    try:
        value = left * right
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite positive number") from exc
    return positive_float(value, name)


def positive_ratio(numerator: float, denominator: float, name: str) -> float:
    return positive_float(numerator / denominator, name)


def chunk_timing(inference_time_ms, n_actions, action_time_ms, overlap_actions) -> dict:
    """Estimate a scalar steady-state cycle; this does not measure wall time.

    Inference and action times must be finite positive scalars. Overlap is an
    integer count of primitive actions from zero through ``n_actions``. A zero
    residual is valid when the overlap window covers all inference time.
    """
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
    # Equivalent to I+n*A-min(I,nprime*A), avoiding cancellation of n*A.
    cycle_ms = positive_float(action_ms + residual_ms, "cycle")
    return {
        "hidden_inference_time_ms": hidden_ms,
        "residual_inference_time_ms": residual_ms,
        "cycle_time_ms": cycle_ms,
    }


def paper_async_contract(options: dict) -> dict:
    """Validate explicit case options and return metadata plus scalar timing."""
    if not isinstance(options, dict):
        raise ValueError("paper async options must be a dictionary")

    def required(name):
        return required_field(options, name, "paper_async")

    schedule = nonempty_text(required("schedule"), "schedule")
    if schedule not in {"sync", "paper_async"}:
        raise ValueError("schedule must be sync or paper_async")
    n_actions = integer_at_least(required("n_action_steps"), "n_action_steps", 1)
    overlap = integer_at_least(required("overlap_actions"), "overlap_actions")
    if overlap > n_actions:
        raise ValueError("overlap_actions must be <= n_action_steps")
    if schedule == "sync" and overlap != 0:
        raise ValueError("sync requires overlap_actions=0")
    action_ms = positive_float(required("paper_action_time_ms"), "paper_action_time_ms")
    positive_product(n_actions, action_ms, "action execution time")
    same_snapshot = required("delay_state_with_observation")
    if type(same_snapshot) is not bool:
        raise ValueError("delay_state_with_observation must be a boolean")

    inference_ms = required("paper_inference_time_ms")
    source = required("paper_inference_time_source")
    if source is not None:
        source = nonempty_text(source, "paper_inference_time_source")
    if inference_ms is None:
        status = "requires_inference_profile"
        timing = {
            "hidden_inference_time_ms": None,
            "residual_inference_time_ms": None,
            "cycle_time_ms": None,
        }
    else:
        inference_ms = positive_float(inference_ms, "paper_inference_time_ms")
        if source is None:
            raise ValueError(
                "paper_inference_time_source is required with inference time"
            )
        status = "estimated"
        timing = chunk_timing(inference_ms, n_actions, action_ms, overlap)

    return {
        "schedule": schedule,
        "n_prime": overlap,
        "n_actions": n_actions,
        "implementation": "history_observation"
        if schedule == "paper_async"
        else "sync",
        "history_unit": "primitive_control_steps",
        "state_policy": "same_snapshot" if same_snapshot else "current_state",
        "history_fallback": "current_until_available",
        "paper_reference": "https://arxiv.org/abs/2606.28529v2",
        "timing": {
            "status": status,
            "clock_domain": "paper_model",
            "estimate_model": "paper_steady_state",
            "inference_time_ms": inference_ms,
            "inference_time_source": source,
            "action_time_ms": action_ms,
            **timing,
            "interpretation": (
                "representative_scalar_estimate; not_host_duration_or_observation_age"
            ),
        },
    }
