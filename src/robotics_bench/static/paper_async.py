"""Steady-state cycle timing and static overlap metadata for paper_async."""

import math


def add_schedule_arguments(parser, *, execute_horizon, sampling_steps, action_time_ms):
    parser.add_argument(
        "--execute-horizon",
        "--n-action-steps",
        type=int,
        default=execute_horizon,
        help="Executed actions per chunk (n)",
    )
    parser.add_argument(
        "--sampling-steps",
        "--num-inference-steps",
        type=int,
        default=sampling_steps,
        help="Sampling steps per policy call (s)",
    )
    parser.add_argument("--schedule", choices=("sync", "paper_async"))
    parser.add_argument(
        "--overlap-actions", type=int, default=0, help="History offset (n′)"
    )
    parser.add_argument(
        "--action-time-ms",
        "--paper-action-time-ms",
        type=float,
        default=action_time_ms,
        help="Modeled action duration (Tact)",
    )
    parser.add_argument(
        "--inference-time-ms",
        "--paper-inference-time-ms",
        type=float,
        help="Complete policy latency (Tinf)",
    )
    parser.add_argument("--inference-time-source", "--paper-inference-time-source")


def schedule_options(args):
    return {
        "execute_horizon": args.execute_horizon,
        "sampling_steps": args.sampling_steps,
        "schedule": args.schedule
        or ("paper_async" if args.overlap_actions else "sync"),
        "overlap_actions": args.overlap_actions,
        "delay_state_with_observation": True,
        "action_time_ms": args.action_time_ms,
        "inference_time_ms": args.inference_time_ms,
        "inference_time_source": args.inference_time_source,
    }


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


def chunk_timing(
    inference_time_ms, execute_horizon, action_time_ms, overlap_actions
) -> dict:
    """Eq. 3. Tchunk = n Tact + max(0, Tinf − n′ Tact) in milliseconds."""
    inference_time_ms = positive_float(inference_time_ms, "inference_time_ms")
    execute_horizon = integer_at_least(execute_horizon, "execute_horizon", 1)
    action_time_ms = positive_float(action_time_ms, "action_time_ms")
    overlap_actions = integer_at_least(overlap_actions, "overlap_actions")
    if overlap_actions > execute_horizon:
        raise ValueError("overlap_actions must be <= execute_horizon")
    execution_time_ms = positive_product(
        execute_horizon, action_time_ms, "action execution time"
    )
    overlap_time_ms = overlap_actions * action_time_ms
    hidden_ms = min(inference_time_ms, overlap_time_ms)
    residual_ms = inference_time_ms - hidden_ms
    cycle_time_ms = positive_float(execution_time_ms + residual_ms, "cycle")
    return {
        "hidden_inference_time_ms": hidden_ms,
        "residual_inference_time_ms": residual_ms,
        "cycle_time_ms": cycle_time_ms,
    }


def paper_async_contract(options: dict) -> dict:
    """Validate paper_async options and return schedule metadata with cycle timing."""
    schedule = options["schedule"]
    if schedule not in {"sync", "paper_async"}:
        raise ValueError("schedule must be sync or paper_async")
    execute_horizon = integer_at_least(options["execute_horizon"], "execute_horizon", 1)
    overlap_actions = integer_at_least(options["overlap_actions"], "overlap_actions")
    if overlap_actions > execute_horizon:
        raise ValueError("overlap_actions must be <= execute_horizon")
    if schedule == "sync" and overlap_actions != 0:
        raise ValueError("sync requires overlap_actions=0")
    action_time_ms = positive_float(options["action_time_ms"], "action_time_ms")
    positive_product(execute_horizon, action_time_ms, "action execution time")
    same_snapshot = bool(options["delay_state_with_observation"])

    inference_time_ms = options["inference_time_ms"]
    source = options["inference_time_source"]
    if inference_time_ms is None:
        status = "requires_inference_profile"
        timing = {
            "hidden_inference_time_ms": None,
            "residual_inference_time_ms": None,
            "cycle_time_ms": None,
        }
    else:
        inference_time_ms = positive_float(inference_time_ms, "inference_time_ms")
        source = nonempty_text(source, "inference_time_source")
        status = "estimated"
        timing = chunk_timing(
            inference_time_ms, execute_horizon, action_time_ms, overlap_actions
        )

    return {
        "schedule": schedule,
        "overlap_actions": overlap_actions,
        "execute_horizon": execute_horizon,
        "implementation": "history_observation"
        if schedule == "paper_async"
        else "sync",
        "state_policy": "same_snapshot" if same_snapshot else "current_state",
        "timing": {
            "status": status,
            "clock_domain": "paper_model",
            "inference_time_ms": inference_time_ms,
            "inference_time_source": source,
            "action_time_ms": action_time_ms,
            **timing,
        },
    }
