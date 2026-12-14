"""LingBot static rollout loop with delayed observed-frame KV/VAE cache updates."""

from collections import deque
from copy import deepcopy
import time


def schedule_metadata(schedule: str = "sync", overlap_actions: int = 0) -> dict:
    """Validate LingBot schedule/overlap settings and return schedule metadata."""
    if schedule not in {"sync", "paper_async"}:
        raise ValueError("schedule must be sync or paper_async")
    if type(overlap_actions) is not int or not 0 <= overlap_actions <= 16:
        raise ValueError("overlap_actions must be an integer in [0, 16]")
    if schedule == "sync" and overlap_actions:
        raise ValueError("sync requires overlap_actions=0")
    return {
        "schedule": schedule,
        "overlap_actions": overlap_actions,
        "first_chunk_action_steps": 16,
        "subsequent_chunk_action_steps": 32,
        "cache_keyframe_interval": 4,
        "step_unit": "robotwin_take_action_commands",
    }


def run_episode(
    engine,
    simulator,
    initial_observation,
    *,
    max_steps: int,
    schedule: str = "sync",
    overlap_actions: int = 0,
    on_frame=None,
    on_event=None,
) -> dict:
    """Run one LingBot RoboTwin episode (16 steps on chunk 1, 32 on subsequent chunks)."""
    schedule_metadata(schedule, overlap_actions)
    description = simulator.description
    engine.reset(description)
    steps = chunk_count = cache_updates = 0
    history = deque([(0, deepcopy(initial_observation))], maxlen=overlap_actions + 1)
    cache_observation_max_step = 0
    success = False
    if on_frame:
        on_frame(simulator.render())

    while steps < max_steps:
        source_step, snapshot = history[0] if steps >= overlap_actions else history[-1]
        started = time.perf_counter()
        chunk = engine.infer_chunk(deepcopy(snapshot), description)
        chunk_count += 1
        if on_event:
            on_event(
                {
                    "kind": "inference",
                    "control_step": steps,
                    "observation_step": source_step,
                    "history_offset_steps": steps - source_step,
                    "cache_observation_max_step": cache_observation_max_step,
                    "model_observation_source": (
                        "initial_frame" if chunk_count == 1 else "kv_vae_cache"
                    ),
                    "inference_index": chunk_count,
                    "rpc_wall_seconds": time.perf_counter() - started,
                }
            )

        keyframes, nominal_steps, observation_steps = [], [], []
        for frame in range(1 if chunk_count == 1 else 0, 2):
            for offset in range(16):
                observation, success = simulator.step(chunk[:, frame, offset].copy())
                steps += 1
                history.append((steps, deepcopy(observation)))
                if on_frame:
                    on_frame(simulator.render())
                if success or steps == max_steps:
                    break
                if (offset + 1) % 4 == 0:
                    keyframe_step, keyframe = history[0]
                    keyframes.append(deepcopy(keyframe))
                    nominal_steps.append(steps)
                    observation_steps.append(keyframe_step)
            if success or steps == max_steps:
                break
        if success or steps == max_steps:
            break

        started = time.perf_counter()
        engine.update_cache(keyframes, chunk)
        cache_updates += 1
        cache_observation_max_step = observation_steps[-1]
        if on_event:
            on_event(
                {
                    "kind": "cache_update",
                    "control_step": steps,
                    "observed_frames": len(keyframes),
                    "nominal_keyframe_steps": nominal_steps,
                    "observation_steps": observation_steps,
                    "cache_observation_max_step": cache_observation_max_step,
                    "cache_update_index": cache_updates,
                    "rpc_wall_seconds": time.perf_counter() - started,
                }
            )

    return {
        "success": bool(success),
        "primitive_steps": steps,
        "max_primitive_steps": max_steps,
        "chunk_count": chunk_count,
        "cache_updates": cache_updates,
        "schedule": schedule,
        "overlap_actions": overlap_actions,
        "step_unit": "robotwin_take_action_commands",
        "termination_reason": "success" if success else "budget_exhausted",
    }
