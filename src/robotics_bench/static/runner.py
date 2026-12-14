"""Single-environment static rollout loop for sync and paper_async schedules."""

from collections import deque
from copy import deepcopy
from itertools import islice


def run_episode(
    engine,
    simulator,
    *,
    task: str,
    init_state_id: int,
    env_seed: int,
    sampling_seed: int,
    max_steps: int,
    execute_horizon: int,
    schedule: str = "sync",
    overlap_actions: int = 0,
    on_frame=None,
    on_request=None,
) -> dict:
    """Execute n actions per chunk, reading the snapshot from t − n′ (Appendix B.1)."""
    if schedule not in {"sync", "paper_async"}:
        raise ValueError("schedule must be sync or paper_async")
    if max_steps < 1 or execute_horizon < 1:
        raise ValueError("max_steps and execute_horizon must be >= 1")
    if overlap_actions < 0 or overlap_actions > execute_horizon:
        raise ValueError("overlap_actions must be in [0, execute_horizon]")
    if schedule == "sync" and overlap_actions:
        raise ValueError("sync requires overlap_actions=0")

    observation = simulator.reset(init_state_id, seed=env_seed)
    description = simulator.description
    engine.reset((task, init_state_id, env_seed))
    if on_frame is not None:
        on_frame(simulator.render())

    history = deque(maxlen=overlap_actions + 1)
    actions = deque()
    steps = 0
    chunk_count = 0
    success = False
    reason = "budget_exhausted"

    while steps < max_steps:
        history.append((steps, deepcopy(observation)))
        if not actions:
            source_step, snapshot = (
                history[0] if len(history) > overlap_actions else history[-1]
            )
            chunk_count += 1
            if on_request is not None:
                on_request(
                    {
                        "control_step": steps,
                        "observation_step": source_step,
                        "history_offset_steps": steps - source_step,
                        "inference_index": chunk_count,
                    }
                )
            chunk = engine.infer_chunk(deepcopy(snapshot), description, sampling_seed)
            prefix = list(islice(iter(chunk), execute_horizon))
            if len(prefix) != execute_horizon:
                raise ValueError("engine action chunk is shorter than execute_horizon")
            actions.extend(deepcopy(prefix))

        observation, step_success, terminated = simulator.step(actions.popleft())
        steps += 1
        success = bool(step_success)
        if on_frame is not None:
            on_frame(simulator.render())
        if success or terminated:
            reason = "success" if success else "environment_terminated"
            break

    return {
        "task": task,
        "init_state_id": init_state_id,
        "env_seed": env_seed,
        "success": success,
        "primitive_steps": steps,
        "max_primitive_steps": max_steps,
        "chunk_count": chunk_count,
        "termination_reason": reason,
    }
