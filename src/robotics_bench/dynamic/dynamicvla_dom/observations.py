"""Raw DOM snapshots for offline policy replay, stored after each episode."""

from pathlib import Path

from robotics_bench.case_run import write_json


def save_observations(path, frames):
    """Store a single frame or an ordered window with its temporal indices."""
    import numpy as np

    path = Path(path)
    path.parent.mkdir(exist_ok=True)
    current = frames[-1]
    arrays = {
        key: [frame[key] for frame in frames]
        for key in current
        if key.startswith("observation.images.")
    }
    arrays.update(
        {
            f"end_effector.{key}": [
                frame["observation.state"]["end_effector"][key] for frame in frames
            ]
            for key in current["observation.state"]["end_effector"]
        }
    )
    np.savez(
        path,
        **{
            key: items[0] if len(items) == 1 else np.stack(items)
            for key, items in arrays.items()
        },
    )
    metadata = {
        key: current[key]
        for key in ("episode_id", "index", "task", "sim_time_s", "step_dt_s")
    }
    metadata["observation_indices"] = [frame["index"] for frame in frames]
    write_json(path.with_suffix(".json"), metadata)
