"""Raw DOM snapshots for offline policy replay, stored after each episode."""

import json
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


def load_observations(path, n_obs_steps, task=None, metadata_path=None):
    """Restore a captured DOM window or repeat a legacy single frame."""
    import numpy as np

    sidecar = metadata_path or path.with_suffix(".json")
    metadata = (
        json.loads(sidecar.read_text()) if metadata_path or sidecar.exists() else {}
    )
    task = task or metadata.get("task")
    if not task:
        raise ValueError(f"Missing task in {sidecar}. Supply --task.")
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    if arrays["end_effector.pos"].ndim == 2:
        arrays = {key: value[None] for key, value in arrays.items()}
    count = len(arrays["end_effector.pos"])
    if count not in (1, n_obs_steps) or any(len(v) != count for v in arrays.values()):
        raise ValueError(f"Expected one DOM frame or a window of {n_obs_steps} frames")
    indices = metadata.get("observation_indices", [metadata.get("index", 0)])
    if len(indices) != count:
        raise ValueError(f"Missing or inconsistent observation_indices in {sidecar}")
    frames = []
    for i, index in enumerate(indices):
        state = {
            k.removeprefix("end_effector."): v[i]
            for k, v in arrays.items()
            if k.startswith("end_effector.")
        }
        frames.append(
            {
                "task": task,
                "index": index,
                "dt_scale": 1.0,
                "observation.state": {"end_effector": state},
                **{
                    k: v[i]
                    for k, v in arrays.items()
                    if k.startswith("observation.images.")
                },
            }
        )
    if count == 1:
        frames *= n_obs_steps
    return frames, {
        "task": task,
        "metadata": str(sidecar) if metadata else None,
        "observation_indices": [f["index"] for f in frames],
        "history": "repeat_initial_frame" if count < n_obs_steps else "captured",
    }
