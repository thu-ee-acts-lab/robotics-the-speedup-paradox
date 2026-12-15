"""Replay captured DOM windows through the local DynamicVLA policy."""

from contextlib import nullcontext
import csv
import json

from robotics_bench.dynamic.dynamicvla_dom.engine import DynamicVLAEngine
from robotics_bench.dynamic.dynamicvla_dom.observations import load_observations
from robotics_bench.optimizations.dynamicvla import optimize_dynamicvla, prepare_bf16


def load_inputs(paths, checkpoint, task, metadata_path):
    config = json.loads((checkpoint / "config.json").read_text())
    cameras = {
        key for key in config["input_features"] if key.startswith("observation.images.")
    }
    observations, details = [], []
    for i, path in enumerate(paths):
        window, info = load_observations(
            path, config.get("n_obs_steps", 1), task, metadata_path if i == 0 else None
        )
        missing = cameras.difference(window[0])
        if missing:
            raise ValueError(f"Missing DOM cameras in {path}: {sorted(missing)}")
        observations.append(window)
        details.append(info)
    return observations, details


def load_runner(args):
    engine = DynamicVLAEngine(
        args.checkpoint, num_steps=args.steps, rotation=args.rotation, seed=args.seed
    ).load()
    model = engine.policy.model
    config = engine.policy.config
    if not args.dom_native:
        prepare_bf16(model)

    def apply(current):
        if args.dom_native:
            return nullcontext({})
        return optimize_dynamicvla(model, current)

    return (
        lambda frames, task, seed: engine.infer_chunk(frames),
        apply,
        engine.close,
        {
            "checkpoint": str(engine.checkpoint),
            "runtime": "owned",
            "steps": config.num_steps,
            "horizon": config.chunk_size,
            "n_obs_steps": config.n_obs_steps,
            "rotation": engine.rotation,
            "image_keys": list(config.image_features),
            "timing": "raw_cpu_window_to_absolute_cpu_chunk",
            "base_dtypes": {
                name: str(next(getattr(model, name).parameters()).dtype)
                for name in (
                    "vlm_with_expert",
                    "state_proj",
                    "action_in_proj",
                    "action_out_proj",
                )
            },
        },
    )


def write_latencies(path, profile_id, steps, records):
    """Use the synchronized whole-chunk median for virtual DOM replay."""
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["profile_id", "sampling_steps", "latency_ms"])
        for record in records:
            name = record["id"]
            label = profile_id if name == "original" else f"{profile_id}-{name}"
            writer.writerow([label, steps, record["median_ms"]])
