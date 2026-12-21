"""Time a complete native DOM chunk on captured CPU observation windows."""

from statistics import median, quantiles
import time

from robotics_bench.dynamic.dynamicvla_dom.observations import load_observations
from robotics_bench.dynamic.dynamicvla_dom.protocol import observation_offsets
from robotics_bench.dynamic.dynamicvla_dom.results import read


def load_windows(checkpoint, paths):
    config = read(checkpoint / "config.json")
    offsets = observation_offsets(config)
    cameras = [
        k for k in config["input_features"] if k.startswith("observation.images.")
    ]
    windows, descriptions = [], []
    for path in paths:
        frames, info = load_observations(path, len(offsets))
        indices = info["observation_indices"]
        if (
            info["history"] != "captured"
            or [i - indices[-1] for i in indices] != offsets
        ):
            raise ValueError(
                f"{path}: need a captured window with offsets {offsets}, got {indices}"
            )
        if not cameras or not all(k in frames[0] for k in cameras):
            raise ValueError(f"{path}: missing policy camera, expected {cameras}")
        windows.append(frames)
        descriptions.append(
            dict(
                task=info["task"],
                observation_indices=indices,
                cameras={k: list(frames[0][k].shape) for k in cameras},
            )
        )
    return windows, descriptions


def init_timing_policy(engine):
    """Construct the DOM network without a checkpoint or a simulator worker."""
    import torch
    from robotics_bench.models.dynamicvla.modeling_dynamicvla import DynamicVLAPolicy

    config = engine.policy_config()
    # Keep the real state/action normalization operations in the timed path.
    stats = {
        key: {"mean": torch.zeros(feature.shape), "std": torch.ones(feature.shape)}
        for key, feature in {
            "observation.state": config.input_features["observation.state"],
            "action": config.action_feature,
        }.items()
    }
    engine.policy = (
        DynamicVLAPolicy(config, dataset_stats=stats).eval().to(engine.device)
    )
    engine.reset(episode_id=0)


def measure_steps(engine, windows, steps, *, warmup, repeats, seed):
    """Keep RNG setup, resets, input loading and validation outside both fences."""
    import torch

    rows = []
    with torch.inference_mode():
        for n in steps:
            engine.policy.config.num_steps = n
            samples = []
            # Each pass visits all windows. Match the noise seed across step counts.
            for repeat in range(-warmup, repeats):
                for index, frames in enumerate(windows):
                    engine.policy.reset()
                    torch.manual_seed(seed + max(0, repeat) * len(windows) + index)
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    actions = engine.infer_chunk(frames)
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    if actions.shape != (engine.policy.config.chunk_size, 8):
                        raise ValueError(f"Incomplete action chunk: {actions.shape}")
                    if repeat >= 0:
                        samples.append(elapsed)
            rows.append(
                dict(
                    sampling_steps=n,
                    samples_ms=samples,
                    median_ms=median(samples),
                    p95_ms=quantiles(samples, n=100, method="inclusive")[94],
                )
            )
    return rows
