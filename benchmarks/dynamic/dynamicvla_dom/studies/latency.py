"""Prepare DOM inputs and time only the model sampling call."""

from robotics_bench.measurement import cuda_forward, profile_steps, summarize_ms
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
    # Use neutral statistics to prepare normalized inputs without a checkpoint.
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


def prepare_forward(engine, frames):
    """Match the policy input transformations before starting the model clock."""
    policy = engine.policy
    batch = policy._prepare_batch(engine._transform(frames))
    images, image_masks = policy.prepare_images(batch)
    dtype = policy.model.state_proj.weight.dtype
    state = policy.prepare_state(batch).to(dtype)
    tokens, token_masks = policy.prepare_language(batch)
    return (
        [image.to(dtype) for image in images],
        image_masks,
        tokens,
        token_masks,
        state,
    )


def measure_steps(engine, windows, steps, *, warmup, repeats, seed):
    import torch

    policy = engine.policy
    shape = (1, policy.config.chunk_size, policy.config.max_action_dim)
    rows = []
    with torch.inference_mode():
        inputs = [prepare_forward(engine, frames) for frames in windows]
        for n, progress in profile_steps(steps, repeats * len(inputs)):
            policy.config.num_steps = n
            samples = []
            for repeat in range(-warmup, repeats):
                for index, batch in enumerate(inputs):
                    policy.reset()
                    torch.manual_seed(seed + max(0, repeat) * len(inputs) + index)
                    # Euler updates mutate the noise. Draw a fresh paired tensor each time.
                    noise = policy.model._sample_noise(shape, batch[-1].device)
                    actions, elapsed = cuda_forward(
                        policy.model.sample_actions, *batch, noise
                    )
                    if (
                        tuple(actions.shape) != shape
                        or not torch.isfinite(actions).all()
                    ):
                        raise ValueError("Invalid DynamicVLA forward output")
                    if repeat == -warmup and index == 0:
                        first_ms = elapsed
                    if repeat >= 0:
                        samples.append(elapsed)
                        progress.advance(f"s={n}")
            rows.append(
                dict(sampling_steps=n, first_call_ms=first_ms, **summarize_ms(samples))
            )
    return rows
