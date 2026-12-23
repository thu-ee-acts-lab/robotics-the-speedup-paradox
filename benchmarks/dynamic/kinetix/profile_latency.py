"""Measure the native FP32 KINETIX FlowPolicy with random parameters and no physics."""

from dataclasses import asdict
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from robotics_bench import measurement as timing  # noqa: E402


def parser():
    cli, _ = timing.profile_parser(__doc__, steps=[1, 2, 3, 4, 5], cpu=True)
    return cli


def measure(args):
    plan = timing.workload(
        args,
        forward_path="FlowPolicy.action",
        observation_dim=679,
        action_dim=6,
        output_shape=[8, 6],
        dtype="float32",
    )
    output = timing.prepare_output(args, plan)
    if output is None:
        return
    os.environ["JAX_PLATFORMS"] = "cpu" if args.cpu else "cuda"
    import flax
    import flax.nnx as nnx
    import jax
    import numpy as np
    from robotics_bench.dynamic.kinetix.flow_model import FlowPolicy, ModelConfig

    target = "cpu" if args.cpu else "gpu"
    device = jax.devices(target)[0]
    if jax.default_backend() != target:
        raise RuntimeError(f"JAX default backend must be {target}")
    cfg = ModelConfig()
    policy = FlowPolicy(
        obs_dim=plan["observation_dim"],
        action_dim=plan["action_dim"],
        config=cfg,
        rngs=nnx.Rngs(args.seed),
    )
    graph, state = nnx.split(policy)

    # Pass state as an argument so XLA cannot specialize on initial zero gates.
    def action(params, key, obs, n):
        return nnx.merge(graph, params).action(key, obs[None], n)[0]

    infer = jax.jit(action, static_argnums=3)
    rng = np.random.default_rng(args.seed)
    observations = rng.standard_normal(
        (args.warmup + args.repeats, plan["observation_dim"]), dtype=np.float32
    )
    np.save(output / "observations.npy", observations)
    keys = jax.random.split(
        jax.random.fold_in(jax.random.key(args.seed), 2), len(observations)
    )
    keys = list(keys)
    observations = [jax.device_put(obs, device) for obs in observations]
    jax.block_until_ready((state, keys, observations))

    def call(key, obs, n):
        return jax.block_until_ready(infer(state, key, obs, n))

    rows = []
    for n, progress in timing.profile_steps(args.sampling_steps, args.repeats):
        samples = []
        for i, (key, obs) in enumerate(zip(keys, observations, strict=True)):
            result, elapsed = timing.timed_call(call, key, obs, n)
            actions = np.asarray(jax.device_get(result))
            if (
                actions.shape != (cfg.action_chunk_size, plan["action_dim"])
                or actions.dtype != np.float32
                or not np.isfinite(actions).all()
            ):
                raise ValueError("Invalid native KINETIX action chunk")
            if i == 0:
                first_ms = elapsed
            if i >= args.warmup:
                samples.append(elapsed)
                progress.advance(f"s={n}")
        row = dict(
            sampling_steps=n, first_call_ms=first_ms, **timing.summarize_ms(samples)
        )
        rows.append(row)
    plan.update(
        architecture=asdict(cfg),
        parameter_count=sum(x.size for x in jax.tree.leaves(state)),
    )
    device_info = dict(
        backend=device.platform,
        name=device.device_kind,
        jax=jax.__version__,
        flax=flax.__version__,
        power_mode=args.power_mode,
        selector=os.environ.get("CUDA_VISIBLE_DEVICES") if not args.cpu else None,
    )
    timing.save_profile(output, args, plan, device_info, rows)


def main(argv=None):
    return timing.run_cli(parser(), measure, "kinetix", argv)


if __name__ == "__main__":
    raise SystemExit(main())
