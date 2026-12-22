"""Measure the native FP32 KINETIX FlowPolicy with random parameters and no physics."""

import argparse
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from robotics_bench.case_run import utc_now, write_json  # noqa: E402
from robotics_bench.measurement import summarize_ms, timed_call  # noqa: E402


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    target = cli.add_mutually_exclusive_group()
    target.add_argument("--cpu", action="store_true")
    target.add_argument(
        "--gpu", help="Expose one GPU by index (default: first visible)"
    )
    cli.add_argument("--sampling-steps", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--warmup", type=int, default=5)
    cli.add_argument("--repeats", type=int, default=100)
    cli.add_argument("--profile-id", required=True)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--dry-run", action="store_true")
    return cli


def benchmark(args, plan, output):
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["JAX_PLATFORMS"] = "cpu" if args.cpu else "cuda"
    import flax
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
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
    jax.block_until_ready((state, keys))

    def call(key, obs, n):
        result = infer(state, key, jnp.asarray(obs), n)
        return np.asarray(jax.device_get(result))

    rows = []
    for n in args.sampling_steps:
        samples = []
        for i, (key, obs) in enumerate(zip(keys, observations, strict=True)):
            actions, elapsed = timed_call(call, key, obs, n)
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
        row = dict(sampling_steps=n, first_call_ms=first_ms, **summarize_ms(samples))
        print(
            f"s={n}  median={row['median_ms']:.4f} ms  p95={row['p95_ms']:.4f} ms",
            flush=True,
        )
        rows.append(row)
    write_json(
        output / "manifest.json",
        dict(
            **plan,
            measured_at=utc_now(),
            jax=jax.__version__,
            flax=flax.__version__,
            backend=device.platform,
            device=device.device_kind,
            model=asdict(cfg),
            parameter_count=sum(x.size for x in jax.tree.leaves(state)),
        ),
    )
    write_json(output / "measurements.json", rows)
    with (output / "latency.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["profile_id", "sampling_steps", "latency_ms"])
        for row in rows:
            writer.writerow([args.profile_id, row["sampling_steps"], row["median_ms"]])


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if not args.profile_id.strip():
        cli.error("Provide a nonempty profile ID")
    if args.warmup < 1 or args.repeats < 3 or not 0 <= args.seed < 2**32:
        cli.error("Use warmup >= 1, repeats >= 3, and a uint32 seed")
    if min(args.sampling_steps) < 1 or len(set(args.sampling_steps)) != len(
        args.sampling_steps
    ):
        cli.error("Use unique positive step counts")
    plan = dict(
        case_id="kinetix",
        profile_id=args.profile_id,
        weights="random_init_timing_only",
        scope="host_observation_to_host_action_chunk",
        observation_dim=679,
        action_dim=6,
        batch=1,
        dtype="float32",
        seed=args.seed,
        warmup=args.warmup,
        repeats=args.repeats,
        sampling_steps=args.sampling_steps,
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    output = args.output_dir.expanduser()
    output.mkdir(parents=True)
    benchmark(args, plan, output)


if __name__ == "__main__":
    main()
