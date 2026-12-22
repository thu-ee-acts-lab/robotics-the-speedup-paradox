"""Measure DynamicVLA model forward latency on prepared DOM windows."""

import json
import shutil
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from robotics_bench import measurement as timing  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamicvla_dom.studies.latency import (  # noqa: E402
    init_timing_policy,
    load_windows,
    measure_steps,
)
from robotics_bench.dynamic.dynamicvla_dom.engine import DynamicVLAEngine  # noqa: E402


def parser():
    cli, measure = timing.profile_parser(__doc__, steps=[1, 2, 5, 10])
    measure.add_argument(
        "--checkpoint",
        type=Path,
        help="Opt into trained weights instead of the built-in random-initialized DOM network",
    )
    measure.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="Captured DOM window NPZ files with JSON sidecars",
    )
    measure.add_argument(
        "--rotation", choices=("euler", "rotvec", "quat"), default="euler"
    )
    return cli


def measure(args):
    model_dir = (
        args.checkpoint.expanduser()
        if args.checkpoint
        else Path(__file__).parent / "architecture"
    )
    paths = [p.expanduser() for p in args.input]
    windows, inputs = load_windows(model_dir, paths)
    config = json.loads((model_dir / "config.json").read_text())
    workload = timing.workload(
        args,
        forward_path="VLAFlowMatching.sample_actions",
        weights="checkpoint" if args.checkpoint else "random_init_timing_only",
        checkpoint=model_dir.name if args.checkpoint else None,
        chunk_size=config["chunk_size"],
        rotation=args.rotation,
        inputs=inputs,
    )
    output = timing.prepare_output(args, workload)
    if output is None:
        return
    device = timing.torch_device(args)
    engine = DynamicVLAEngine(
        model_dir,
        rotation=args.rotation,
        seed=args.seed,
        num_steps=args.sampling_steps[0],
        virtual=True,
    )
    try:
        if args.checkpoint:
            engine.load()
        else:
            init_timing_policy(engine)
        model = engine.policy.model
        engine_dim = engine.policy.config.max_action_dim
        precision = {
            k: str(next(getattr(model, k).parameters()).dtype)
            for k in (
                "vlm_with_expert",
                "state_proj",
                "action_in_proj",
                "action_out_proj",
            )
        }
        rows = measure_steps(
            engine,
            windows,
            args.sampling_steps,
            warmup=args.warmup,
            repeats=args.repeats,
            seed=args.seed,
        )
    finally:
        engine.close()
    workload["native_dtypes"] = precision
    workload["output_shape"] = [1, workload["chunk_size"], engine_dim]
    copies = output / "inputs"
    copies.mkdir()
    for index, path in enumerate(paths):
        shutil.copyfile(path, copies / f"{index}.npz")
        shutil.copyfile(path.with_suffix(".json"), copies / f"{index}.json")
    timing.save_profile(output, args, workload, device, rows)


def main(argv=None):
    return timing.run_cli(parser(), measure, "dynamicvla_dom", argv)


if __name__ == "__main__":
    raise SystemExit(main())
