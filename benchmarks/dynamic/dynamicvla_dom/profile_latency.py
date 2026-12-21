"""Measure synchronized DynamicVLA policy latency for DOM virtual replay."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks/dynamic")]

from dynamicvla_dom.studies.latency import load_windows, measure_steps  # noqa: E402
from robotics_bench.case_run import utc_now, write_json  # noqa: E402
from robotics_bench.dynamic.dynamicvla_dom.engine import DynamicVLAEngine  # noqa: E402


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(dest="command", required=True)
    measure = commands.add_parser(
        "measure", help="Time one GPU and power setting", allow_abbrev=False
    )
    measure.add_argument("--checkpoint", type=Path, required=True)
    measure.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="Captured DOM window NPZ files with JSON sidecars",
    )
    measure.add_argument("--output-dir", type=Path, required=True)
    measure.add_argument(
        "--profile-id", required=True, help="Device and power setting label"
    )
    measure.add_argument(
        "--gpu", help="Set CUDA_VISIBLE_DEVICES (default: use the first visible GPU)"
    )
    measure.add_argument(
        "--power-mode", help="Operator-reported power setting, e.g. 30W"
    )
    measure.add_argument(
        "--rotation", choices=("euler", "rotvec", "quat"), default="euler"
    )
    measure.add_argument("--sampling-steps", nargs="+", type=int, default=[1, 2, 5, 10])
    measure.add_argument(
        "--warmup", type=int, default=5, help="Untimed passes per step count"
    )
    measure.add_argument(
        "--repeats",
        type=int,
        default=21,
        help="Timed passes over all windows per step count",
    )
    measure.add_argument("--seed", type=int, default=42)
    measure.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the input windows without loading weights, using CUDA or writing results",
    )
    return cli


def capture(args, windows):
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A visible CUDA GPU is required for measurement")
    torch.set_num_threads(1)
    device = dict(
        gpu=torch.cuda.get_device_name(0),
        selector=os.environ.get("CUDA_VISIBLE_DEVICES"),
        power_mode=args.power_mode,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cpu_threads=torch.get_num_threads(),
    )
    engine = DynamicVLAEngine(
        args.checkpoint,
        rotation=args.rotation,
        seed=args.seed,
        num_steps=args.sampling_steps[0],
        virtual=True,
    )
    try:
        engine.load()
        model = engine.policy.model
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
    return device, precision, rows


def write_table(output, profiles):
    with (output / "latency.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["profile_id", "sampling_steps", "latency_ms"])
        for name, rows in profiles.items():
            for row in rows:
                writer.writerow([name, row["sampling_steps"], row["median_ms"]])


def measure(args):
    steps = args.sampling_steps
    if min(steps) < 1 or len(set(steps)) != len(steps):
        raise ValueError("Use distinct positive sampling steps")
    if args.warmup < 1 or args.repeats < 3 or not 0 <= args.seed < 2**32:
        raise ValueError("Use warmup >= 1, repeats >= 3 and a uint32 seed")
    if not args.profile_id.strip():
        raise ValueError("Provide a nonempty --profile-id")
    args.checkpoint = args.checkpoint.expanduser()
    paths = [p.expanduser() for p in args.input]
    windows, inputs = load_windows(args.checkpoint, paths)
    workload = dict(
        scope="raw_cpu_window_to_absolute_cpu_chunk",
        sampling_steps=steps,
        rotation=args.rotation,
        seed=args.seed,
        warmup=args.warmup,
        repeats=args.repeats,
        inputs=inputs,
    )
    if args.dry_run:
        print(json.dumps(workload, indent=2))
        return
    output = args.output_dir.expanduser()
    output.mkdir(parents=True, exist_ok=False)
    device, precision, rows = capture(args, windows)
    workload["native_dtypes"] = precision
    workload["checkpoint"] = args.checkpoint.name
    workload["chunk_size"] = json.loads((args.checkpoint / "config.json").read_text())[
        "chunk_size"
    ]
    copies = output / "inputs"
    copies.mkdir()
    for index, path in enumerate(paths):
        shutil.copyfile(path, copies / f"{index}.npz")
        shutil.copyfile(path.with_suffix(".json"), copies / f"{index}.json")
    write_json(
        output / "manifest.json",
        dict(
            case_id="dynamicvla_dom",
            profile_id=args.profile_id,
            device=device,
            workload=workload,
            measured_at=utc_now(),
            timing="perf_counter_ns_cuda_synchronized",
        ),
    )
    write_json(output / "measurements.json", rows)
    write_table(output, {args.profile_id: rows})
    for row in rows:
        print(
            f"{args.profile_id}  s={row['sampling_steps']}  n={len(row['samples_ms'])}  median={row['median_ms']:.3f} ms  p95={row['p95_ms']:.3f} ms"
        )


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        measure(args)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
