"""Measure synchronized DynamicVLA policy latency for DOM virtual replay."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks/dynamic")]

from dynamicvla_dom.studies.latency import (  # noqa: E402
    init_timing_policy,
    load_windows,
    measure_steps,
)
from robotics_bench.case_run import utc_now, write_json  # noqa: E402
from robotics_bench.dynamic.dynamicvla_dom.engine import DynamicVLAEngine  # noqa: E402


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(dest="command", required=True)
    measure = commands.add_parser(
        "measure", help="Time one GPU and power setting", allow_abbrev=False
    )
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
    combine = commands.add_parser(
        "merge", help="Build one replay CSV from measured runs", allow_abbrev=False
    )
    combine.add_argument("--runs", type=Path, nargs="+", required=True)
    combine.add_argument("--output-dir", type=Path, required=True)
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
        args.model_dir,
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
    args.model_dir = (
        args.checkpoint.expanduser()
        if args.checkpoint
        else Path(__file__).parent / "architecture"
    )
    paths = [p.expanduser() for p in args.input]
    windows, inputs = load_windows(args.model_dir, paths)
    workload = dict(
        scope="raw_cpu_window_to_absolute_cpu_chunk",
        weights="checkpoint" if args.checkpoint else "random_init_timing_only",
        checkpoint=args.model_dir.name if args.checkpoint else None,
        chunk_size=json.loads((args.model_dir / "config.json").read_text())[
            "chunk_size"
        ],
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


def merge(args):
    """Recompute every replay value from the original samples, never from a CSV."""
    runs = [p.expanduser() for p in args.runs]
    profiles, sources = {}, []
    for run in runs:
        meta = json.loads((run / "manifest.json").read_text())
        name = meta["profile_id"]
        if name in profiles:
            raise ValueError(f"Duplicate profile ID: {name}")
        work = meta["workload"]
        if sources and work != sources[0]["workload"]:
            raise ValueError(f"Different workloads in {run} and {runs[0]}")
        if run != runs[0]:
            for i in range(len(work["inputs"])):
                relative = Path("inputs") / f"{i}.npz"
                if (run / relative).read_bytes() != (runs[0] / relative).read_bytes():
                    raise ValueError(f"Different observation window {i} in {run}")
        rows = json.loads((run / "measurements.json").read_text())
        if [r["sampling_steps"] for r in rows] != work["sampling_steps"]:
            raise ValueError(f"Incomplete sampling grid in {run}")
        for row in rows:
            samples = row["samples_ms"]
            if len(samples) != work["repeats"] * len(work["inputs"]) or not all(
                math.isfinite(x) and x > 0 for x in samples
            ):
                raise ValueError(f"Missing or invalid samples in {run}")
            row["median_ms"] = median(samples)
        profiles[name] = rows
        sources.append(meta)
    output = args.output_dir.expanduser()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "sources.json", sources)
    write_json(output / "measurements.json", profiles)
    write_table(output, profiles)
    print(f"Combined {len(profiles)} measured profiles in {output}")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "measure":
            measure(args)
        else:
            merge(args)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
