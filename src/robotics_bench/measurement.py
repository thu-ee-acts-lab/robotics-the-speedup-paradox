"""Shared options and result files for independent policy latency scripts."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import median, quantiles
import sys
from time import perf_counter_ns

from .case_run import utc_now, write_json
from .progress import Progress
from .summary import read_object


SCOPE = "model_forward"
TIMING = "perf_counter_ns_synchronized_wall"
SYNTHETIC_MODELS = (
    "cosmos_robocasa",
    "cosmos_libero",
    "cosmos_dit_robocasa",
    "cosmos_dit_libero",
    "pi05",
    "psi0",
    "psi0_sonic",
    "pir2",
    "pir2_dit_hit",
    "dynamicvla",
)
SYNTHETIC_PROTOCOLS = ("original", "lossless", "lossy")


def timed_call(fn, *args):
    """The caller must return a ready result, including any device synchronization."""
    start = perf_counter_ns()
    result = fn(*args)
    return result, (perf_counter_ns() - start) / 1e6


def cuda_forward(fn, *args):
    """Fence prepared inputs before timing, and device results before stopping."""
    import torch

    torch.cuda.synchronize()
    start = perf_counter_ns()
    result = fn(*args)
    torch.cuda.synchronize()
    return result, (perf_counter_ns() - start) / 1e6


def validate_counts(warmup, repeats, seed=0):
    for name, value, minimum in (
        ("warmup", warmup, 1),
        ("repeats", repeats, 3),
        ("seed", seed, 0),
    ):
        if type(value) is not int or not minimum <= value < 2**32:
            raise ValueError(f"Use a uint32 {name} >= {minimum}")


def _validate_samples(samples, count, source):
    if len(samples) != count or not all(
        type(x) in (int, float) and math.isfinite(x) and x > 0 for x in samples
    ):
        raise ValueError(f"Missing or invalid {source}")


def summarize_ms(samples):
    return {
        "samples_ms": samples,
        "median_ms": median(samples),
        "p95_ms": quantiles(samples, n=100, method="inclusive")[94],
    }


def profile_steps(steps, repeats):
    """Advance only after a measured sample has passed output checks."""
    with Progress("Forward", len(steps) * repeats) as progress:
        for n in steps:
            yield n, progress


def cuda_sweep(args, forward, output_shape):
    """Measure one complete forward per call, keeping validation outside the interval."""
    import torch

    rows = []
    with torch.inference_mode():
        for steps, progress in profile_steps(args.sampling_steps, args.repeats):
            samples = []
            for idx in range(args.warmup + args.repeats):
                output, elapsed = cuda_forward(forward, steps)
                if (
                    list(output.shape) != output_shape
                    or not torch.isfinite(output).all()
                ):
                    raise ValueError(
                        f"Invalid forward output at {steps} steps: {output.shape}"
                    )
                if idx == 0:
                    first_ms = elapsed
                if idx >= args.warmup:
                    samples.append(elapsed)
                    progress.advance(f"s={steps}")
            rows.append(
                dict(
                    sampling_steps=steps,
                    first_call_ms=first_ms,
                    **summarize_ms(samples),
                )
            )
    return rows


def profile_parser(description, *, steps, cpu=False):
    cli = argparse.ArgumentParser(description=description, allow_abbrev=False)
    commands = cli.add_subparsers(dest="command", required=True)
    measure = commands.add_parser(
        "measure", help="Time one device and power setting", allow_abbrev=False
    )
    measure.add_argument(
        "--profile-id", required=True, help="Device and power setting label"
    )
    measure.add_argument("--output-dir", type=Path, required=True)
    target = measure.add_mutually_exclusive_group()
    if cpu:
        target.add_argument(
            "--cpu", action="store_true", help="Use the CPU backend explicitly"
        )
    target.add_argument(
        "--gpu", help="Set CUDA_VISIBLE_DEVICES (default: first visible GPU)"
    )
    measure.add_argument("--power-mode", help="Operator-reported power setting")
    measure.add_argument("--sampling-steps", type=int, nargs="+", default=steps)
    measure.add_argument("--seed", type=int, default=42)
    measure.add_argument("--warmup", type=int, default=5)
    measure.add_argument("--repeats", type=int, default=21)
    measure.add_argument(
        "--dry-run",
        action="store_true",
        help="Print a plan without loading the model or writing results",
    )
    merge = commands.add_parser(
        "merge", help="Combine measured runs of the same workload", allow_abbrev=False
    )
    merge.add_argument("--runs", nargs="+", type=Path, required=True)
    merge.add_argument("--output-dir", type=Path, required=True)
    return cli, measure


def workload(
    args, *, forward_path, weights="random_init_timing_only", inputs=None, **options
):
    return dict(
        scope=SCOPE,
        forward_path=forward_path,
        weights=weights,
        sampling_steps=args.sampling_steps,
        seed=args.seed,
        warmup=args.warmup,
        repeats=args.repeats,
        batch=1,
        inputs=inputs or [{"source": "seeded_synthetic"}],
        **options,
    )


def prepare_output(args, plan):
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return None
    output = args.output_dir.expanduser()
    output.mkdir(parents=True, exist_ok=False)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1")
    return output


def torch_device(args):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A visible CUDA GPU is required for measurement")
    torch.set_num_threads(1)
    return dict(
        backend="cuda",
        name=torch.cuda.get_device_name(0),
        gpu=torch.cuda.get_device_name(0),
        selector=os.environ.get("CUDA_VISIBLE_DEVICES"),
        power_mode=args.power_mode,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cpu_threads=torch.get_num_threads(),
    )


def write_table(output, profiles):
    with (output / "latency.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["profile_id", "sampling_steps", "latency_ms"])
        for name, rows in profiles.items():
            for row in rows:
                writer.writerow([name, row["sampling_steps"], row["median_ms"]])


def save_profile(output, args, plan, device, rows):
    write_json(
        output / "manifest.json",
        dict(
            case_id=args.case_id,
            profile_id=args.profile_id,
            device=device,
            workload=plan,
            measured_at=utc_now(),
            timing=TIMING,
        ),
    )
    write_json(output / "measurements.json", rows)
    write_table(output, {args.profile_id: rows})
    for row in rows:
        print(
            f"{args.profile_id}  s={row['sampling_steps']}  n={len(row['samples_ms'])}  median={row['median_ms']:.3f} ms  p95={row['p95_ms']:.3f} ms"
        )


def _read_manifest(run, case_id):
    meta = read_object(run / "manifest.json")
    if meta.get("case_id", case_id) != case_id:
        raise ValueError(f"{run} belongs to a different case")
    if meta["workload"].get("scope") != SCOPE:
        raise ValueError(
            f"{run} is not a model-forward profile. Measure it again before merging."
        )
    return meta


def read_samples(run, work):
    """Validate each measured window and recompute statistics from raw samples."""
    rows = json.loads((run / "measurements.json").read_text())
    if [r["sampling_steps"] for r in rows] != work["sampling_steps"]:
        raise ValueError(f"Incomplete sampling grid in {run}")
    count = work["repeats"] * len(work["inputs"])
    for row in rows:
        samples = row["samples_ms"]
        _validate_samples(samples, count, f"samples in {run}")
        row.update(summarize_ms(samples))
    return rows


def profile_metrics(run, case_id, params, profile_id, power_mode):
    meta = _read_manifest(run, case_id)
    work = meta["workload"]
    if (
        meta.get("case_id") != case_id
        or meta["profile_id"] != profile_id
        or meta["device"]["power_mode"] != power_mode
        or meta["timing"] != TIMING
        or work["weights"] != "random_init_timing_only"
        or not work["inputs"]
    ):
        raise ValueError(f"Unexpected timing workload in {run}")
    for key, value in params.items():
        if (
            key == "attn_backend"
            and value == "auto"
            and work[key] in ("torch", "transformer_engine")
        ):
            continue
        if work[key] != value:
            raise ValueError(f"{run}: timing manifest disagrees on {key}")
    rows = read_samples(run, work)
    with (run / "latency.csv").open(newline="") as stream:
        replay = [
            (r["profile_id"], int(r["sampling_steps"]), float(r["latency_ms"]))
            for r in csv.DictReader(stream)
        ]
    if replay != [(profile_id, r["sampling_steps"], r["median_ms"]) for r in rows]:
        raise ValueError(f"Replay CSV disagrees with raw samples in {run}")
    return [
        dict(
            sampling_steps=r["sampling_steps"],
            samples=len(r["samples_ms"]),
            median_ms=r["median_ms"],
            p95_ms=r["p95_ms"],
        )
        for r in rows
    ]


def merge(args):
    """Recompute every replay value from the original samples, never from a CSV."""
    runs = [p.expanduser() for p in args.runs]
    profiles, sources = {}, []
    for run in runs:
        meta = _read_manifest(run, args.case_id)
        name = meta["profile_id"]
        if name in profiles:
            raise ValueError(f"Duplicate profile ID: {name}")
        work = meta["workload"]
        if sources and work != sources[0]["workload"]:
            raise ValueError(f"Different workloads in {run} and {runs[0]}")
        if run != runs[0] and (runs[0] / "inputs").is_dir():
            for i in range(len(work["inputs"])):
                relative = Path("inputs") / f"{i}.npz"
                if (run / relative).read_bytes() != (runs[0] / relative).read_bytes():
                    raise ValueError(f"Different observation window {i} in {run}")
        profiles[name] = read_samples(run, work)
        sources.append(meta)
    output = args.output_dir.expanduser()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "sources.json", sources)
    write_json(output / "measurements.json", profiles)
    write_table(output, profiles)
    print(f"Combined {len(profiles)} measured profiles in {output}")


def synthetic_metrics(run, params):
    data = read_object(run / "summary.json")
    rows = data["results"]
    if (
        data["model"] != params["model"]
        or data["weights"] != "random_init_timing_only"
        or data["workload"] != params
        or [r["id"] for r in rows] != data["variant_ids"]
        or len(set(data["variant_ids"])) != len(rows)
        or {r["protocol"] for r in rows} != set(params["protocols"])
    ):
        raise ValueError(f"Incomplete or mismatched synthetic benchmark in {run}")
    results = []
    for row in rows:
        result = dict(id=row["id"], protocol=row["protocol"], samples=params["repeats"])
        for domain in ("wall", "gpu"):
            samples = row[f"{domain}_samples_ms"]
            _validate_samples(samples, params["repeats"], f"{domain} samples in {run}")
            result[f"{domain}_median_ms"] = median(samples)
        results.append(result)
    return results


def run_cli(parser, measure, case_id, argv):
    args = parser.parse_args(argv)
    args.case_id = case_id
    try:
        if args.command == "merge":
            merge(args)
            return 0
        steps = args.sampling_steps
        if min(steps) < 1 or len(set(steps)) != len(steps):
            raise ValueError("Use distinct positive sampling steps")
        validate_counts(args.warmup, args.repeats, args.seed)
        if not args.profile_id.strip():
            raise ValueError("Provide a nonempty --profile-id")
        measure(args)
    except (ValueError, RuntimeError, OSError, KeyError, ImportError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0
