#!/usr/bin/env python3
"""Measure owned policy inference and validate actions.

Timing starts from a prepared CPU observation and ends with a CPU action chunk.
Model load, packing, compilation, graph capture and warmup are excluded and
reported separately. The simulator is not part of this inference timing domain.
"""

from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[1]
for _path in (str(ROOT / "src"), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
import dom  # noqa: E402
from breakdown import document, summarize  # noqa: E402
from robotics_bench.optimizations.config import (  # noqa: E402
    measurement_configurations,
)
from robotics_bench.optimizations.cosmos.progressive import cosmos_tier_variants  # noqa: E402
from robotics_bench.optimizations.entry import add_arguments, configuration  # noqa: E402


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--case",
        choices=("pi05_libero", "cosmos_libero", "cosmos_robocasa", "dynamicvla_dom"),
        required=True,
    )
    p.add_argument("--input", type=Path, required=True)
    p.add_argument(
        "--task", help="Instruction. DOM defaults to each input's JSON task."
    )
    p.add_argument("--metadata", type=Path, help="DOM JSON sidecar for --input")
    p.add_argument("--profile-id", help="DOM hardware label for latency.csv")
    p.add_argument("--rotation", choices=("euler", "rotvec", "quat"), default="euler")
    p.add_argument(
        "--dom-native",
        action="store_true",
        help="Time the unmodified DOM policy at its loaded precision only",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument(
        "--cudnn-benchmark",
        action="store_true",
        help="Enable cuDNN search before model loading for this whole process/cohort",
    )
    p.add_argument(
        "--ablate-shared",
        action="store_true",
        help="Allow shared-switch ablations and measure a BF16 reference for each shared configuration",
    )
    add_arguments(p, include_runtime=False)
    p.add_argument(
        "--progressive-sweep",
        action="store_true",
        help="Cosmos appendix-inspired W8A8-to-W4A4 tier sweep",
    )
    p.add_argument(
        "--progressive-tiers",
        type=int,
        choices=range(11),
        nargs="+",
        help="Subset of tiers; requires --progressive-sweep",
    )
    p.add_argument(
        "--variants",
        type=Path,
        help="Measure explicit variant configurations in one loaded-model cohort",
    )
    p.add_argument("--steps", "--sampling-steps", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validation-seed", action="append", type=int)
    p.add_argument("--validation-input", action="append", type=Path, default=[])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument(
        "--profile",
        action="store_true",
        help="Collect a separate diagnostic CUDA trace after clean timings",
    )
    for name in (
        "checkpoint",
        "tokenizer",
        "cosmos-source",
        "dataset-stats",
        "text-embeddings",
        "vae-checkpoint",
    ):
        p.add_argument("--" + name, type=Path)
    return p


def resource(args, name, variable):
    value = getattr(args, name) or os.environ.get(variable)
    if not value:
        raise ValueError(f"Provide --{name.replace('_', '-')} or ${variable}")
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def cosmos_engine_options(args):
    suite = args.case.removeprefix("cosmos_")
    if suite not in ("libero", "robocasa"):
        raise ValueError("Expected a Cosmos inference case")
    prefix = "ROBOTICS_COSMOS" + ("_ROBOCASA" if suite == "robocasa" else "")
    return {
        "source": resource(args, "cosmos_source", "ROBOTICS_COSMOS_SOURCE"),
        **{
            key: resource(args, key, prefix + "_" + key.upper())
            for key in (
                "checkpoint",
                "dataset_stats",
                "text_embeddings",
                "vae_checkpoint",
            )
        },
        "suite": suite,
        "action_horizon": 32 if suite == "robocasa" else 16,
        "num_inference_steps": args.steps or 5,
    }


def load_runner(args, output):
    if args.case == "dynamicvla_dom":
        return dom.load_runner(args)
    if args.case == "pi05_libero":
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from robotics_bench.models.pi05.modeling_pi05 import PI05Policy
        from robotics_bench.optimizations.pi05 import optimize_pi05

        checkpoint = resource(args, "checkpoint", "ROBOTICS_CHECKPOINT")
        tokenizer = resource(args, "tokenizer", "ROBOTICS_TOKENIZER")
        cfg = PreTrainedConfig.from_pretrained(str(checkpoint))
        cfg.compile_model = False
        cfg.device = "cuda"
        cfg.n_action_steps = 5
        cfg.num_inference_steps = args.steps or 10
        policy = (
            PI05Policy.from_pretrained(str(checkpoint), config=cfg).eval().to("cuda")
        )
        pre, post = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=str(checkpoint),
            preprocessor_overrides={
                "device_processor": {"device": "cuda"},
                "rename_observations_processor": {"rename_map": {}},
                "tokenizer_processor": {"tokenizer_name": str(tokenizer)},
            },
        )

        def call(observation, task, seed):
            batch = {k: torch.from_numpy(v.copy()) for k, v in observation.items()}
            batch["task"] = [task]
            return post(policy.predict_action_chunk(pre(batch))).cpu().numpy()

        return (
            call,
            lambda c: optimize_pi05(policy.model, c),
            lambda: None,
            {
                "checkpoint": str(checkpoint),
                "steps": cfg.num_inference_steps,
                "horizon": cfg.chunk_size,
                "runtime": "owned",
            },
        )
    from robotics_bench.static.engines.cosmos import CosmosEngine
    from robotics_bench.models.cosmos.runtime import bind_owned_runtime
    from robotics_bench.optimizations.cosmos import optimize_cosmos

    options = cosmos_engine_options(args)
    engine = CosmosEngine(**options)
    engine.load([args.task], output / "checkpoint-load.json")
    bindings = bind_owned_runtime(engine._model)
    from robotics_bench.models.cosmos import cosmos_utils

    engine._backend.utils = cosmos_utils
    engine.reset(("inference_benchmark", 0))
    return (
        engine.infer_chunk,
        lambda c: optimize_cosmos(engine._model, c),
        engine.close,
        {
            "checkpoint": str(options["checkpoint"]),
            "steps": args.steps or 5,
            "horizon": engine.action_horizon,
            "suite": engine.suite,
            "image_keys": list(engine.image_keys),
            "runtime": "owned",
            "owned_bindings": bindings,
        },
    )


def main(argv=None):
    args = parser().parse_args(argv)
    if (
        args.repeats < 3
        or args.warmup < 1
        or args.seed < 0
        or (args.steps is not None and args.steps < 1)
    ):
        raise ValueError(
            "Require repeats>=3, warmup>=1, nonnegative seed and positive steps"
        )
    is_dom = args.case == "dynamicvla_dom"
    if not is_dom and (args.metadata or args.profile_id or args.rotation != "euler"):
        raise ValueError(
            "--metadata, --profile-id and --rotation apply only to dynamicvla_dom"
        )
    if not is_dom and not args.task:
        raise ValueError("--task is required for this case")
    config = configuration(args, model=args.case.split("_")[0])
    variants = json.loads(args.variants.read_text()) if args.variants else None
    if args.progressive_tiers is not None and not args.progressive_sweep:
        raise ValueError("--progressive-tiers requires --progressive-sweep")
    if args.progressive_sweep:
        if args.case != "cosmos_libero" or args.variants:
            raise ValueError(
                "Progressive sweep is a Cosmos LIBERO protocol and cannot be combined with --variants"
            )
        variants = cosmos_tier_variants(config, args.progressive_tiers)
    configurations = measurement_configurations(
        config, variants, allow_shared_variants=args.ablate_shared
    )
    dom_baseline = (
        is_dom and not config.enabled and config.precision == "bf16" and not variants
    )
    if args.dom_native and not dom_baseline:
        raise ValueError("--dom-native requires dynamicvla_dom without optimizations")
    if dom_baseline:
        configurations = [("original", config)]
    if is_dom:
        for _, current in configurations:
            current.validate_for_model("dynamicvla")
            if set(current.scopes) - {"text", "expert"}:
                raise ValueError("DynamicVLA supports only text and expert scopes")

    def describe(current):
        return {"precision": "native"} if args.dom_native else current.to_dict()

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        CUDA_VISIBLE_DEVICES=args.gpu,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_MODE="disabled",
    )

    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    input_paths = [
        path.expanduser().resolve() for path in [args.input, *args.validation_input]
    ]
    if is_dom:
        args.checkpoint = resource(args, "checkpoint", "ROBOTICS_DYNAMICVLA_CHECKPOINT")
        inputs, windows = dom.load_inputs(
            input_paths, args.checkpoint, args.task, args.metadata
        )
        args.task = windows[0]["task"]
    else:
        inputs = []
        for path in input_paths:
            with np.load(path, allow_pickle=False) as data:
                inputs.append({k: data[k] for k in data.files})
    metadata = {
        "case": args.case,
        "config": describe(config),
        "configurations": [{"id": name, **describe(c)} for name, c in configurations],
        "task": args.task,
        "input_paths": [str(path) for path in input_paths],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": {
            key: getattr(torch.backends.cudnn, key, None)
            for key in (
                "enabled",
                "benchmark",
                "benchmark_limit",
                "deterministic",
                "allow_tf32",
            )
        },
        "gpu": torch.cuda.get_device_name(0),
        "gpu_selector": args.gpu,
        "gpu_uuid": str(
            getattr(torch.cuda.get_device_properties(0), "uuid", "unavailable")
        ),
        "cpu_threads": torch.get_num_threads(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "validation_seeds": list(
            dict.fromkeys(args.validation_seed or [args.seed, 0, 195])
        ),
        "status": "running",
    }
    if is_dom:
        metadata["windows"] = windows
        metadata["profile_id"] = args.profile_id or metadata["gpu"]
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    call = apply = close = None
    records = []
    profiles = []
    precision_references = {}
    try:
        start = time.perf_counter()
        call, apply, close, model_info = load_runner(args, output)
        metadata.update(model=model_info, load_seconds=time.perf_counter() - start)
        reference = []
        for name, current in configurations:
            start = time.perf_counter()
            with apply(current) as coverage:
                with torch.inference_mode():
                    for _ in range(args.warmup):
                        torch.manual_seed(args.seed)
                        call(inputs[0], args.task, args.seed)
                    torch.cuda.synchronize()
                    preparation = time.perf_counter() - start
                    samples = []
                    for _ in range(args.repeats):
                        torch.manual_seed(args.seed)
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        call(inputs[0], args.task, args.seed)
                        torch.cuda.synchronize()
                        samples.append((time.perf_counter() - start) * 1000)
                    exact = True
                    error = 0.0
                    squared = 0.0
                    count = 0
                    checks = []
                    validation_actions = []
                    for index, observation in enumerate(inputs):
                        for seed in metadata["validation_seeds"]:
                            torch.manual_seed(seed)
                            actual = call(observation, args.task, seed)
                            validation_actions.append(actual.copy())
                            if name == "original":
                                reference.append(actual.copy())
                            expected = reference[len(checks)]
                            if (
                                actual.shape != expected.shape
                                or not np.isfinite(actual).all()
                            ):
                                raise ValueError("Invalid action output")
                            difference = actual.astype(np.float64) - expected.astype(
                                np.float64
                            )
                            local_exact = bool(np.array_equal(actual, expected))
                            local_error = float(np.max(np.abs(difference)))
                            exact &= local_exact
                            error = max(error, local_error)
                            squared += float(np.sum(difference * difference))
                            count += actual.size
                            checks.append(
                                {
                                    "input": index,
                                    "seed": seed,
                                    "exact": local_exact,
                                    "max_abs": local_error,
                                }
                            )
                    record = {
                        "id": name,
                        "precision": "native"
                        if args.dom_native
                        else current.precision_label,
                        "switches": list(current.enabled),
                        "scopes": [] if args.dom_native else list(current.scopes),
                        "tactic": current.tactic,
                        "quant_tier": current.quant_tier,
                        "samples_ms": samples,
                        "median_ms": float(np.median(samples)),
                        "exact": exact,
                        "max_abs": error,
                        "rmse": float(np.sqrt(squared / count)),
                        "checks": checks,
                        "preparation_seconds": preparation,
                        "coverage": deepcopy(coverage),
                        "recorded_at": datetime.now(timezone.utc).isoformat(),
                    }
                    if is_dom:
                        record["p95_ms"] = float(np.percentile(samples, 95))
                    signature = (
                        current.precision,
                        current.scopes if current.precision != "bf16" else (),
                        current.quant_tier,
                    )
                    numerical_id, numerical_actions = precision_references.setdefault(
                        signature, (name, validation_actions)
                    )
                    record["same_precision_reference"] = {
                        "id": numerical_id,
                        "exact": all(
                            np.array_equal(a, b)
                            for a, b in zip(validation_actions, numerical_actions)
                        ),
                        "max_abs": max(
                            float(
                                np.max(
                                    np.abs(a.astype(np.float64) - b.astype(np.float64))
                                )
                            )
                            for a, b in zip(validation_actions, numerical_actions)
                        ),
                    }
                    np.savez_compressed(
                        output / (name + "-validation-actions.npz"),
                        **{f"check_{i}": a for i, a in enumerate(validation_actions)},
                    )
                    record["speedup_vs_baseline"] = (
                        records[0]["median_ms"] / record["median_ms"]
                        if records
                        else 1.0
                    )
                    if args.profile:
                        # Validation may have changed the captured signature.
                        # Rewarm the measured input before diagnostic collection.
                        torch.manual_seed(args.seed)
                        call(inputs[0], args.task, args.seed)
                        torch.cuda.synchronize()
                        torch.manual_seed(args.seed)
                        with torch.profiler.profile(
                            activities=[
                                torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA,
                            ],
                            record_shapes=True,
                        ) as prof:
                            call(inputs[0], args.task, args.seed)
                            torch.cuda.synchronize()
                        prof.export_chrome_trace(str(output / (name + "-trace.json")))
                        profiles.append(
                            summarize(
                                json.loads(
                                    (output / (name + "-trace.json")).read_text()
                                ),
                                name,
                            )
                        )
                        (output / (name + "-profile.txt")).write_text(
                            prof.key_averages().table(
                                sort_by="self_cuda_time_total", row_limit=40
                            )
                        )
                    records.append(record)
                    (output / "measurements.json").write_text(
                        json.dumps(records, indent=2) + "\n"
                    )
                    print(
                        json.dumps(
                            {
                                k: v
                                for k, v in record.items()
                                if k not in ("coverage", "checks")
                            }
                        ),
                        flush=True,
                    )
        if profiles:
            breakdown = document(
                profiles,
                [r["id"] + "-trace.json" for r in records],
                args.case + " measured GPU work",
            )
            (output / "profile-breakdown.json").write_text(
                json.dumps(breakdown, indent=2) + "\n"
            )
        if is_dom:
            dom.write_latencies(
                output / "latency.csv",
                metadata["profile_id"],
                model_info["steps"],
                records,
            )
        metadata["status"] = "completed"
    except BaseException as error:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if close is not None:
            close()
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
