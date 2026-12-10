"""Run PI0.5 on LIBERO (sync or paper_async) via external evaluator bridge."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import importlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from robotics_bench.optimizations.entry import (  # noqa: E402
    add_arguments,
    configuration,
    from_dict,
    owned_pi05_factory,
)
from robotics_bench.protocols.case_run import egl_index, write_json  # noqa: E402
from robotics_bench.protocols.paper_async import paper_async_contract  # noqa: E402

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--sim-source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument(
        "--libero-config-dir", type=Path, default=Path.home() / ".libero"
    )
    add_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", help="Physical GPU index or UUID")
    parser.add_argument("--suite", choices=SUITES, default="libero_object")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-seed", type=int, default=0)
    parser.add_argument("--n-action-steps", type=int, default=5)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--schedule", choices=("sync", "paper_async"))
    parser.add_argument("--overlap-actions", type=int, default=0)
    parser.add_argument(
        "--compile-model",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-fps", type=float, default=30.0)
    parser.add_argument("--paper-action-time-ms", type=float, default=1000.0 / 30.0)
    parser.add_argument("--paper-inference-time-ms", type=float)
    parser.add_argument("--paper-inference-time-source")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def build_plan(args: argparse.Namespace) -> dict:
    output = args.output_dir.expanduser()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output directory already exists: {output}")
    if not args.dry_run and args.gpu is None:
        raise ValueError("Actual execution requires --gpu")
    if any(
        getattr(args, k) < 1
        for k in ("episodes", "batch_size", "n_action_steps", "num_inference_steps")
    ):
        raise ValueError(
            "episodes, batch_size, n_action_steps, and num_inference_steps must be >= 1"
        )
    if args.batch_size > args.episodes:
        raise ValueError("batch_size must not exceed episodes")
    if args.overlap_actions < 0 or args.seed < 0 or args.env_seed < 0:
        raise ValueError("overlap_actions, seed, and env_seed must be >= 0")
    if not math.isfinite(args.video_fps) or args.video_fps <= 0:
        raise ValueError("video_fps must be finite and positive")

    optimization = configuration(args)
    if (
        optimization.enabled or optimization.precision != "bf16"
    ) and args.compile_model:
        raise ValueError("Owned optimizations require --no-compile-model")

    resources = {}
    for name in ("sim_source", "checkpoint", "tokenizer", "libero_config_dir"):
        path = getattr(args, name).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(
                f"Missing required path --{name.replace('_', '-')}: {path}"
            )
        resources[name] = str(path)

    schedule = args.schedule or ("paper_async" if args.overlap_actions > 0 else "sync")
    options = {
        "suite": args.suite,
        "episodes": args.episodes,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "env_seed": args.env_seed,
        "n_action_steps": args.n_action_steps,
        "num_inference_steps": args.num_inference_steps,
        "schedule": schedule,
        "overlap_actions": args.overlap_actions,
        "delay_state_with_observation": True,
        "compile_model": args.compile_model,
        "model_runtime": args.model_runtime,
        "optimizations": optimization.to_dict(),
        "record_video": args.record_video,
        "video_fps": args.video_fps,
        "paper_action_time_ms": args.paper_action_time_ms,
        "paper_inference_time_ms": args.paper_inference_time_ms,
        "paper_inference_time_source": args.paper_inference_time_source,
    }
    upstream = {
        "policy.path": resources["checkpoint"],
        "output_dir": str(output.resolve()),
        "env.type": "libero",
        "env.task": options["suite"],
        "eval.n_episodes": options["episodes"],
        "eval.batch_size": options["batch_size"],
        "eval.runtime_stack": "lerobot",
        "eval.quant_ladder": "none",
        "eval.async_delay": options["overlap_actions"],
        "eval.action_quant": 1,
        "eval.delay_state_with_observation": True,
        "policy.device": "cuda",
        "policy.use_amp": False,
        "policy.compile_model": options["compile_model"],
        "policy.n_action_steps": options["n_action_steps"],
        "policy.num_inference_steps": options["num_inference_steps"],
        "seed": options["seed"],
        "num_gpus": 1,
    }
    return {
        "case_id": "pi05_libero",
        "output_dir": str(output.resolve()),
        "gpu": args.gpu,
        "resources": resources,
        "options": options,
        "paper_async": paper_async_contract(options),
        "upstream_arguments": [
            f"--{key}={str(val).lower() if isinstance(val, bool) else val}"
            for key, val in upstream.items()
        ],
    }


def execute(plan: dict) -> None:
    case_dir = str(Path(__file__).resolve().parent)
    if case_dir not in sys.path:
        sys.path.insert(0, case_dir)
    from libero_adapter import make_lerobot_libero_env

    output = Path(plan["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    options, resources = plan["options"], plan["resources"]
    manifest = {
        **plan,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / "case-manifest.json", manifest)
    write_json(output / "paper-async.json", plan["paper_async"])

    original_argv = sys.argv[:]
    original_path = sys.path[:]
    original_cwd = Path.cwd()
    original_env = os.environ.copy()
    evaluator = None
    original_env_factory = None

    try:
        os.environ.update(
            {
                "CUDA_VISIBLE_DEVICES": plan["gpu"],
                "MUJOCO_GL": "egl",
                "MUJOCO_EGL_DEVICE_ID": egl_index(plan["gpu"]),
                "TOKENIZERS_PARALLELISM": "false",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "LIBERO_CONFIG_PATH": resources["libero_config_dir"],
                "VLASH_PALIGEMMA_TOKENIZER": resources["tokenizer"],
                "VLASH_MAX_EPISODES_RENDERED": str(options["episodes"])
                if options["record_video"]
                else "0",
            }
        )
        sys.path.insert(0, resources["sim_source"])
        os.chdir(output)

        evaluator = importlib.import_module("vlash.eval_libero")
        original_env_factory = getattr(evaluator, "make_lerobot_libero_env", None)
        evaluator.make_lerobot_libero_env = make_lerobot_libero_env
        sys.argv = [
            str(Path(resources["sim_source"]) / "vlash/eval_libero.py"),
            *plan["upstream_arguments"],
        ]

        factory_ctx = (
            owned_pi05_factory(evaluator, from_dict(options["optimizations"]))
            if options["model_runtime"] == "owned"
            else nullcontext([])
        )
        with factory_ctx as optimization_reports:
            evaluator.main()
        manifest["optimization_reports"] = optimization_reports
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        write_json(
            output / "failure.json",
            {"error": manifest["error"], "traceback": traceback.format_exc()},
        )
        raise
    finally:
        if evaluator is not None and original_env_factory is not None:
            evaluator.make_lerobot_libero_env = original_env_factory
        os.environ.clear()
        os.environ.update(original_env)
        sys.argv = original_argv
        sys.path[:] = original_path
        os.chdir(original_cwd)
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "case-manifest.json", manifest)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args)
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    execute(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
