"""Run PI0.5 on LIBERO (sync or paper_async) via external evaluator bridge."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import importlib
import inspect
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from robotics_bench.optimizations.entry import (  # noqa: E402
    add_arguments,
    configuration,
    from_dict,
)
from robotics_bench.optimizations.pi05 import owned_pi05_factory  # noqa: E402
from robotics_bench.static.paper_async import (  # noqa: E402
    add_schedule_arguments,
    paper_async_contract,
    schedule_options,
)
from robotics_bench.case_run import run_context  # noqa: E402
from robotics_bench.progress import LedgerCounts, Progress, follow  # noqa: E402
from robotics_bench.static.lifecycle import static_environment  # noqa: E402
from robotics_bench.static.simulators.libero import LIBERO_SUITES as SUITES  # noqa: E402
from robotics_bench.static.simulators.libero_lerobot import (  # noqa: E402
    make_lerobot_libero_env,
)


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
    add_schedule_arguments(
        parser, execute_horizon=5, sampling_steps=10, action_time_ms=1000 / 30
    )
    parser.add_argument(
        "--compile-model",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-fps", type=float, default=30.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def build_plan(args: argparse.Namespace) -> dict:
    output = args.output_dir.expanduser()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output directory already exists: {output}")
    if not args.dry_run and args.gpu is None:
        raise ValueError("Actual execution requires --gpu")

    optimization = configuration(args)
    if (
        optimization.enabled or optimization.precision != "bf16"
    ) and args.compile_model:
        raise ValueError("Owned optimizations require --no-compile-model")

    resources = {
        name: str(getattr(args, name).expanduser().resolve())
        for name in ("sim_source", "checkpoint", "tokenizer", "libero_config_dir")
    }

    options = {
        "suite": args.suite,
        "episodes": args.episodes,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "env_seed": args.env_seed,
        **schedule_options(args),
        "compile_model": args.compile_model,
        "model_runtime": args.model_runtime,
        "optimizations": optimization.to_dict(),
        "record_video": args.record_video,
        "video_fps": args.video_fps,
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
        "policy.n_action_steps": options["execute_horizon"],
        "policy.num_inference_steps": options["sampling_steps"],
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
    output = Path(plan["output_dir"])
    options, resources = plan["options"], plan["resources"]
    env = static_environment(
        plan["gpu"], egl=True, libero_config_dir=resources["libero_config_dir"]
    )
    env.update(
        VLASH_PALIGEMMA_TOKENIZER=resources["tokenizer"],
        VLASH_MAX_EPISODES_RENDERED=str(options["episodes"])
        if options["record_video"]
        else "0",
    )
    with run_context(plan, env) as manifest:
        manifest["optimization_reports"] = _evaluate(
            output, options, resources, plan["upstream_arguments"]
        )


@contextmanager
def evaluator_progress(evaluator, output, episodes):
    """Count only active vector slots. The evaluator excludes padded episodes."""
    from unittest.mock import patch

    if not sys.stderr.isatty():
        yield
        return
    evaluate = getattr(evaluator, "eval_policy", None)
    signature = inspect.signature(evaluate) if evaluate is not None else None
    if signature is None or "progress_callback" not in signature.parameters:
        rows = LedgerCounts()
        with follow("pi0.5 LIBERO", episodes, lambda: rows(output / "episodes.jsonl")):
            yield
        return

    with Progress("pi0.5 LIBERO", episodes) as bar:

        def track(*args, **kwargs):
            call = signature.bind(*args, **kwargs)
            previous = call.arguments.get("progress_callback")

            def completed(n, *rest, **details):
                bar.update(bar.completed + n)
                if previous is not None:
                    return previous(n, *rest, **details)

            call.arguments["progress_callback"] = completed
            return evaluate(*call.args, **call.kwargs)

        with patch.object(evaluator, "eval_policy", track):
            yield


def _evaluate(output, options, resources, arguments):
    from unittest.mock import patch

    original_cwd = Path.cwd()
    source = resources["sim_source"]
    argv = [str(Path(source) / "vlash/eval_libero.py"), *arguments]
    try:
        os.chdir(output)
        with (
            patch.object(sys, "path", [source, *sys.path]),
            patch.object(sys, "argv", argv),
        ):
            evaluator = importlib.import_module("vlash.eval_libero")
            factory = (
                owned_pi05_factory(evaluator, from_dict(options["optimizations"]))
                if options["model_runtime"] == "owned"
                else nullcontext([])
            )
            with (
                patch.object(
                    evaluator,
                    "make_lerobot_libero_env",
                    make_lerobot_libero_env,
                    create=True,
                ),
                factory as reports,
                evaluator_progress(evaluator, output, options["episodes"]),
            ):
                evaluator.main()
            return reports
    finally:
        os.chdir(original_cwd)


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
