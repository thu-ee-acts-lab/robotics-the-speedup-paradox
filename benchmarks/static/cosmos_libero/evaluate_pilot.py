"""Run a matched synchronous Cosmos LIBERO quantization pilot in one process."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from robotics_bench.engines.cosmos import (  # noqa: E402
    CosmosEngine,
    resolve_cosmos_assets,
)
from robotics_bench.optimizations.config import (  # noqa: E402
    TACTIC_IDS,
    OptimizationConfig,
)
from robotics_bench.optimizations.cosmos import optimize_cosmos  # noqa: E402
from robotics_bench.profiling.task_report import (  # noqa: E402
    failure_budget_time,
    summarize,
)
from robotics_bench.protocols.static_runner import run_episode  # noqa: E402
from robotics_bench.simulators.libero import SUITE_STEP_LIMITS, LiberoSuite  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--cosmos-source", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--vae-checkpoint", type=Path, required=True)
    p.add_argument("--dataset-stats", type=Path)
    p.add_argument("--text-embeddings", type=Path)
    p.add_argument("--libero-config-dir", type=Path, default=Path.home() / ".libero")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--suite", choices=SUITE_STEP_LIMITS, default="libero_object")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--initial-states", type=int, nargs="+", default=[0, 1])
    p.add_argument("--seed", type=int, default=195)
    p.add_argument("--env-seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--action-steps", type=int, default=16)
    p.add_argument("--action-time-ms", type=float, default=50.0)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--tiers", type=int, choices=range(11), nargs="+")
    p.add_argument("--integer-tactic", type=int, choices=TACTIC_IDS, default=1)
    return p


class _ClockedSimulator:
    def __init__(self, simulator) -> None:
        self._simulator = simulator
        self.started = 0.0

    def reset(self, *args, **kwargs):
        value = self._simulator.reset(*args, **kwargs)
        self.started = time.perf_counter()
        return value

    def __getattr__(self, name: str):
        return getattr(self._simulator, name)


class _ClockedEngine:
    def __init__(self, engine) -> None:
        self._engine = engine
        self.request_ms: list[float] = []

    def reset(self, identity) -> None:
        self.request_ms = []
        self._engine.reset(identity)

    def infer_chunk(self, *args):
        start = time.perf_counter()
        value = self._engine.infer_chunk(*args)
        torch.cuda.synchronize()
        self.request_ms.append((time.perf_counter() - start) * 1000)
        return value


def _fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def _build_configurations(
    tiers: list[int] | None, integer_tactic: int
) -> list[tuple[str, OptimizationConfig]]:
    common = ("modulation", "gated_residual", "cuda_graph")
    integer = (*common, "shared_quant", "activation_quant_fusion", "integer_pack_reuse")
    configs = [
        ("original", OptimizationConfig(scopes=("dit",))),
        ("optimized-bf16", OptimizationConfig(common, scopes=("dit",))),
    ]
    if tiers is None:
        configs += [
            (p, OptimizationConfig(integer, p, ("dit",), integer_tactic))
            for p in ("int8", "int4")
        ]
    else:
        configs += [
            (
                "w8a8" if t == 0 else f"w4-t{t}",
                OptimizationConfig(integer, "int8", ("dit",), integer_tactic, t),
            )
            for t in tiers
        ]
    return configs


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (
        args.gpu < 0
        or args.steps < 1
        or not 1 <= args.action_steps <= 16
        or args.repeats < 3
        or not math.isfinite(args.action_time_ms)
        or args.action_time_ms <= 0
    ):
        raise ValueError("Invalid GPU, inference/action settings, or repeats")
    if (
        not args.initial_states
        or len(set(args.initial_states)) != len(args.initial_states)
        or min(args.initial_states) < 0
    ):
        raise ValueError("initial_states must be unique nonnegative IDs")
    if args.tiers is not None and len(set(args.tiers)) != len(args.tiers):
        raise ValueError("Duplicate tiers")

    cosmos_source = args.cosmos_source.expanduser().resolve()
    vae_checkpoint = args.vae_checkpoint.expanduser().resolve()
    libero_config_dir = args.libero_config_dir.expanduser().resolve()
    for path in (cosmos_source, vae_checkpoint, libero_config_dir):
        if not path.exists():
            raise FileNotFoundError(path)
    checkpoint, dataset_stats, text_embeddings = resolve_cosmos_assets(
        args.checkpoint, args.dataset_stats, args.text_embeddings
    )
    assets = {
        "cosmos_source": cosmos_source,
        "checkpoint": checkpoint,
        "dataset_stats": dataset_stats,
        "text_embeddings": text_embeddings,
        "vae_checkpoint": vae_checkpoint,
        "libero_config_dir": libero_config_dir,
    }

    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        MUJOCO_EGL_DEVICE_ID=str(args.gpu),
        LIBERO_CONFIG_PATH=str(assets["libero_config_dir"]),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_MODE="disabled",
    )

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    suite = LiberoSuite(args.suite)
    task = next((t for t in suite.tasks() if t["id"] == args.task_id), None)
    if task is None or max(args.initial_states) >= task["initial_states"]:
        raise ValueError("Task or initial-state selection is unavailable")
    budget = SUITE_STEP_LIMITS[args.suite]
    configurations = _build_configurations(args.tiers, args.integer_tactic)

    manifest = {
        "case_id": "cosmos_libero_pilot",
        "status": "running",
        "suite": args.suite,
        "task": task,
        "initial_states": args.initial_states,
        "sampling_seed": args.seed,
        "env_seed": args.env_seed,
        "steps": args.steps,
        "action_steps": args.action_steps,
        "paper_action_time_ms": args.action_time_ms,
        "max_primitive_steps": budget,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_selector": args.gpu,
        "torch": torch.__version__,
        "resources": {k: str(v) for k, v in assets.items()},
        "configurations": [{"id": name, **c.to_dict()} for name, c in configurations],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    engine = simulator = None
    runs: list[dict] = []
    reference = None
    try:
        engine = CosmosEngine(
            assets["cosmos_source"],
            assets["checkpoint"],
            assets["dataset_stats"],
            assets["text_embeddings"],
            assets["vae_checkpoint"],
            num_inference_steps=args.steps,
        )
        engine.load([task["description"]], output / "checkpoint-load.json")
        engine.configure_optimizations(OptimizationConfig(scopes=("dit",)))
        manifest["engine"] = deepcopy(engine.metadata)
        simulator = suite.make_simulator(args.task_id, env_seed=args.env_seed)
        clocked_sim = _ClockedSimulator(simulator)
        clocked_engine = _ClockedEngine(engine)

        for name, configuration in configurations:
            destination = output / name
            destination.mkdir()
            with (
                torch.inference_mode(),
                optimize_cosmos(engine._model, configuration) as coverage,
            ):
                observation = simulator.reset(
                    args.initial_states[0], seed=args.env_seed
                )
                engine.reset((name, "warmup"))
                for _ in range(3):
                    engine.infer_chunk(observation, task["description"], args.seed)
                samples = []
                for _ in range(args.repeats):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    action = engine.infer_chunk(
                        observation, task["description"], args.seed
                    )
                    torch.cuda.synchronize()
                    samples.append((time.perf_counter() - start) * 1000)
                    if not np.isfinite(action).all():
                        raise ValueError("Nonfinite policy actions")
                if reference is None:
                    reference = action.copy()
                np.save(destination / "probe-actions.npy", action)
                exact = bool(np.array_equal(action, reference))
                error = float(
                    np.max(
                        np.abs(action.astype(np.float64) - reference.astype(np.float64))
                    )
                )
                measured_at = datetime.now(timezone.utc).isoformat()
                rows = []
                with (destination / "episodes.jsonl").open("w") as ledger:
                    for state in args.initial_states:
                        row = run_episode(
                            clocked_engine,
                            clocked_sim,
                            task=task["name"],
                            init_state_id=state,
                            env_seed=args.env_seed,
                            sampling_seed=args.seed,
                            max_steps=budget,
                            n_action_steps=args.action_steps,
                        )
                        row["host_task_seconds"] = (
                            time.perf_counter() - clocked_sim.started
                        )
                        row["sampling_seed"] = args.seed
                        row["inference_ms"] = clocked_engine.request_ms
                        row["paper_model_task_ms"] = (
                            sum(clocked_engine.request_ms)
                            + row["primitive_steps"] * args.action_time_ms
                        )
                        row["paper_model_failure_budget_ms"] = failure_budget_time(
                            row,
                            inference_ms=median(samples),
                            action_steps=args.action_steps,
                            action_time_ms=args.action_time_ms,
                        )
                        rows.append(row)
                        ledger.write(json.dumps(row, allow_nan=False) + "\n")
                        ledger.flush()
                        print(
                            json.dumps(
                                {
                                    "configuration": name,
                                    "initial_state": state,
                                    "success": row["success"],
                                    "steps": row["primitive_steps"],
                                }
                            ),
                            flush=True,
                        )
                runs.append(
                    {
                        "id": name,
                        "config": configuration.to_dict(),
                        "coverage": deepcopy(coverage),
                        "inference_samples_ms": samples,
                        "inference_ms": median(samples),
                        "episodes": rows,
                        "precision": configuration.precision_label,
                        "exact": exact,
                        "max_abs": error,
                        "recorded_at": measured_at,
                    }
                )
                (output / "runs.json").write_text(json.dumps(runs, indent=2) + "\n")
                (output / "summary.json").write_text(
                    json.dumps(summarize(runs), indent=2) + "\n"
                )

        manifest["status"] = "completed"
        summary = summarize(runs)
        lines = [
            "# Cosmos LIBERO Quantization Pilot",
            "",
            "| Configuration | Successes / episodes | Inference ms | Inference speedup | Mean steps (failure budget) | Mean steps (success) | Task speedup (success, paper model) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in summary:
            lines.append(
                f"| {row['id']} | {row['successes']}/{row['episodes']} "
                f"| {_fmt(row['inference_ms'])} | {_fmt(row['speedup_inference'])} "
                f"| {_fmt(row['mean_control_steps_failure_budget'])} "
                f"| {_fmt(row['mean_control_steps_success'])} "
                f"| {_fmt(row['speedup_task_success_paper_model'])} |"
            )
        (output / "summary.md").write_text("\n".join(lines) + "\n")
        return 0
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        if simulator is not None:
            simulator.close()
        if engine is not None:
            engine.close()
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
