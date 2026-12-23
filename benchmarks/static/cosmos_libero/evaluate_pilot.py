"""Run a matched synchronous Cosmos LIBERO quantization pilot in one process."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
ROOT = CASE_DIR.parents[2]
for _path in (str(ROOT / "src"), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from robotics_bench.case_run import run_context, write_json  # noqa: E402
from robotics_bench.progress import Progress  # noqa: E402
from robotics_bench.static.lifecycle import static_environment  # noqa: E402
from robotics_bench.optimizations.config import (  # noqa: E402
    TACTIC_IDS,
    OptimizationConfig,
)
from robotics_bench.optimizations.cosmos import optimize_cosmos  # noqa: E402
from robotics_bench.static.engines.cosmos import (  # noqa: E402
    CosmosEngine,
    resolve_cosmos_assets,
)
from robotics_bench.static.runner import run_episode  # noqa: E402
from robotics_bench.static.simulators.libero import (  # noqa: E402
    SUITE_STEP_LIMITS,
    LiberoSuite,
)
from task_report import (  # noqa: E402
    failure_budget_time,
    summarize,
)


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
    p.add_argument("--sampling-steps", "--steps", type=int, default=5)
    p.add_argument("--execute-horizon", "--action-steps", type=int, default=16)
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
    checkpoint, dataset_stats, text_embeddings = resolve_cosmos_assets(
        args.checkpoint, args.dataset_stats, args.text_embeddings
    )
    assets = {
        "cosmos_source": args.cosmos_source.expanduser().resolve(),
        "checkpoint": checkpoint,
        "dataset_stats": dataset_stats,
        "text_embeddings": text_embeddings,
        "vae_checkpoint": args.vae_checkpoint.expanduser().resolve(),
        "libero_config_dir": args.libero_config_dir.expanduser().resolve(),
    }

    env = static_environment(
        str(args.gpu), egl=True, libero_config_dir=assets["libero_config_dir"]
    )
    env["PYOPENGL_PLATFORM"] = "egl"
    plan = {
        "case_id": "cosmos_libero_pilot",
        "output_dir": str(args.output_dir.expanduser().resolve()),
        "resources": {key: str(path) for key, path in assets.items()},
        "sampling_steps": args.sampling_steps,
        "execute_horizon": args.execute_horizon,
        "action_time_ms": args.action_time_ms,
        "sampling_seed": args.seed,
        "env_seed": args.env_seed,
        "initial_states": args.initial_states,
        "suite": args.suite,
        "gpu_selector": args.gpu,
    }
    with run_context(plan, env, manifest_name="manifest.json") as manifest:
        return evaluate(args, assets, manifest)


def evaluate(args, assets, manifest):
    output = Path(manifest["output_dir"])
    suite = LiberoSuite(args.suite)
    task = next((t for t in suite.tasks() if t["id"] == args.task_id), None)
    if task is None or max(args.initial_states) >= task["initial_states"]:
        raise ValueError("Task or initial-state selection is unavailable")
    budget = SUITE_STEP_LIMITS[args.suite]
    configurations = _build_configurations(args.tiers, args.integer_tactic)

    manifest.update(
        task=task,
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        configurations=[{"id": name, **c.to_dict()} for name, c in configurations],
    )
    write_json(output / "manifest.json", manifest)

    runs: list[dict] = []
    reference = None
    with ExitStack() as resources:
        engine = CosmosEngine(
            assets["cosmos_source"],
            assets["checkpoint"],
            assets["dataset_stats"],
            assets["text_embeddings"],
            assets["vae_checkpoint"],
            num_inference_steps=args.sampling_steps,
        )
        resources.enter_context(closing(engine))
        engine.load([task["description"]], output / "checkpoint-load.json")
        engine.configure_optimizations(OptimizationConfig(scopes=("dit",)))
        manifest["engine"] = deepcopy(engine.metadata)
        simulator = suite.make_simulator(args.task_id, env_seed=args.env_seed)
        resources.enter_context(closing(simulator))
        clocked_sim = _ClockedSimulator(simulator)
        clocked_engine = _ClockedEngine(engine)

        progress = resources.enter_context(
            Progress("Cosmos pilot", len(configurations) * len(args.initial_states))
        )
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
                            execute_horizon=args.execute_horizon,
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
                            execute_horizon=args.execute_horizon,
                            action_time_ms=args.action_time_ms,
                        )
                        rows.append(row)
                        ledger.write(json.dumps(row, allow_nan=False) + "\n")
                        ledger.flush()
                        progress.log(
                            json.dumps(
                                {
                                    "configuration": name,
                                    "initial_state": state,
                                    "success": row["success"],
                                    "steps": row["primitive_steps"],
                                }
                            )
                        )
                        progress.advance(name)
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
                write_json(output / "runs.json", runs)
                write_json(output / "summary.json", summarize(runs))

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


if __name__ == "__main__":
    raise SystemExit(main())
