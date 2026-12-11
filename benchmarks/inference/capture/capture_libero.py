#!/usr/bin/env python3
"""Capture real LIBERO initial observations for repeatable inference validation."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from robotics_bench.case_run import write_json  # noqa: E402
from robotics_bench.static.simulators.libero import LiberoSuite  # noqa: E402
from robotics_bench.static.simulators.libero_lerobot import (  # noqa: E402
    make_lerobot_libero_env,
)


def _vectorize(value, np):
    if isinstance(value, dict):
        return {k: _vectorize(v, np) for k, v in value.items()}
    return np.expand_dims(value, 0).copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", choices=("pi05_libero", "cosmos_libero"), required=True
    )
    parser.add_argument("--suite", default="libero_object")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--initial-states", default="0,1,2")
    parser.add_argument("--env-seed", type=int, default=0)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--libero-config", type=Path, default=Path.home() / ".libero")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    ids = [int(v) for v in args.initial_states.split(",")]
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        CUDA_VISIBLE_DEVICES=args.gpu,
        MUJOCO_GL="egl",
        MUJOCO_EGL_DEVICE_ID="0",
        LIBERO_CONFIG_PATH=str(args.libero_config.expanduser().resolve()),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    import numpy as np  # lazy import: simulator runtime only
    from libero.libero import benchmark  # lazy import: optional simulator

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    records = []
    for initial in ids:
        if args.case == "pi05_libero":
            from lerobot.envs.utils import (  # lazy import: optional lerobot
                preprocess_observation,
            )

            env = make_lerobot_libero_env(
                args.suite,
                task.name,
                initial,
                {"observation_width": 256, "observation_height": 256},
            )
            try:
                raw, _ = env.reset(seed=args.env_seed)
            finally:
                env.close()
            observation = {
                k: v.numpy()
                for k, v in preprocess_observation(_vectorize(raw, np)).items()
            }
        else:
            env = LiberoSuite(args.suite).make_simulator(
                args.task_id, env_seed=args.env_seed
            )
            try:
                observation = env.reset(initial)
            finally:
                env.close()
        target = output / f"observation-{initial:03d}.npz"
        np.savez(target, **observation)
        record = {
            "case": args.case,
            "suite": args.suite,
            "task_id": args.task_id,
            "task": task.language,
            "initial_state_id": initial,
            "env_seed": args.env_seed,
            "path": target.name,
        }
        write_json(target.with_suffix(".json"), record)
        records.append(record)
    write_json(output / "manifest.json", records)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
