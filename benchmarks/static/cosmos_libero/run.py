"""Run Cosmos Policy on LIBERO (sync or paper_async)."""

from __future__ import annotations

import argparse
from contextlib import closing
from itertools import groupby
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from robotics_bench.static.cosmos import (  # noqa: E402
    add_cosmos_arguments,
    cosmos_plan,
    load_engine,
    rollout,
)
from robotics_bench.static.lifecycle import static_run  # noqa: E402

from robotics_bench.static.simulators.libero import LiberoSuite, SUITE_STEP_LIMITS  # noqa: E402
from robotics_bench.static.engines.cosmos import CosmosEngine  # noqa: E402


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_cosmos_arguments(parser)
    parser.add_argument(
        "--libero-config-dir", type=Path, default=Path.home() / ".libero"
    )
    parser.add_argument("--suite", choices=SUITE_STEP_LIMITS, default="libero_object")
    parser.add_argument("--task-ids", default="all", help="Comma-separated IDs or all")
    parser.add_argument("--model-config")
    return parser


def _parse_task_ids(value: str) -> list[int] | None:
    if value == "all":
        return None
    return [int(item) for item in value.split(",")]


def allocate_episodes(
    tasks: list[dict], count: int, selected_ids: list[int] | None = None
) -> list[dict]:
    """Distribute the episode budget across selected tasks without repeating states."""
    available = {task["id"]: task for task in tasks}
    ids = list(available) if selected_ids is None else list(selected_ids)
    if count < 1 or len(ids) != len(set(ids)):
        raise ValueError("Require positive episodes and distinct task IDs")
    capacities = {k: available[k]["initial_states"] for k in ids}
    if count > sum(capacities.values()):
        raise ValueError("Requested episodes exceed available selected initial states")
    allocation = dict.fromkeys(ids, 0)
    remaining = count
    while remaining:
        for key in ids:
            if remaining and allocation[key] < capacities[key]:
                allocation[key] += 1
                remaining -= 1
    return [
        {
            "task_id": key,
            "task": available[key]["name"],
            "description": available[key]["description"],
            "init_state_id": initial,
        }
        for key in ids
        for initial in range(allocation[key])
    ]


def build_plan(args):
    plan = cosmos_plan(
        args,
        suite="libero",
        action_horizon=16,
        step_limit=SUITE_STEP_LIMITS[args.suite],
    )
    plan["resources"]["libero_config_dir"] = str(
        args.libero_config_dir.expanduser().resolve()
    )
    plan["options"].update(
        suite=args.suite,
        task_ids=_parse_task_ids(args.task_ids),
        model_config=args.model_config,
    )
    return plan


def execute(plan, *, engine_type=CosmosEngine, suite_type=LiberoSuite):
    with static_run(plan, egl=True) as run:
        options = run.options
        suite = suite_type(options["suite"])
        planned = allocate_episodes(
            suite.tasks(), options["episodes"], options["task_ids"]
        )
        descriptions = sorted({item["description"] for item in planned})
        with load_engine(
            run, suite="libero", descriptions=descriptions, engine_type=engine_type
        ) as engine:
            run.start(planned)
            for task_id, items in groupby(planned, key=lambda item: item["task_id"]):
                with closing(
                    suite.make_simulator(
                        task_id,
                        env_seed=options["env_seed"],
                        settle_steps=options["settle_steps"],
                    )
                ) as simulator:
                    for item in items:
                        identity = {
                            "task": item["task"],
                            "init_state_id": item["init_state_id"],
                            "env_seed": options["env_seed"],
                        }
                        row = rollout(run, engine, simulator, identity)
                        run.record({**row, "task_id": task_id})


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
