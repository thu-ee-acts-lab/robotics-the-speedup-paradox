"""Run Cosmos Policy on RoboCasa (sync or paper_async)."""

from __future__ import annotations

import argparse
from contextlib import closing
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

from robotics_bench.static.simulators.robocasa import (  # noqa: E402
    TASK_MAX_STEPS,
    NativeRoboCasaSimulator,
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_cosmos_arguments(parser)
    parser.add_argument("--robocasa-source", type=Path, required=True)
    parser.add_argument("--controller-config", type=Path, required=True)
    parser.add_argument("--task", choices=TASK_MAX_STEPS, default="TurnOffMicrowave")
    parser.add_argument("--layout-id", type=int, default=1)
    parser.add_argument("--style-id", type=int, default=1)
    parser.add_argument(
        "--reference-run", type=Path, help="Completed run for initial-state matching"
    )
    return parser


def build_plan(args):
    plan = cosmos_plan(
        args, suite="robocasa", action_horizon=32, step_limit=TASK_MAX_STEPS[args.task]
    )
    plan["resources"].update(
        robocasa_source=str(args.robocasa_source.expanduser().resolve()),
        controller_config=str(args.controller_config.expanduser().resolve()),
    )
    plan["options"].update(
        task=args.task, layout_id=args.layout_id, style_id=args.style_id
    )
    plan["reference_run"] = (
        str(args.reference_run.expanduser().resolve()) if args.reference_run else None
    )
    return plan


def check_reference(reference: str | Path, index: int, actual: dict) -> None:
    expected = json.loads(
        (
            Path(reference) / "initializations" / f"{index:06d}" / "episode.json"
        ).read_text()
    )
    keys = (
        "task",
        "init_state_id",
        "env_seed",
        "layout_id",
        "style_id",
        "description",
        "initial_state_sha256",
        "initial_xml_sha256",
        "initial_observation_sha256",
    )
    mismatch = [key for key in keys if expected.get(key) != actual.get(key)]
    if mismatch:
        raise RuntimeError(f"Episode initialization differs from reference: {mismatch}")


def _request_handler(run, simulator, item):
    index = item["init_state_id"]

    def on_request(request):
        if request["inference_index"] == 1:
            simulator.save_initialization(
                run.output / "initializations" / f"{index:06d}"
            )
            if reference := run.manifest["reference_run"]:
                check_reference(reference, index, simulator.episode_metadata)
        run.log_event(item, request)

    return on_request


def execute(plan):
    opts, paths = plan["options"], plan["resources"]
    planned = [
        {
            "task": opts["task"],
            "init_state_id": i,
            "env_seed": opts["env_seed"] + i,
            "layout_id": opts["layout_id"],
            "style_id": opts["style_id"],
        }
        for i in range(opts["episodes"])
    ]
    with (
        static_run(plan, egl=True) as run,
        load_engine(run, suite="robocasa") as engine,
        closing(
            NativeRoboCasaSimulator(
                paths["robocasa_source"],
                paths["controller_config"],
                opts["task"],
                layout_id=opts["layout_id"],
                style_id=opts["style_id"],
                settle_steps=opts["settle_steps"],
            )
        ) as simulator,
    ):
        run.start(planned)
        for item in planned:
            row = rollout(
                run,
                engine,
                simulator,
                item,
                on_request=_request_handler(run, simulator, item),
            )
            metadata = simulator.episode_metadata
            run.record(
                {
                    **item,
                    **row,
                    "description": simulator.description,
                    "initial_state_sha256": metadata["initial_state_sha256"],
                    "initial_observation_sha256": metadata[
                        "initial_observation_sha256"
                    ],
                }
            )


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
