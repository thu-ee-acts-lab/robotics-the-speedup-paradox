"""Plan and run paired DOM-CR studies using the native launcher."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks/dynamic")]

from robotics_bench.case_run import write_json  # noqa: E402
from robotics_bench.dynamic.dynamicvla_dom import runner  # noqa: E402
from dynamicvla_dom.studies.design import create_plan  # noqa: E402
from dynamicvla_dom.studies.orchestration import run  # noqa: E402
from dynamicvla_dom.studies.records import collect  # noqa: E402


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(dest="command", required=True)
    plan = commands.add_parser(
        "plan", help="Resolve the study without launching workers", allow_abbrev=False
    )
    runner.add_run_arguments(plan)
    scenes = plan.add_mutually_exclusive_group(required=True)
    scenes.add_argument(
        "--tests-dir", type=Path, help="Use the 1-1_*.json scenes in this directory"
    )
    scenes.add_argument(
        "--env-cfg", type=Path, nargs="+", help="Explicit scene JSON files"
    )
    plan.add_argument(
        "--seed", type=int, help="First seed (default: each scene's own seed)"
    )
    plan.add_argument(
        "--episodes",
        type=int,
        help="Consecutive seeds per scene and condition (default: 5)",
    )
    plan.add_argument(
        "--seeds", type=int, nargs="+", help="Use these exact seeds in each scene"
    )
    plan.add_argument(
        "--hardware", nargs="+", help="Profile IDs (default: all IDs in the CSV)"
    )
    plan.set_defaults(
        sampling_steps=[1, 2, 5, 10],
        object_speed_scale=[1.0, 1.25],
        episode_seed_mode=True,
    )
    for name, description in [
        ("status", "Inspect acknowledged trials"),
        ("run", "Run or resume pending trials"),
        ("report", "Rebuild the study report"),
    ]:
        command = commands.add_parser(name, help=description, allow_abbrev=False)
        command.add_argument("--study-dir", type=Path, required=True)
        command.set_defaults(dry_run=False)
        if name == "run":
            command.add_argument(
                "--dry-run",
                action="store_true",
                help="List pending sessions without launching workers",
            )
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "plan":
            plan = create_plan(args)
            if args.dry_run:
                print(json.dumps(plan, indent=2))
            else:
                root = args.output_dir.expanduser()
                root.mkdir(parents=True, exist_ok=False)
                write_json(root / "study.json", plan)
                print(f"Planned {plan['expected_episodes']} episodes in {root}")
            return 0
        root = args.study_dir.expanduser()
        if args.command == "status":
            _, status = collect(root, runner.read(root / "study.json"))
        else:
            status = run(
                root, report_only=args.command == "report", dry_run=args.dry_run
            )
        print(json.dumps(status, indent=2))
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Repeat the run command to resume.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
