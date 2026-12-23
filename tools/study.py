"""Plan and run YAML studies without changing case-specific control protocols."""

import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

import yaml

import repro

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "configs/studies"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks/dynamic")]
from robotics_bench.case_run import write_json  # noqa: E402
from robotics_bench.study import points, spec  # noqa: E402
from robotics_bench.summary import read_object  # noqa: E402


def parser():
    cli = argparse.ArgumentParser(
        prog="./repro study", description=__doc__, allow_abbrev=False
    )
    cli.add_argument("--config", type=Path, default=repro.LOCAL)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List built-in study names")
    tasks = commands.add_parser("tasks", help="List the native task catalog offline")
    tasks.add_argument("--case", choices=repro.CASES)
    tasks.add_argument("--json", action="store_true")
    for name, help_text in (
        ("plan", "Expand a YAML recipe offline"),
        ("run", "Run or resume the selected study"),
        ("status", "Inspect the existing run"),
        ("report", "Summarize confirmed results"),
    ):
        p = commands.add_parser(name, help=help_text, allow_abbrev=False)
        p.add_argument("recipe", help="Built-in name or path to a YAML recipe")
        p.add_argument(
            "--all-tasks",
            action="store_true",
            help="Select the full task catalog for this case",
        )
        if name in ("run", "plan"):
            p.add_argument(
                "--select",
                action="append",
                default=[],
                metavar="FIELD=VALUE",
                help="Filter points, including paired baselines. Use case=NAME for profiling.",
            )
        if name == "plan":
            p.add_argument("--json", action="store_true")
            continue
        p.add_argument(
            "--output-dir", type=Path, help="Defaults to runs/studies/<recipe>"
        )
        p.add_argument(
            "--profile-id", help="Device and power setting label for timing studies"
        )
        if name == "run":
            p.add_argument(
                "--dry-run",
                action="store_true",
                help="Preview launcher arguments without reading assets or writing files",
            )
            p.add_argument("--gpu", help="GPU for static, grid and profiling runs")
            p.add_argument(
                "--cpu", action="store_true", help="Use the KINETIX CPU runtime"
            )
            p.add_argument("--power-mode", help="Operator-reported power mode")
            p.add_argument(
                "--input", type=Path, nargs="+", help="Recorded DOM observation windows"
            )
            p.add_argument("--record-video", action="store_true")
            p.add_argument("--gpus", help="Predictor GPU list")
            p.add_argument(
                "--quality-run",
                type=Path,
                help="Existing paired predictor quality sweep",
            )
            p.add_argument("--model-gpu", help="DOM model GPU")
            p.add_argument("--sim-gpu", help="DOM simulator GPU")
            p.add_argument("--tests-dir", type=Path, help="DOM scene directory")
            p.add_argument("--latency-profile", type=Path, help="DOM replay CSV")
    return cli


def check_runtime(kind, args, selected):
    valid = {
        "static": {"gpu", "record_video"},
        "pilot": {"gpu"},
        "grid": {"cpu", "gpu", "record_video"},
        "profile": {"gpu", "cpu", "profile_id", "power_mode", "input"},
        "synthetic": {"gpu", "profile_id"},
        "predictor": {"gpus", "quality_run"},
        "dom": {"tests_dir", "latency_profile", "model_gpu", "sim_gpu", "record_video"},
    }
    for key in set.union(*valid.values()) - valid[kind]:
        if getattr(args, key):
            raise ValueError(f"--{key.replace('_', '-')} is not used by {kind}")
    if kind == "dom":
        if not args.tests_dir or not args.model_gpu or not args.sim_gpu:
            raise ValueError("DOM requires --tests-dir, --model-gpu and --sim-gpu")
    elif kind == "predictor":
        if not args.gpus:
            raise ValueError("Predictor requires --gpus")
    elif bool(args.gpu) == args.cpu:
        raise ValueError("Select --gpu, or --cpu for KINETIX")
    if kind in ("profile", "synthetic") and not args.profile_id:
        raise ValueError("Timing studies require --profile-id")
    if kind == "profile":
        cases = {point["id"] for point in selected}
        if args.cpu and cases != {"kinetix"}:
            raise ValueError("--cpu requires --select case=kinetix")
        if bool(args.input) != ("dynamicvla_dom" in cases):
            raise ValueError("Supply --input exactly when profiling dynamicvla_dom")


def predictor_counts(point):
    from studies.design import (
        DEFAULT_ARCHIVE,
        make_matrix,
        read_profiles,
    )

    f = point["params"]
    matrix = make_matrix(
        f["levels"], read_profiles(DEFAULT_ARCHIVE), calibration=point["calibration"]
    )
    counts = {"quality": point["quality_episodes"], "calibration": 0, "validation": 0}
    for item in matrix["executions"]:
        counts[item["phase"]] += f["episodes"]
    return counts


def preview(plan, selected, as_json):
    if as_json:
        print(json.dumps({**plan, "points": selected}, indent=2))
        return
    unit = "point" if len(selected) == 1 else "points"
    print(f"{plan['case']} | {plan['workflow']} | {len(selected)} {unit}")
    for p in selected:
        params = " ".join(f"{k}={v}" for k, v in p["params"].items())
        print(f"{p['id']}  {params}")
        if p.get("baseline"):
            print("      baseline:", p["baseline"])
        if "latencies_ms" in p:
            print("      latency (ms):", p["latencies_ms"])
    if plan["workflow"] == "dom":
        if "scenes" in selected[0]:
            print(len(selected[0]["scenes"]), "scenes")
        print(
            selected[0]["episodes_per_scene_per_profile"],
            "episodes per scene and profile",
        )
    elif plan["workflow"] == "predictor":
        grid = selected[0]["calibration"]
        print(f"Calibration s={grid['sampling_steps']} fine (ms):", grid["fine_ms"])
        if grid["include_coarse"]:
            print("Coarse (ms):", grid["coarse_ms"])
        print(
            " ".join(
                f"{key}={value}" for key, value in plan["episodes_by_phase"].items()
            )
        )
        print(plan["episodes"], "episodes excluding parity checks")
    elif plan["workflow"] in ("profile", "synthetic"):
        print("Reported samples exclude warmup calls.")
    else:
        print(sum(p["episodes"] for p in selected), "episodes")


@contextmanager
def saved_plan(root, plan, inputs):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".study.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Study already running: {root}") from None
        path = root / "plan.json"
        expected = {"plan": plan, "inputs": inputs}
        if path.exists():
            saved = read_object(path)
            if saved != expected:
                raise ValueError(
                    "Study parameters or bindings changed. Choose a new --output-dir."
                )
            # Preserve the original option order for runs with saved command lines.
            plan = saved["plan"]
        elif any(p.name != ".study.lock" for p in root.iterdir()):
            raise ValueError(f"Existing directory has no study plan: {root}")
        else:
            write_json(path, expected)
        yield plan


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "tasks":
        entries = list(spec.task_entries(args.case))
        if args.json:
            print(json.dumps(entries, indent=2))
        else:
            print(f"{'Case':30} {'Group':16} {'ID':>3}  Task")
            for row in entries:
                index = row["id"] if row["id"] is not None else "-"
                print(
                    f"{','.join(row['cases']):30} {row['group']:16} {index:>3}  {row['task']}"
                )
        return
    if args.command == "list":
        for path in sorted(RECIPES.glob("*.yaml")):
            plan = spec.load_plan(path)
            print(f"{path.stem:24} {plan['case']:20} {plan['workflow']}")
        return
    path = Path(args.recipe)
    if not path.suffix:
        if path.name != args.recipe:
            raise ValueError("Supply a built-in name or an explicit .yaml file")
        path = RECIPES / (path.name + ".yaml")
    if path.suffix not in (".yaml", ".yml"):
        raise ValueError("Expected a YAML study")
    root = (
        (
            getattr(args, "output_dir", None)
            or ROOT / "runs/studies" / (path.stem + ("-all" if args.all_tasks else ""))
        )
        .expanduser()
        .absolute()
    )
    profile_id = getattr(args, "profile_id", None)
    if profile_id is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", profile_id):
            raise ValueError("Use a simple device label for --profile-id")
        if not args.output_dir:
            root = root / profile_id
    inspecting = args.command in ("status", "report")
    if inspecting and not (root / "plan.json").exists():
        raise ValueError(f"No saved study in {root}. Run the study first.")
    plan = (
        read_object(root / "plan.json")["plan"]
        if inspecting
        else spec.load_plan(path, all_tasks=args.all_tasks)
    )
    native = None
    if plan["workflow"] == "dom":
        from dynamicvla_dom.studies import orchestration as native

    selected = spec.select_points(plan, getattr(args, "select", []))
    kind = plan["workflow"]
    if kind == "predictor":
        sys.path.insert(0, str(ROOT / "benchmarks/dynamic/kinetix"))
        from studies import orchestration as native

        if not inspecting:
            counts = predictor_counts(selected[0])
            plan.update(episodes_by_phase=counts, episodes=sum(counts.values()))
    if inspecting and profile_id and plan.get("profile_id") != profile_id:
        raise ValueError("Saved study has a different profile ID")
    if args.command == "plan":
        preview(plan, selected, args.json)
        return
    dry = getattr(args, "dry_run", False)
    config = {} if dry or not args.config.exists() else repro.load_config(args.config)

    def invoke(action, *params):
        if dry:
            prefix = (
                ["./repro"]
                if args.config == repro.LOCAL
                else ["./repro", "--config", str(args.config)]
            )
            print(shlex.join([*prefix, action, *params]))
            return
        case = None
        if action in ("run", "python", "profile"):
            case, *params = params
        if action == "pilot":
            case = "cosmos_libero"
        command = (
            [*profiles[case], *params]
            if action == "profile"
            else repro.launch(config, action, case, list(params))
        )
        subprocess.run(command, cwd=ROOT, check=True)

    def execute(bindings=None):
        if native:
            native.study(selected[0], root, args, invoke)
        elif inspecting:
            points.point_report(plan, selected, root, report=args.command == "report")
        else:
            points.run_points(plan, selected, root, args, invoke, bindings=bindings)

    if inspecting:
        execute()
        return
    check_runtime(kind, args, selected)
    if kind in ("profile", "synthetic"):
        plan.update(profile_id=profile_id, power_mode=args.power_mode)

    if dry:
        execute()
        return
    if kind == "profile":
        # A device can collect cases incrementally, each with its own runtime.
        with saved_plan(root, plan, {"gpu": args.gpu, "cpu": args.cpu}) as saved:
            profiles = {
                p["id"]: repro.launch(
                    config, "profile", p["id"], points.profile_args(p, args)
                )
                for p in spec.select_points(saved, args.select)
            }
            execute(profiles)
        return
    inputs = {
        "paths": {} if kind == "synthetic" else repro.bindings(config, plan["case"]),
        "python": {
            role: str(repro.interpreter(config, role))
            for role in repro.ROLES["kinetix-cpu" if args.cpu else plan["case"]]
        },
        "record_video": args.record_video,
        "cpu": args.cpu,
    }
    if kind == "synthetic":
        inputs["gpu"] = args.gpu
    for field in ("quality_run", "tests_dir", "latency_profile"):
        if value := getattr(args, field):
            inputs[field] = str(value.expanduser().absolute())
    with saved_plan(root, plan, inputs):
        execute()


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        OSError,
        KeyError,
        yaml.YAMLError,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(f"study: {exc}")
