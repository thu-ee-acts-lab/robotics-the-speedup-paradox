"""Route multi-process workflows through the case's own plan and resume commands."""

import json

from robotics_bench.summary import read_object
from .points import flags


def dom(plan, root, args, invoke):
    directory = root / "dom"
    if not (directory / "study.json").exists():
        point = plan["points"][0]
        command = flags(point["params"])
        if "scenes" in point:
            command += [
                "--env-cfg",
                *(str(args.tests_dir / scene) for scene in point["scenes"]),
            ]
        else:
            command += ["--tests-dir", str(args.tests_dir)]
        command += [
            "--model-gpu",
            args.model_gpu,
            "--sim-gpu",
            args.sim_gpu,
        ]
        if args.latency_profile:
            command += ["--latency-profile", str(args.latency_profile)]
        if args.record_video:
            command.append("--record-video")
        invoke("dom-study", "plan", *command, "--output-dir", str(directory))
    invoke("dom-study", "run", "--study-dir", str(directory))


def predictor(plan, root, args, invoke):
    f = plan["points"][0]["params"]
    levels = ",".join(f["levels"])
    directory = root / "predictor"
    if not (directory / "study.json").exists():
        quality = args.quality_run
        if not quality:
            # The native quality collector requires a fresh directory per attempt.
            attempt = 1
            quality = root / "quality"
            while quality.exists():
                manifest = quality / "sweep-manifest.json"
                if (
                    manifest.is_file()
                    and read_object(manifest).get("status") == "completed"
                ):
                    break
                attempt += 1
                quality = root / f"quality-{attempt}"
            if not quality.exists():
                invoke(
                    "quality",
                    "--levels",
                    levels,
                    "--sampling-steps",
                    ",".join(map(str, f["sampling_steps"])),
                    "--episodes",
                    str(f["episodes"]),
                    "--seed",
                    str(f["seed"]),
                    "--gpus",
                    args.gpus,
                    "--output-dir",
                    str(quality),
                )
        invoke(
            "predictor",
            "plan",
            "--quality-run",
            str(quality),
            "--tasks",
            levels,
            "--calibration-json",
            json.dumps(plan["points"][0]["calibration"], separators=(",", ":")),
            "--episodes",
            str(f["episodes"]),
            "--start-seed",
            str(f["seed"]),
            "--output-dir",
            str(directory),
        )
    invoke("predictor", "finish", "--study-dir", str(directory), "--gpus", args.gpus)


def inspect_native(kind, root, action, invoke):
    directory = root / kind
    if kind == "dom" and (directory / "study.json").exists():
        invoke("dom-study", action, "--study-dir", str(directory))
    elif kind == "predictor" and (directory / "status.json").is_file():
        if action == "status":
            invoke("predictor", "status", "--study-dir", str(directory))
        else:
            invoke(
                "python",
                "core",
                "benchmarks/dynamic/kinetix/studies/analyze_latency_study.py",
                "report",
                "--study-dir",
                str(directory),
            )
    elif action == "report":
        raise ValueError("No study results available")
    else:
        manifests = (
            list(root.glob("quality*/sweep-manifest.json"))
            if kind == "predictor"
            else []
        )
        if manifests:
            latest = max(manifests, key=lambda path: path.stat().st_mtime)
            sweep = read_object(latest)
            count = sum(job.get("status") == "completed" for job in sweep["jobs"])
            print(
                f"Quality sweep: {sweep['status']}, {count}/{len(sweep['jobs'])} jobs completed"
            )
        else:
            print("Native study has not started")
