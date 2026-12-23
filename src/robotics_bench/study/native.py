"""Route multi-process workflows through the case's own plan and resume commands."""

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


def inspect_native(kind, root, action, invoke):
    directory = root / kind
    if kind == "dom" and (directory / "study.json").exists():
        invoke("dom-study", action, "--study-dir", str(directory))
    elif action == "report":
        raise ValueError("No study results available")
    else:
        print("Native study has not started")
