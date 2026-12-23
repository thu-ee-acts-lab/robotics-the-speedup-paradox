"""Run one model and simulator pair per contiguous batch of DOM-CR trials."""

import fcntl
import json

from robotics_bench.dynamic.dynamicvla_dom import runner
from robotics_bench.progress import follow
from .design import condition, session_plan, settings, source_velocity
from .records import collect
from .reporting import report


def study(point, root, args, invoke):
    """Dispatch a YAML study through the native DOM commands."""
    from robotics_bench.study.points import flags

    directory = root / "dom"
    planned = (directory / "study.json").exists()
    if args.command != "run":
        if planned:
            invoke("dom-study", args.command, "--study-dir", str(directory))
        elif args.command == "report":
            raise ValueError("No study results available")
        else:
            print("Native study has not started")
        return
    if not planned:
        options = dict(point["params"])
        if "scenes" in point:
            options["env_cfg"] = [args.tests_dir / scene for scene in point["scenes"]]
        else:
            options["tests_dir"] = args.tests_dir
        options.update(model_gpu=args.model_gpu, sim_gpu=args.sim_gpu)
        if args.latency_profile:
            options["latency_profile"] = args.latency_profile
        options.update(record_video=args.record_video, output_dir=directory)
        invoke("dom-study", "plan", *flags(options))
    invoke("dom-study", "run", "--study-dir", str(directory))


def batches(scene, grid, done):
    """The native runner increments a single base seed for every condition."""
    seeds, previous = [], []
    for seed in scene["seeds"]:
        missing = [cell for cell in grid if (scene["task"], seed, cell) not in done]
        if not missing:
            continue
        if seeds and (seed != seeds[-1] + 1 or missing != previous):
            yield seeds, previous
            seeds = []
        seeds.append(seed)
        previous = missing
    if seeds:
        yield seeds, previous


def pending_sessions(root, study, done):
    grid = {condition(c): c for c in study["conditions"]}
    for scene in study["scenes"]:
        directory = root / "runs" / scene["task"]
        serial = 0
        for seeds, missing in batches(scene, grid, done):
            serial += 1
            while (directory / f"attempt-{serial:04d}").exists():
                serial += 1
            output = directory / f"attempt-{serial:04d}"
            session = session_plan(study["config"], scene, output, seeds, missing)
            resolved = [settings(c["options"]) for c in session["conditions"]]
            if (
                resolved != [grid[key] for key in missing]
                or source_velocity(session) != scene["source_lin_vel_mps"]
            ):
                raise ValueError(
                    f"Conditions or velocity changed for {scene['task']}. Create a new study."
                )
            yield dict(task=scene["task"], seeds=seeds, conditions=missing), session


def run(root, *, dry_run=False, report_only=False):
    with (root / "study.json").open() as stream:
        if not dry_run:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"Study already running in {root}") from None
        study = json.load(stream)
        if report_only:
            return report(root, study)
        done, status = collect(root, study)
        sessions = list(pending_sessions(root, study, done))
        if dry_run:
            return dict(**status, sessions=[info for info, _ in sessions])

        def completed():
            return len(done) + sum(runner.confirmed_count(plan) for _, plan in sessions)

        try:
            with follow("DOM-CR", status["expected_episodes"], completed) as progress:
                for index, (info, plan) in enumerate(sessions, start=1):
                    progress.log(
                        f"[{index}/{len(sessions)}] {info['task']} · {len(info['seeds'])} seeds × {len(info['conditions'])} conditions"
                    )
                    runner.execute(plan)
        finally:
            status = report(root, study)
        if status["pending_episodes"]:
            raise RuntimeError(f"Incomplete study in {root}")
        return status
