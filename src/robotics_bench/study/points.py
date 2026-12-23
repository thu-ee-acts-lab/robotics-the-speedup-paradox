"""Execute independent points with the existing runners and audit their ledgers."""

import csv
import json

from robotics_bench.case_run import utc_now, write_json
from robotics_bench.dynamic.kinetix.results import summarize as grid_summary
from robotics_bench.statistics import summarize_episodes
from robotics_bench.summary import completion_status, read_ledger, read_object
from . import timing


def flags(parameters):
    result = []
    for key, value in parameters.items():
        if value is False:
            continue
        result.append("--" + key.replace("_", "-"))
        if value is True:
            continue
        result.extend(map(str, value if isinstance(value, list) else [value]))
    return result


def _audit_grid(point, rows):
    options = point["params"]
    expected = {
        (task, s, options["seed"] + i, delay, options["mapping"])
        for task in options["levels"]
        for s, delay in zip(
            options["sampling_steps"], point["latencies_ms"], strict=True
        )
        for i in range(options["episodes"])
    }
    actual = {
        (
            r["task"],
            r["sampling_steps"],
            r["env_seed"],
            r["requested_latency_ms"],
            r["delay_mapping"],
        )
        for r in rows
    }
    if actual != expected or len(actual) != len(rows):
        raise ValueError("Incomplete or mismatched KINETIX grid")
    return grid_summary(rows)


def audit(plan, point, output, reference=None):
    """Count genuine episodes only. A failed process never becomes a failed trial."""
    kind = plan["workflow"]
    if kind == "profile":
        return timing.audit_profile(plan, point, output)
    if kind == "synthetic":
        return timing.audit_synthetic(point, output)
    manifest = read_object(
        output / ("manifest.json" if kind == "pilot" else "case-manifest.json")
    )
    case_id = {"grid": "kinetix_rtc", "pilot": "cosmos_libero_pilot"}.get(
        kind, plan["case"]
    )
    if manifest["status"] != "completed" or manifest["case_id"] != case_id:
        raise ValueError(f"Incomplete or wrong case in {output}")
    if kind == "pilot":
        rows = json.loads((output / "summary.json").read_text())
        params = point["params"]
        names = [
            "original",
            "optimized-bf16",
            *("w8a8" if t == 0 else f"w4-t{t}" for t in params["tiers"]),
        ]
        if [r["id"] for r in rows] != names:
            raise ValueError("Incomplete pilot summary")
        for r in rows:
            _, ledger = read_ledger(output / r["id"])
            if (
                [x["init_state_id"] for x in ledger] != params["initial_states"]
                or r["episodes"] != len(ledger)
                or r["successes"] != sum(x["success"] for x in ledger)
            ):
                raise ValueError("Pilot episodes disagree with the plan or summary")
        return rows
    path, rows = read_ledger(output)
    if len(rows) != point["episodes"]:
        raise ValueError(f"Wrong number of episodes in {output}")
    if kind == "grid":
        return _audit_grid(point, rows)
    completion_status(path, rows, allow_partial=False)
    options = manifest["options"]
    actual = {**options, **options.get("optimizations", {})}
    actual["integer_tactic"] = actual.get("tactic")
    actual["quant_scope"] = (actual.get("scopes") or [None])[0]
    if "task_ids" in point["params"]:
        actual["task_ids"] = (
            "all"
            if options["task_ids"] is None
            else ",".join(map(str, options["task_ids"]))
        )
    for key, value in point["params"].items():
        if actual.get(key) != value:
            raise ValueError(f"{output}: manifest disagrees on {key}")
    if "task" in options and any(r["task"] != options["task"] for r in rows):
        raise ValueError(f"{output}: task differs from the plan")
    if reference:
        if plan["case"] == "cosmos_robocasa" and manifest.get("reference_run") != str(
            reference
        ):
            raise ValueError("Wrong RoboCasa reference")
        _, original = read_ledger(reference)

        def identities(records):
            return {(r["task"], r["init_state_id"], r.get("env_seed")) for r in records}

        if identities(original) != identities(rows):
            raise ValueError(f"{output}: initial states differ from baseline")
    return summarize_episodes(rows, max_steps=options.get("max_steps"))["overall"]


def profile_args(point, args):
    params = dict(point["params"], profile_id=args.profile_id)
    if args.power_mode is not None:
        params["power_mode"] = args.power_mode
    if point["id"] == "dynamicvla_dom":
        params["input"] = [p.expanduser().absolute() for p in args.input]
    command = ["measure", *flags(params)]
    return command + (["--cpu"] if args.cpu else ["--gpu", args.gpu])


def run_points(plan, points, root, args, invoke, *, bindings=None):
    """Preserve incomplete attempts and reuse only rechecked completions."""
    state_path = root / "status.json"
    state = read_object(state_path) if state_path.exists() else {}
    outputs = {}
    for i, point in enumerate(points, 1):
        key = point["id"]
        ref = outputs.get(point.get("baseline"))
        prior = state.get(key, {})
        if bindings and prior and prior.get("bindings") != bindings[key]:
            raise ValueError(
                f"Timing inputs changed for {key}. Choose a new --output-dir."
            )
        label = " ".join(
            f"{name}={value}"
            for name, value in point["params"].items()
            if name
            in (
                "task",
                "suite",
                "sampling_steps",
                "steps",
                "protocols",
                "schedule",
                "overlap_actions",
                "precision",
                "quant_tier",
                "task_id",
            )
        )
        print(f"[{i}/{len(points)}] {key} {label}", flush=True)
        if prior.get("status") == "completed":
            output = root / prior["output"]
            audit(plan, point, output, ref)
            outputs[key] = output
            print("  Verified, skipping", flush=True)
            continue
        attempt = prior.get("attempt", 0) + 1
        output = root / key / f"attempt-{attempt:03}"
        while output.exists():
            attempt += 1
            output = root / key / f"attempt-{attempt:03}"
        params = dict(point["params"])
        kind = plan["workflow"]
        if kind == "grid":
            steps = params["sampling_steps"]
            profile = root / f"{key}.csv"
            if not args.dry_run:
                with profile.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["sampling_steps", "latency_ms"])
                    writer.writerows(zip(steps, point["latencies_ms"], strict=True))
            params["levels"] = ",".join(params["levels"])
            params["sampling_steps"] = ",".join(map(str, steps))
            params["latency_profile"] = profile
        if ref and plan["case"] == "cosmos_robocasa":
            params["reference_run"] = ref
        if kind == "profile":
            action = ["profile", key]
            command = profile_args(point, args)
        else:
            action = ["pilot"] if kind == "pilot" else ["run", plan["case"]]
            if kind == "synthetic":
                action = [
                    "python",
                    "inference",
                    "benchmarks/inference/bench_synthetic.py",
                ]
            command = flags(params)
            if args.cpu:
                command.append("--cpu")
            elif args.gpu is not None:
                command.extend(["--gpu", args.gpu])
            if args.record_video:
                command.append("--record-video")
        command.extend(["--output-dir", str(output)])
        if args.dry_run:
            invoke(*action, *command)
        else:
            state[key] = dict(
                status="running",
                attempt=attempt,
                output=str(output.relative_to(root)),
                started_at=utc_now(),
            )
            if bindings:
                state[key]["bindings"] = bindings[key]
            write_json(state_path, state)
            try:
                invoke(*action, *command)
                audit(plan, point, output, ref)
            except BaseException as exc:
                state[key].update(
                    status="failed", finished_at=utc_now(), error=str(exc)
                )
                raise
            else:
                state[key].update(status="completed", finished_at=utc_now())
            finally:
                write_json(state_path, state)
        outputs[key] = output


def _score_line(key, label, status, scores=None):
    cells = ["—", "—", "—"]
    if scores:
        wins, n, chunks = scores
        cells = [
            f"{wins}/{n}",
            f"{wins / n:.1%}",
            f"{chunks:.2f}" if chunks is not None else "—",
        ]
    return f"| {key} | {label} | {status} | {' | '.join(cells)} |"


def point_report(plan, points, root, *, report):
    state = read_object(root / "status.json") if (root / "status.json").exists() else {}
    results = []
    lines = [
        "# Study results",
        "",
        "| Point | Configuration | Status | Successes | SR | Mean chunks on success |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    if plan["workflow"] == "synthetic":
        lines = [
            f"# Synthetic inference on {plan['profile_id']}",
            "",
            "| Model | Variant | Status | Samples | Wall median (ms) | GPU median (ms) |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
    elif plan["workflow"] == "profile":
        lines = [
            f"# Model forward latency on {plan['profile_id']}",
            "",
            "| Case | Steps | Status | Samples | Median (ms) | P95 (ms) |",
            "| --- | ---: | --- | ---: | ---: | ---: |",
        ]
    for point in points:
        key = point["id"]
        record = state.get(key, {"status": "pending"})
        status = record["status"]
        result = {**point, **record}
        results.append(result)
        if not report:
            continue
        label = " ".join(
            f"{k}={v}"
            for k, v in point["params"].items()
            if k
            in (
                "task",
                "suite",
                "task_id",
                "precision",
                "quant_tier",
                "schedule",
                "overlap_actions",
            )
        )
        if status != "completed":
            lines.append(_score_line(key, label or "—", status))
            continue
        output = root / record["output"]
        baseline = point.get("baseline")
        ref = root / state[baseline]["output"] if baseline else None
        metrics = result["metrics"] = audit(plan, point, output, ref)
        if plan["workflow"] == "synthetic":
            for item in metrics:
                lines.append(
                    f"| [{key}]({record['output']}/summary.json) | {item['id']} "
                    f"| {status} | {item['samples']} | {item['wall_median_ms']:.3f} | {item['gpu_median_ms']:.3f} |"
                )
        elif plan["workflow"] == "profile":
            for item in metrics:
                lines.append(
                    f"| [{key}]({record['output']}/measurements.json) | {item['sampling_steps']} "
                    f"| {status} | {item['samples']} | {item['median_ms']:.3f} | {item['p95_ms']:.3f} |"
                )
        elif plan["workflow"] == "static":
            chunks = metrics["successful_episodes"].get("mean_chunk_count")
            lines.append(
                _score_line(
                    key,
                    label,
                    status,
                    (metrics["successes"], metrics["episodes"], chunks),
                )
            )
        else:
            link = f"[{key}]({record['output']}/summary.md)"
            for item in metrics:
                name = (
                    f"{label} {item['id']}"
                    if plan["workflow"] == "pilot"
                    else f"{item['task']} s={item['sampling_steps']} {item['effective_latency_ms']:.3f} ms"
                )
                lines.append(
                    _score_line(
                        link,
                        name,
                        status,
                        (
                            item["successes"],
                            item["episodes"],
                            item.get("success_mean_chunk_count"),
                        ),
                    )
                )
    count = sum(row["status"] == "completed" for row in results)
    print(f"{count}/{len(points)} points complete")
    if report:
        summary = dict(case=plan["case"], completed=count, points=results)
        if "profile_id" in plan:
            summary.update(
                workflow=plan["workflow"],
                profile_id=plan["profile_id"],
                power_mode=plan["power_mode"],
            )
        write_json(root / "report.json", summary)
        (root / "report.md").write_text("\n".join(lines) + "\n")
        print(root / "report.md")
    else:
        for row in results:
            print(row["id"], row["status"], row.get("output", ""))
