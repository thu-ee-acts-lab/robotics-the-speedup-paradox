"""Audit raw timing samples before resuming a study or reporting results."""

import csv
import math
from statistics import median

from robotics_bench.measurement import SCOPE, read_samples
from robotics_bench.summary import read_object


def audit_profile(plan, point, output):
    meta = read_object(output / "manifest.json")
    work = meta["workload"]
    if (
        meta["case_id"] != point["id"]
        or meta["profile_id"] != plan["profile_id"]
        or meta["device"]["power_mode"] != plan["power_mode"]
        or meta["timing"] != "perf_counter_ns_synchronized_wall"
        or work["scope"] != SCOPE
        or work["weights"] != "random_init_timing_only"
        or not work["inputs"]
    ):
        raise ValueError(f"Unexpected timing workload in {output}")
    for key, value in point["params"].items():
        if key == "attn_backend" and value == "auto":
            if work[key] in ("torch", "transformer_engine"):
                continue
        if work[key] != value:
            raise ValueError(f"{output}: timing manifest disagrees on {key}")
    rows = read_samples(output, work)
    with (output / "latency.csv").open(newline="") as stream:
        replay = [
            (r["profile_id"], int(r["sampling_steps"]), float(r["latency_ms"]))
            for r in csv.DictReader(stream)
        ]
    if replay != [
        (plan["profile_id"], r["sampling_steps"], r["median_ms"]) for r in rows
    ]:
        raise ValueError(f"Replay CSV disagrees with raw samples in {output}")
    return [
        dict(
            sampling_steps=row["sampling_steps"],
            samples=len(row["samples_ms"]),
            median_ms=row["median_ms"],
            p95_ms=row["p95_ms"],
        )
        for row in rows
    ]


def audit_synthetic(point, output):
    data = read_object(output / "summary.json")
    params = point["params"]
    rows = data["results"]
    if (
        data["model"] != point["id"]
        or data["weights"] != "random_init_timing_only"
        or data["workload"] != params
        or [row["id"] for row in rows] != data["variant_ids"]
        or len(set(data["variant_ids"])) != len(rows)
        or {row["protocol"] for row in rows} != set(params["protocols"])
    ):
        raise ValueError(f"Incomplete or mismatched synthetic benchmark in {output}")
    results = []
    for row in rows:
        result = dict(id=row["id"], protocol=row["protocol"], samples=params["repeats"])
        for domain in ("wall", "gpu"):
            samples = row[f"{domain}_samples_ms"]
            if len(samples) != params["repeats"] or not all(
                type(x) in (float, int) and math.isfinite(x) and x > 0 for x in samples
            ):
                raise ValueError(f"Invalid {domain} samples in {output}")
            result[f"{domain}_median_ms"] = median(samples)
        results.append(result)
    return results
