"""Project DOM inference and actuator events onto a shared simulation clock."""

from bisect import bisect_right
from collections import defaultdict
from statistics import fmean


def control_blocks(controls, dt):
    starts = {}
    execution = []
    for i, row in enumerate(controls):
        kind = "hold" if row["held"] else "exec"
        if kind == "exec":
            starts.setdefault(row["chunk_id"], i * dt)
        if not execution or execution[-1]["kind"] != kind:
            execution.append(dict(kind=kind, start=i * dt))
        execution[-1]["end"] = (i + 1) * dt

    return execution, starts


def video_clock(controls, dt):
    """Locate host events on the simulation clock between camera samples."""
    samples = [row["sample_wall_s"] for row in controls]

    def sim_ms(t):
        i = bisect_right(samples, t) - 1
        if i < 0:
            return 0
        if i == len(samples) - 1:
            return len(samples) * dt
        fraction = (t - samples[i]) / (samples[i + 1] - samples[i])
        return round((i + fraction) * dt, 2)

    return sim_ms


def timeline(controls, selections, dt):
    execution, starts = control_blocks(controls, dt)
    sim_ms = video_clock(controls, dt)
    inference = []
    times = defaultdict(list)
    for event in selections:
        phase = event["phase"]
        start, end = event["started_wall_s"], event["finished_wall_s"]
        times[phase].append(1000 * (end - start))
        if phase == "refill":
            chunk = event["selected_action"]["chunk_id"]
            inference.append(
                dict(
                    id=chunk,
                    start=sim_ms(start),
                    end=sim_ms(end),
                    obsTime=event["observation_index"] * dt,
                    releaseTime=starts.get(chunk),
                )
            )
    return dict(
        totalMs=len(controls) * dt,
        totalSteps=len(controls),
        inferBlocks=inference,
        execBlocks=execution,
        phases={k: dict(count=len(v), meanMs=fmean(v)) for k, v in times.items()},
    )


def study_timeline(controls, events, dt, *, virtual_ms=None):
    """The block ends at release. The connector ends at first actual use."""
    execution, starts = control_blocks(controls, dt)
    duration = len(controls) * dt
    if virtual_ms is None:
        sim_ms = video_clock(controls, dt)
    else:
        releases = {
            event["chunk_id"]: event["release_sim_seconds"] * 1000
            for event in events
            if event.get("release_sim_seconds") is not None
        }
    inference = []
    for event in events:
        if event["kind"] != "chunk_generated":
            continue
        chunk = event["chunk_id"]
        observation = event["observation_index"] * dt
        if virtual_ms is None:
            start = sim_ms(event.get("worker_started_wall_s", event["started_wall_s"]))
            end = sim_ms(event.get("released_wall_s", event["finished_wall_s"]))
        else:
            start = observation
            # An in-flight chunk can outlast the episode and have no receipt.
            end = releases.get(chunk, start + virtual_ms)
        inference.append(
            dict(
                id=chunk,
                start=start,
                end=min(round(end, 6), duration),
                obsTime=observation,
                releaseTime=starts.get(chunk),
            )
        )
    return dict(
        totalMs=duration,
        totalSteps=len(controls),
        inferBlocks=inference,
        execBlocks=execution,
    )
