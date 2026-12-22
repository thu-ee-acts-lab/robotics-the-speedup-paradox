"""Build a paired DynamicVLA DOM-CR replay from sequential A-last runs."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import re
import shutil
import subprocess
from statistics import fmean

from build_real_cases import DATA_DIR, read_jsonl


def timeline(controls, selections, dt):
    """Locate host events on the video clock between consecutive camera samples."""
    samples = [row["sample_wall_s"] for row in controls]
    starts = {}
    execution = []
    for i, row in enumerate(controls):
        kind = "hold" if row["held"] else "exec"
        if kind == "exec":
            starts.setdefault(row["chunk_id"], i * dt)
        if not execution or execution[-1]["kind"] != kind:
            execution.append(dict(kind=kind, start=i * dt))
        execution[-1]["end"] = (i + 1) * dt

    def sim_ms(t):
        i = bisect_right(samples, t) - 1
        if i < 0:
            return 0
        if i == len(samples) - 1:
            return len(samples) * dt
        fraction = (t - samples[i]) / (samples[i + 1] - samples[i])
        return round((i + fraction) * dt, 2)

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
        totalMs=len(samples) * dt,
        totalSteps=len(samples),
        inferBlocks=inference,
        execBlocks=execution,
        phases={k: dict(count=len(v), meanMs=fmean(v)) for k, v in times.items()},
    )


def export_video(source, dest):
    if dest.suffix == ".mp4":
        shutil.copy2(source, dest)
    else:
        # Chromium builds without H.264 support can still play the same frames.
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-an",
                "-c:v",
                "libvpx-vp9",
                "-threads",
                "2",
                "-deadline",
                "realtime",
                "-cpu-used",
                "5",
                "-crf",
                "26",
                "-b:v",
                "0",
                str(dest),
            ],
            check=True,
        )


def read_trials(root, videos, *, webm=False):
    """Pair only complete, unmodified sequential runs by scene and trial seed."""
    pairs = {}
    devices = set()
    for path in sorted(root.rglob("case-manifest.json")):
        manifest = json.loads(path.read_text())
        if (
            manifest.get("case_id") != "dynamicvla_dom"
            or manifest["status"] != "completed"
        ):
            continue
        opts = manifest["options"]
        if (
            opts["mode"] != "native-non-streaming"
            or opts.get("delay_mode") != "measured"
        ):
            continue
        step = opts["sampling_steps"]
        speed = opts["object_speed_scale"]
        if step not in (1, 2, 5, 10) or speed not in (1, 1.25):
            continue
        if opts["n_action_steps"] != 20 or opts["action_horizon"] != 20:
            raise ValueError(f"DOM-CR requires 20 actions per chunk in {path}")
        run = path.parent
        selections = defaultdict(list)
        for event in read_jsonl(run / "client-actions.jsonl"):
            if event.get("action_sent") and event["episode_id"] >= 0:
                selections[event["episode_id"]].append(event)
        for ep in read_jsonl(run / "episodes.jsonl"):
            i = ep["episode_id"]
            task, seed = ep["task"], ep["env_seed"]
            if not re.fullmatch(r"1-1_[\w.-]+", task):
                continue
            devices.add((opts["model_gpu"], opts["sim_gpu"]))
            key = f"{step}-{int(speed * 100)}"
            pair = pairs.setdefault((task, seed), dict(task=task, seed=seed, runs={}))
            if key in pair["runs"]:
                raise ValueError(f"Duplicate DOM-CR trial {task}, seed {seed}, {key}")
            controls = read_jsonl(run / f"episode-{i:06d}-controls.jsonl")
            if ep["control_dt_s"] != 0.04 or len(controls) != ep["primitive_steps"]:
                raise ValueError(f"Inconsistent DOM-CR control log in {run}")
            side = timeline(controls, selections[i], 40)
            video = run / f"episode-{i:06d}.mp4"
            url = None
            if video.exists():
                ext = "webm" if webm else "mp4"
                filename = f"dom-cr-{task}-{seed}-{key}.{ext}"
                export_video(video, videos / filename)
                url = f"./data/videos/{filename}"
            pair["runs"][key] = dict(
                **side,
                success=ep["success"],
                held=ep["held_control_steps"],
                video=url,
                videoSyncMode="sim_linear",
            )
    if not pairs:
        raise ValueError(f"No completed native sequential DOM-CR trials in {root}")
    if len(devices) != 1:
        raise ValueError("Use one model and simulator GPU pair per comparison")
    model, simulator = devices.pop()
    return dict(
        id="dom-cr",
        label={"zh": "DynamicVLA · 顺序控制", "en": "DynamicVLA · Sequential"},
        trials=list(pairs.values()),
        sharedGpu=model == simulator,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--webm",
        action="store_true",
        help="Encode VP9 with FFmpeg for browsers without H.264",
    )
    args = parser.parse_args()
    videos = args.data_dir / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    path = args.data_dir / "cases.json"
    cases = (
        json.loads(path.read_text()) if path.exists() else {"static": [], "dynamic": []}
    )
    case = read_trials(args.runs, videos, webm=args.webm)
    cases["dynamic"] = [case] + [c for c in cases["dynamic"] if c["id"] != case["id"]]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cases, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)
    print(
        f"Wrote {sum(len(t['runs']) for t in case['trials'])} DOM-CR episodes to {path}"
    )


if __name__ == "__main__":
    main()
