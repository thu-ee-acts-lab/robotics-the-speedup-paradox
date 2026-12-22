"""Build real-run frontend replay bundles (bilingual ZH/EN) from repository logs and videos.

Reads real static and dynamic runs under ``runs/`` (``requests.jsonl``,
``episodes.jsonl``, ``paper-async.json``, ``client-actions.jsonl``,
``measurements.json``, and recorded H.264 ``.mp4`` videos) and writes:

- ``frontend/data/cases.json``: exact timelines reconstructed from logs
- ``frontend/data/videos/*.mp4``: real H.264 experiment videos
"""

from __future__ import annotations

import json
import math
import shutil
import statistics
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = Path(__file__).resolve().parent
DATA_DIR = FRONTEND_DIR / "data"
VIDEOS_DIR = DATA_DIR / "videos"

# Real measured Cosmos-RoboCasa complete-call latencies from
# docs/cosmos-quantization.md (round12-precision-final) &
# docs/cross-device-inference-benchmarks.md (Table 3.1).
COSMOS_ROBOCASA_HW_PROFILES: list[dict[str, Any]] = [
    {
        "id": "ada_bf16",
        "label": {
            "zh": "RTX 6000 Ada · BF16 (495 ms)",
            "en": "RTX 6000 Ada · BF16 (495 ms)",
        },
        "tInfMs": 495.08,
    },
    {
        "id": "ada_int4",
        "label": {
            "zh": "RTX 6000 Ada · INT4 (260 ms)",
            "en": "RTX 6000 Ada · INT4 (260 ms)",
        },
        "tInfMs": 260.20,
    },
    {
        "id": "thor_bf16",
        "label": {
            "zh": "AGX Thor · BF16 (1720 ms)",
            "en": "AGX Thor · BF16 (1720 ms)",
        },
        "tInfMs": 1720.31,
    },
    {
        "id": "thor_nvfp4",
        "label": {
            "zh": "AGX Thor · NVFP4 (525 ms)",
            "en": "AGX Thor · NVFP4 (525 ms)",
        },
        "tInfMs": 524.51,
    },
    {
        "id": "orin_bf16",
        "label": {
            "zh": "AGX Orin · BF16 (3162 ms)",
            "en": "AGX Orin · BF16 (3162 ms)",
        },
        "tInfMs": 3162.09,
    },
    {
        "id": "orin_int4",
        "label": {
            "zh": "AGX Orin · INT4 (1143 ms)",
            "en": "AGX Orin · INT4 (1143 ms)",
        },
        "tInfMs": 1142.86,
    },
]

QUANT_TIERS: list[tuple[str, str, str, str]] = [
    ("tier-00", "tier-00", "W8A8 · T0", "W8A8 · T0"),
    ("tier-03", "tier-03", "混合 W4/W8 · T3", "Mixed W4/W8 · T3"),
    ("tier-04", "tier-04", "混合 W4/W8 · T4", "Mixed W4/W8 · T4"),
    ("tier-10", "tier-10", "全 W4A4 · T10", "All W4A4 · T10"),
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for raw_line in stream:
            line = raw_line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def copy_video(src: Path, dest_name: str) -> str:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    dest = VIDEOS_DIR / dest_name
    shutil.copy2(src, dest)
    return f"./data/videos/{dest_name}"


def load_pq2_tier_latencies(pq2_root: Path, task: str) -> dict[str, float]:
    meas = json.loads(
        (pq2_root / "inference-timing" / task / "measurements.json").read_text(
            encoding="utf-8"
        )
    )
    out: dict[str, float] = {}
    for item in meas:
        samples = item.get("samples_ms") or []
        if samples:
            out[str(item["id"])] = float(statistics.median(samples))
    return out


def build_static_side(
    *,
    run_dir: Path,
    video_rel: str,
    dest_video_name: str,
    title_zh: str,
    title_en: str,
    t_inf_ms: float,
    init_state_id: int | None = None,
    t_act_ms_override: float | None = None,
    use_logged_rpc_wall: bool = False,
) -> dict[str, Any]:
    """Reconstruct a static timeline directly from requests.jsonl + episodes.jsonl."""
    eps = read_jsonl(run_dir / "episodes.jsonl")
    if init_state_id is not None:
        ep = next(r for r in eps if int(r.get("init_state_id", 0)) == init_state_id)
    else:
        ep = eps[0]
        init_state_id = int(ep.get("init_state_id", 0))

    reqs = read_jsonl(run_dir / "requests.jsonl")
    pa_path = run_dir / "paper-async.json"
    pa = json.loads(pa_path.read_text(encoding="utf-8")) if pa_path.is_file() else {}

    inf_rows = [
        r
        for r in reqs
        if r.get("kind", "inference") == "inference"
        and int(r.get("init_state_id", init_state_id)) == init_state_id
    ]
    inf_rows.sort(key=lambda r: int(r.get("inference_index", 0)))

    total_steps = int(ep["primitive_steps"])
    if t_act_ms_override is not None:
        t_act_ms = float(t_act_ms_override)
    elif ep.get("control_dt_seconds"):
        t_act_ms = float(ep["control_dt_seconds"]) * 1000.0
    elif pa.get("timing", {}).get("action_time_ms"):
        t_act_ms = float(pa["timing"]["action_time_ms"])
    else:
        t_act_ms = 50.0

    max_offset = max(
        (int(r.get("history_offset_steps", 0)) for r in inf_rows),
        default=0,
    )
    is_async = pa.get("schedule") == "paper_async" or max_offset > 0

    step_start_wall: list[float] = [0.0] * (total_steps + 1)
    infer_blocks: list[dict[str, Any]] = []
    exec_blocks: list[dict[str, Any]] = []
    wall_cursor = 0.0
    wait_ms = 0.0

    for idx, row in enumerate(inf_rows):
        ctrl_step = int(row["control_step"])
        obs_step = int(row.get("observation_step", ctrl_step))
        offset = int(row.get("history_offset_steps", max(0, ctrl_step - obs_step)))
        end_step = (
            min(total_steps, int(inf_rows[idx + 1]["control_step"]))
            if idx + 1 < len(inf_rows)
            else total_steps
        )
        call_inf_ms = (
            float(row["rpc_wall_seconds"]) * 1000.0
            if use_logged_rpc_wall and row.get("rpc_wall_seconds") is not None
            else float(t_inf_ms)
        )

        if idx == 0 or offset == 0:
            obs_wall = wall_cursor
        else:
            obs_wall = step_start_wall[min(obs_step, total_steps)]

        inf_start = obs_wall
        inf_end = inf_start + call_inf_ms
        infer_blocks.append(
            {
                "id": int(row.get("inference_index", idx + 1)),
                "start": round(inf_start, 2),
                "end": round(inf_end, 2),
                "obsTime": round(obs_wall, 2),
                "releaseTime": round(inf_end, 2),
                "obsAge": offset,
            }
        )

        if inf_end > wall_cursor + 1e-6:
            exec_blocks.append(
                {
                    "start": round(wall_cursor, 2),
                    "end": round(inf_end, 2),
                    "kind": "idle" if (idx == 0 or not is_async) else "wait",
                }
            )
            wait_ms += inf_end - wall_cursor
            wall_cursor = inf_end

        next_obs = (
            int(inf_rows[idx + 1].get("observation_step", total_steps))
            if idx + 1 < len(inf_rows)
            and int(inf_rows[idx + 1].get("history_offset_steps", 0)) > 0
            else total_steps + 1
        )

        run_kind: str | None = None
        run_start = wall_cursor
        for step in range(ctrl_step, end_step):
            step_start_wall[step] = wall_cursor
            step_kind = "overlap" if (is_async and step >= next_obs) else "exec"
            if run_kind is None:
                run_kind = step_kind
                run_start = wall_cursor
            elif step_kind != run_kind:
                exec_blocks.append(
                    {
                        "start": round(run_start, 2),
                        "end": round(wall_cursor, 2),
                        "kind": run_kind,
                    }
                )
                run_kind = step_kind
                run_start = wall_cursor
            wall_cursor += t_act_ms
        if run_kind is not None and wall_cursor > run_start:
            exec_blocks.append(
                {
                    "start": round(run_start, 2),
                    "end": round(wall_cursor, 2),
                    "kind": run_kind,
                }
            )
        step_start_wall[end_step] = wall_cursor

    video_url = copy_video(run_dir / video_rel, dest_video_name)
    ok = bool(ep.get("success"))
    inf_tag = "" if use_logged_rpc_wall else f"{t_inf_ms:.0f} ms/次 · "
    inf_tag_en = "" if use_logged_rpc_wall else f"{t_inf_ms:.0f} ms/call · "
    total_s = wall_cursor / 1000.0
    return {
        "title": {"zh": title_zh, "en": title_en},
        "meta": {
            "zh": f"总计 {total_s:.2f}s（等待 {wait_ms / 1000:.2f}s）· {inf_tag}{total_steps} 步 · {'成功' if ok else '失败'}",
            "en": f"total {total_s:.2f}s (wait {wait_ms / 1000:.2f}s) · {inf_tag_en}{total_steps} steps · {'Success' if ok else 'Fail'}",
        },
        "video": video_url,
        "videoSyncMode": "step_freeze",
        "totalMs": round(wall_cursor, 2),
        "totalSteps": total_steps,
        "tActMs": t_act_ms,
        "inferBlocks": infer_blocks,
        "execBlocks": exec_blocks,
    }


def build_pq2_quant_case(
    *,
    pq2_root: Path,
    task: str,
    case_id: str,
    label_zh: str,
    label_en: str,
    init_state_id: int = 1,
    default_variant: int = 2,
) -> dict[str, Any]:
    """Build a static progressive-quantization comparison case (BF16 vs T0/T3/T4/T10)."""
    lat_map = load_pq2_tier_latencies(pq2_root, task)
    bf16_ms = lat_map["original"]
    bf16_dir = pq2_root / task / "reference-bf16/attempt-001"
    bf16_side = build_static_side(
        run_dir=bf16_dir,
        video_rel=f"videos/{task}/init_{init_state_id:03d}_success.mp4",
        dest_video_name=f"pq2_{task.lower()}_i{init_state_id}_bf16.mp4",
        title_zh="BF16 基线",
        title_en="BF16 Baseline",
        t_inf_ms=bf16_ms,
        init_state_id=init_state_id,
    )

    variants: list[dict[str, Any]] = []
    for tier_dir_name, meas_key, name_zh, name_en in QUANT_TIERS:
        tier_dir = pq2_root / task / tier_dir_name / "attempt-001"
        eps = read_jsonl(tier_dir / "episodes.jsonl")
        ep = next(r for r in eps if int(r["init_state_id"]) == init_state_id)
        suffix = "success" if ep.get("success") else "fail"
        t_ms = lat_map[meas_key]
        right_side = build_static_side(
            run_dir=tier_dir,
            video_rel=f"videos/{task}/init_{init_state_id:03d}_{suffix}.mp4",
            dest_video_name=f"pq2_{task.lower()}_i{init_state_id}_{tier_dir_name}.mp4",
            title_zh=name_zh,
            title_en=name_en,
            t_inf_ms=t_ms,
            init_state_id=init_state_id,
        )
        b_tot = bf16_side["totalMs"] / 1000.0
        r_tot = right_side["totalMs"] / 1000.0
        variants.append(
            {
                "id": f"{case_id}_{tier_dir_name}",
                "label": {
                    "zh": f"{name_zh}（{t_ms:.0f} ms → {r_tot:.1f}s vs {b_tot:.1f}s）",
                    "en": f"{name_en} ({t_ms:.0f} ms → {r_tot:.1f}s vs {b_tot:.1f}s)",
                },
                "left": bf16_side,
                "right": right_side,
            }
        )

    return {
        "id": case_id,
        "label": {"zh": label_zh, "en": label_en},
        "variants": variants,
        "defaultVariant": default_variant,
    }


def build_async_span_case(
    *,
    sp_root: Path,
    task: str,
    case_id: str,
    label_zh: str,
    label_en: str,
    init_state_id: int,
    t_inf_ms: float = 495.08,
) -> dict[str, Any]:
    """Build a static async overlap-span sweep case (n' = 0, 1, 2, 3, 4, 5)."""
    p2_dir = sp_root / task / task / "original-bf16/paper_async/attempt-002"
    if not (p2_dir / "episodes.jsonl").is_file():
        p2_dir = sp_root / task / task / "original-bf16/paper_async/attempt-001"

    dirs: dict[int, Path] = {
        0: sp_root / task / task / "original-bf16/sync/attempt-001",
        1: sp_root / "async-sweep" / task / "nprime-1/attempt-001",
        2: p2_dir,
        3: sp_root / "async-sweep" / task / "nprime-3/attempt-001",
        4: sp_root / "async-sweep" / task / "nprime-4/attempt-001",
        5: sp_root / "async-sweep" / task / "nprime-5/attempt-001",
    }

    sides: dict[int, dict[str, Any]] = {}
    for np_val, d in dirs.items():
        eps = read_jsonl(d / "episodes.jsonl")
        ep = next(r for r in eps if int(r["init_state_id"]) == init_state_id)
        suffix = "success" if ep.get("success") else "fail"
        title_zh = "同步（n' = 0）" if np_val == 0 else f"异步（n' = {np_val}）"
        title_en = "Sync (n' = 0)" if np_val == 0 else f"paper_async (n' = {np_val})"
        sides[np_val] = build_static_side(
            run_dir=d,
            video_rel=f"videos/{task}/init_{init_state_id:03d}_{suffix}.mp4",
            dest_video_name=f"async_span_{task.lower()}_i{init_state_id}_n{np_val}.mp4",
            title_zh=title_zh,
            title_en=title_en,
            t_inf_ms=t_inf_ms,
            init_state_id=init_state_id,
        )

    sync_tot = sides[0]["totalMs"] / 1000.0
    variants: list[dict[str, Any]] = []
    for np_val in (1, 2, 3, 4, 5):
        r_tot = sides[np_val]["totalMs"] / 1000.0
        variants.append(
            {
                "id": f"{case_id}_n0_vs_n{np_val}",
                "label": {
                    "zh": f"n'=0 vs n'={np_val}（{sync_tot:.1f}s vs {r_tot:.1f}s）",
                    "en": f"n'=0 vs n'={np_val} ({sync_tot:.1f}s vs {r_tot:.1f}s)",
                },
                "left": sides[0],
                "right": sides[np_val],
            }
        )
    # Direct comparison of optimal span (n'=4) vs over-stretched span (n'=5)
    t4 = sides[4]["totalMs"] / 1000.0
    t5 = sides[5]["totalMs"] / 1000.0
    variants.append(
        {
            "id": f"{case_id}_n4_vs_n5",
            "label": {
                "zh": f"n'=4 vs n'=5（{t4:.1f}s vs {t5:.1f}s）",
                "en": f"n'=4 vs n'=5 ({t4:.1f}s vs {t5:.1f}s)",
            },
            "left": sides[4],
            "right": sides[5],
        }
    )

    return {
        "id": case_id,
        "label": {"zh": label_zh, "en": label_en},
        "variants": variants,
        "defaultVariant": len(variants) - 1,
    }


def build_kinetix_side(
    *,
    run_dir: Path,
    cell_index: int,
    dest_video_name: str,
    title_zh: str,
    title_en: str,
) -> dict[str, Any]:
    """Reconstruct a KINETIX timeline directly from logged sim times and old_weights."""
    eps = read_jsonl(run_dir / "episodes.jsonl")
    ep = next(row for row in eps if int(row["cell_index"]) == cell_index)
    reqs = [
        row
        for row in read_jsonl(run_dir / "requests.jsonl")
        if int(row["cell_index"]) == cell_index
    ]

    infer_blocks: list[dict[str, Any]] = []
    exec_blocks: list[dict[str, Any]] = []
    max_ms = float(ep["simulated_seconds"]) * 1000.0
    blend_count = 0

    for row in reqs:
        if row["kind"] == "inference":
            start_ms = float(row["observation_sim_seconds"]) * 1000.0
            end_ms = float(row["release_sim_seconds"]) * 1000.0
            vis_end = max(end_ms, start_ms + 4.0)
            infer_blocks.append(
                {
                    "id": int(row["inference_index"]),
                    "start": round(start_ms, 2),
                    "end": round(vis_end, 2),
                    "obsTime": round(start_ms, 2),
                    "releaseTime": round(end_ms, 2),
                }
            )
            max_ms = max(max_ms, vis_end)
        elif row["kind"] == "control":
            start_ms = float(row["start_sim_seconds"]) * 1000.0
            end_ms = float(row["end_sim_seconds"]) * 1000.0
            weights = row.get("old_weights") or [0.0, 0.0]
            avg_old = sum(float(w) for w in weights) / max(1, len(weights))
            if avg_old >= 0.999:
                kind = "stale"
            elif avg_old > 0.001:
                kind = "blend"
                blend_count += 1
            else:
                kind = "exec"
            block: dict[str, Any] = {
                "start": round(start_ms, 2),
                "end": round(end_ms, 2),
                "kind": kind,
            }
            if kind == "blend":
                block["oldRatio"] = round(avg_old, 3)
            exec_blocks.append(block)
            max_ms = max(max_ms, end_ms)

    video_url = copy_video(run_dir / ep["video_path"], dest_video_name)
    ok = bool(ep.get("success"))
    eff_lat = float(ep["effective_latency_ms"])
    return {
        "title": {"zh": title_zh, "en": title_en},
        "meta": {
            "zh": f"总计 {max_ms / 1000:.2f}s · {eff_lat:.1f} ms · {ep['primitive_steps']} 步 · {'成功' if ok else '超时失败'}",
            "en": f"total {max_ms / 1000:.2f}s · {eff_lat:.1f} ms · {ep['primitive_steps']} steps · {'Success' if ok else 'Timeout'}",
        },
        "video": video_url,
        "videoSyncMode": "sim_linear",
        "totalMs": round(max_ms, 2),
        "totalSteps": int(ep["primitive_steps"]),
        "inferBlocks": infer_blocks,
        "execBlocks": exec_blocks,
    }


def build_kinetix_paper_side(
    *,
    video_src: Path,
    dest_video_name: str,
    title_zh: str,
    title_en: str,
    primitive_steps: int,
    latency_ms: float,
    success: bool,
    flow_steps: int,
) -> dict[str, Any]:
    """Reconstruct exact deterministic KINETIX fine-mapping timeline for paper recordings."""
    t_act_ms = 1000.0 / 30.0
    execute_horizon = 4
    total_ms = primitive_steps * t_act_ms
    delay_steps = min(float(execute_horizon), max(0.0, latency_ms / t_act_ms))
    full_old = int(math.floor(delay_steps))
    frac = delay_steps - full_old

    infer_blocks: list[dict[str, Any]] = []
    exec_blocks: list[dict[str, Any]] = []
    blend_count = 0

    for step in range(primitive_steps):
        chunk_idx = step // execute_horizon
        in_chunk = step % execute_horizon
        start_ms = step * t_act_ms
        end_ms = start_ms + t_act_ms
        if in_chunk == 0:
            vis_end = max(start_ms + latency_ms, start_ms + 3.0)
            infer_blocks.append(
                {
                    "id": chunk_idx + 1,
                    "start": round(start_ms, 2),
                    "end": round(min(total_ms, vis_end), 2),
                    "obsTime": round(start_ms, 2),
                    "releaseTime": round(min(total_ms, start_ms + latency_ms), 2),
                }
            )
        if in_chunk < full_old:
            exec_blocks.append(
                {"start": round(start_ms, 2), "end": round(end_ms, 2), "kind": "stale"}
            )
        elif in_chunk == full_old and frac > 1e-4:
            blend_count += 1
            exec_blocks.append(
                {
                    "start": round(start_ms, 2),
                    "end": round(end_ms, 2),
                    "kind": "blend",
                    "oldRatio": round(frac, 3),
                }
            )
        else:
            exec_blocks.append(
                {"start": round(start_ms, 2), "end": round(end_ms, 2), "kind": "exec"}
            )

    video_url = copy_video(video_src, dest_video_name)
    return {
        "title": {"zh": title_zh, "en": title_en},
        "meta": {
            "zh": f"总计 {total_ms / 1000:.2f}s · {flow_steps} 步采样 · {latency_ms:.1f} ms · {'成功' if success else '失败'}",
            "en": f"total {total_ms / 1000:.2f}s · N={flow_steps} · {latency_ms:.1f} ms · {'Success' if success else 'Fail'}",
        },
        "video": video_url,
        "videoSyncMode": "sim_linear",
        "totalMs": round(total_ms, 2),
        "totalSteps": primitive_steps,
        "inferBlocks": infer_blocks,
        "execBlocks": exec_blocks,
    }


def build_dom_side(
    *,
    run_dir: Path,
    episode_id: int,
    dest_video_name: str,
    title_zh: str,
    title_en: str,
    steps_tag_zh: str = "",
    steps_tag_en: str = "",
) -> dict[str, Any]:
    """Use simulator controls for execution and request events for chunk timing."""
    eps = read_jsonl(run_dir / "episodes.jsonl")
    ep = next(row for row in eps if int(row["episode_id"]) == episode_id)
    reqs = [
        row
        for row in read_jsonl(run_dir / "requests.jsonl")
        if int(row.get("episode_id", -1)) == episode_id
    ]
    controls = run_dir / f"episode-{episode_id:06d}-controls.jsonl"
    if controls.is_file():
        executed = {
            row["control_index"] for row in read_jsonl(controls) if not row["held"]
        }
    else:
        # Legacy exports may lack the simulator ledger.
        executed = {
            row["observation_index"]
            for row in read_jsonl(run_dir / "client-actions.jsonl")
            if row.get("episode_id") == episode_id and row.get("action_sent")
        }

    dt_ms = float(ep.get("control_dt_s", 0.04)) * 1000
    total_steps = int(ep["primitive_steps"])
    total_ms = total_steps * dt_ms

    recv_step_by_chunk: dict[int, int] = {}
    for row in reqs:
        if row["kind"] in ("chunk_received", "chunk_expired"):
            recv_step_by_chunk[int(row["chunk_id"])] = int(
                row["receive_observation_index"]
            )

    infer_blocks: list[dict[str, Any]] = []
    latencies: list[float] = []
    for row in reqs:
        if row["kind"] != "chunk_generated":
            continue
        cid = int(row["chunk_id"])
        if "chunk_observation_sim_time_s" in row:
            obs_ms = float(row["chunk_observation_sim_time_s"]) * 1000.0
        else:
            obs_ms = float(row.get("observation_index", 0)) * dt_ms

        if ep.get("virtual_latency_ms") is not None:
            total_lat_ms = float(ep["virtual_latency_ms"])
        elif row.get("effective_service_ms") is not None:
            total_lat_ms = float(row["effective_service_ms"])
        elif "worker_compute_ms" in row:
            total_lat_ms = float(row.get("worker_compute_ms", 0.0)) + float(
                row.get("extra_delay_actual_ms", 0.0)
            )
        else:
            total_lat_ms = float(row.get("model_host_duration_s", 0.0)) * 1000.0

        latencies.append(total_lat_ms)
        end_ms = min(total_ms, obs_ms + max(dt_ms, total_lat_ms))
        rel_step = recv_step_by_chunk.get(cid)
        if ep.get("virtual_latency_ms") is not None:
            rel_ms = end_ms = min(total_ms, obs_ms + total_lat_ms)
        elif rel_step is not None:
            # A measured wall duration and a simulator tick are different clocks.
            rel_ms = end_ms = min(total_ms, rel_step * dt_ms)
        else:
            rel_ms = end_ms
        infer_blocks.append(
            {
                "id": cid,
                "start": round(obs_ms, 2),
                "end": round(end_ms, 2),
                "obsTime": round(obs_ms, 2),
                "releaseTime": round(rel_ms, 2),
            }
        )

    exec_blocks: list[dict[str, Any]] = []
    run_kind: str | None = None
    run_start = 0.0
    for step in range(total_steps):
        cur_ms = step * dt_ms
        kind = "exec" if step in executed else "hold"
        if run_kind is None:
            run_kind = kind
            run_start = cur_ms
        elif kind != run_kind:
            exec_blocks.append(
                {
                    "start": round(run_start, 2),
                    "end": round(cur_ms, 2),
                    "kind": run_kind,
                }
            )
            run_kind = kind
            run_start = cur_ms
    if run_kind is not None:
        exec_blocks.append(
            {
                "start": round(run_start, 2),
                "end": round(total_ms, 2),
                "kind": run_kind,
            }
        )

    video_url = copy_video(
        run_dir / f"episode-{episode_id:06d}.mp4",
        dest_video_name,
    )
    ok = bool(ep.get("success"))
    mean_lat = sum(latencies) / max(1, len(latencies))
    zh_prefix = f"{steps_tag_zh} · " if steps_tag_zh else ""
    en_prefix = f"{steps_tag_en} · " if steps_tag_en else ""
    return {
        "title": {"zh": title_zh, "en": title_en},
        "meta": {
            "zh": f"总计 {total_ms / 1000:.2f}s · {zh_prefix}推理 ~{mean_lat:.0f} ms · Hold {ep['held_control_steps']} 步 · {'成功' if ok else '超时'}",
            "en": f"total {total_ms / 1000:.2f}s · {en_prefix}~{mean_lat:.0f} ms · {ep['held_control_steps']} held · {'Success' if ok else 'Timeout'}",
        },
        "video": video_url,
        "videoSyncMode": "sim_linear",
        "totalMs": round(total_ms, 2),
        "totalSteps": total_steps,
        "inferBlocks": infer_blocks,
        "execBlocks": exec_blocks,
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    pq2 = REPO_ROOT / "runs/static/cosmos_robocasa/progressive_quantization_002"
    dom_root = REPO_ROOT / "runs/dynamic/dynamicvla_dom"
    dom_avocado_base = (
        dom_root
        / "streaming_latency_dense_002/blocks/block-00"
        / "1-1_place_franka_avocado05d_O02_01048620_1690"
    )
    kinetix_smoke = REPO_ROOT / "runs/dynamic/kinetix/native_blend_owned_smoke_002"
    kx_v2 = REPO_ROOT / "runs/dynamic/kinetix/paper_latency_videos_002/paper/clean"
    kx_v3 = REPO_ROOT / "runs/dynamic/kinetix/paper_latency_videos_003/paper/clean"

    # --- STATIC CASES ---
    # 1. Quantization Speedup Paradox: TurnOffSinkFaucet init_005
    #    BF16 (714ms -> 15.09s) vs T0 (403ms -> 20.10s OK), T3 (392ms -> 11.72s OK),
    #    T4 (387ms -> 29.16s OK!), T10 (331ms -> 35.60s FAIL)
    quant_faucet = build_pq2_quant_case(
        pq2_root=pq2,
        task="TurnOffSinkFaucet",
        case_id="cosmos_quant_faucet",
        label_zh="Cosmos 量化 · 关闭水龙头",
        label_en="Cosmos Quant · TurnOffFaucet",
        init_state_id=5,
        default_variant=2,
    )
    # 2. Quantization Speedup Paradox: CloseDrawer init_007
    #    BF16 (714ms -> 16.65s) vs T0 (403ms -> 13.18s OK), T3 (393ms -> 12.42s OK),
    #    T4 (388ms -> 26.13s OK!), T10 (331ms -> 35.60s FAIL)
    quant_close_drawer = build_pq2_quant_case(
        pq2_root=pq2,
        task="CloseDrawer",
        case_id="cosmos_quant_close_drawer",
        label_zh="Cosmos 量化 · 关闭抽屉",
        label_en="Cosmos Quant · CloseDrawer",
        init_state_id=7,
        default_variant=2,
    )
    # 3. Async Overlap-Span Sweeps (n' = 0, 1, 2, 3, 4, 5)
    sp_root = REPO_ROOT / "runs/static/cosmos_robocasa/subtasks_precision_async_001"
    async_span_drawer = build_async_span_case(
        sp_root=sp_root,
        task="OpenDrawer",
        case_id="cosmos_async_span_drawer",
        label_zh="Cosmos 异步跨度 · 打开抽屉",
        label_en="Cosmos Async Span · OpenDrawer",
        init_state_id=0,
    )
    async_span_microwave = build_async_span_case(
        sp_root=sp_root,
        task="TurnOffMicrowave",
        case_id="cosmos_async_span_microwave",
        label_zh="Cosmos 异步跨度 · 关闭微波炉",
        label_en="Cosmos Async Span · TurnOffMicrowave",
        init_state_id=0,
    )

    # 4. Static Async + Cross-Device Hardware (Cosmos TurnOffMicrowave)
    cosmos_async_variants: list[dict[str, Any]] = []
    for prof in COSMOS_ROBOCASA_HW_PROFILES:
        cosmos_async_variants.append(
            {
                "id": prof["id"],
                "label": prof["label"],
                "left": build_static_side(
                    run_dir=REPO_ROOT / "runs/static/cosmos_robocasa/sync_smoke_001",
                    video_rel="videos/TurnOffMicrowave/init_000_success.mp4",
                    dest_video_name="cosmos_robocasa_sync.mp4",
                    title_zh="同步 Sync",
                    title_en="Sync",
                    t_inf_ms=prof["tInfMs"],
                ),
                "right": build_static_side(
                    run_dir=REPO_ROOT
                    / "runs/static/cosmos_robocasa/paper_async_smoke_001",
                    video_rel="videos/TurnOffMicrowave/init_000_success.mp4",
                    dest_video_name="cosmos_robocasa_async.mp4",
                    title_zh="异步 paper_async",
                    title_en="paper_async",
                    t_inf_ms=prof["tInfMs"],
                ),
            }
        )

    # 5. LingBot-VA + RoboTwin Dual-Arm Async
    lingbot_case = {
        "id": "lingbot_robotwin_bottle",
        "label": {
            "zh": "LingBot-VA 异步 · 扶正水瓶",
            "en": "LingBot-VA Async · Adjust Bottle",
        },
        "variants": [
            {
                "id": "lingbot_measured",
                "label": {"zh": "实测 RPC 时延", "en": "Measured RPC Latency"},
                "left": build_static_side(
                    run_dir=REPO_ROOT / "runs/static/lingbot_robotwin/sync_smoke_003",
                    video_rel="videos/adjust_bottle/init_10000_success.mp4",
                    dest_video_name="lingbot_robotwin_sync.mp4",
                    title_zh="同步 Sync",
                    title_en="Sync",
                    t_inf_ms=7000.0,
                    t_act_ms_override=50.0,
                    use_logged_rpc_wall=True,
                ),
                "right": build_static_side(
                    run_dir=REPO_ROOT
                    / "runs/static/lingbot_robotwin/paper_async_smoke_001",
                    video_rel="videos/adjust_bottle/init_10000_success.mp4",
                    dest_video_name="lingbot_robotwin_async.mp4",
                    title_zh="异步 paper_async",
                    title_en="paper_async",
                    t_inf_ms=7000.0,
                    t_act_ms_override=50.0,
                    use_logged_rpc_wall=True,
                ),
            }
        ],
        "defaultVariant": 0,
    }

    # --- DYNAMIC CASES ---
    # 1. DynamicVLA + DOM: Real 2-step vs 10-step diffusion + real delay sweep
    dom_steps_2 = build_dom_side(
        run_dir=dom_root / "frontend_steps2_avocado",
        episode_id=0,
        dest_video_name="dom_avocado_steps2.mp4",
        title_zh="2 步扩散",
        title_en="2 Diffusion Steps",
        steps_tag_zh="2 步",
        steps_tag_en="2-step",
    )
    dom_steps_10 = build_dom_side(
        run_dir=dom_root / "frontend_steps10_avocado",
        episode_id=0,
        dest_video_name="dom_avocado_steps10.mp4",
        title_zh="10 步扩散",
        title_en="10 Diffusion Steps",
        steps_tag_zh="10 步",
        steps_tag_en="10-step",
    )
    dom_left_150 = build_dom_side(
        run_dir=dom_avocado_base / "delay-150/attempt-001",
        episode_id=0,
        dest_video_name="dom_avocado_150ms.mp4",
        title_zh="10 步（+150 ms）",
        title_en="10-Step (+150 ms)",
    )
    dom_variants: list[dict[str, Any]] = [
        {
            "id": "dom_steps_2_vs_10",
            "label": {
                "zh": "扩散步数：2 步 vs 10 步",
                "en": "Diffusion Steps: 2 vs 10",
            },
            "left": dom_steps_2,
            "right": dom_steps_10,
        }
    ]
    for extra_ms in (300, 400, 450):
        dom_variants.append(
            {
                "id": f"dom_delay_{extra_ms}",
                "label": {
                    "zh": f"延迟扫描：+150 ms vs +{extra_ms} ms",
                    "en": f"Delay Sweep: +150 ms vs +{extra_ms} ms",
                },
                "left": dom_left_150,
                "right": build_dom_side(
                    run_dir=dom_avocado_base / f"delay-{extra_ms}/attempt-001",
                    episode_id=0,
                    dest_video_name=f"dom_avocado_{extra_ms}ms.mp4",
                    title_zh=f"10 步（+{extra_ms} ms）",
                    title_en=f"10-Step (+{extra_ms} ms)",
                ),
            }
        )

    # 2. KINETIX Walker: Paper N=3 vs N=5 on AGX 15W, Ada vs AGX 15W at N=5, and 0ms vs AGX 30W
    kx_walker_variants = [
        {
            "id": "walker_agx15_n3_vs_n5",
            "label": {
                "zh": "AGX Orin 15W · 3 步 vs 5 步",
                "en": "AGX Orin 15W · N=3 vs N=5",
            },
            "left": build_kinetix_paper_side(
                video_src=kx_v2 / "mjc_walker_agx15_seed51_N3.mp4",
                dest_video_name="kx_walker_agx15_n3.mp4",
                title_zh="AGX 15W · 3 步",
                title_en="AGX 15W · N=3",
                primitive_steps=154,
                latency_ms=32.68,
                success=True,
                flow_steps=3,
            ),
            "right": build_kinetix_paper_side(
                video_src=kx_v2 / "mjc_walker_agx15_seed51_N5.mp4",
                dest_video_name="kx_walker_agx15_n5.mp4",
                title_zh="AGX 15W · 5 步",
                title_en="AGX 15W · N=5",
                primitive_steps=256,
                latency_ms=57.63,
                success=False,
                flow_steps=5,
            ),
        },
        {
            "id": "walker_n5_ada_vs_agx15",
            "label": {
                "zh": "5 步跨硬件 · RTX 6000 Ada vs AGX 15W",
                "en": "N=5 Hardware · RTX 6000 Ada vs AGX 15W",
            },
            "left": build_kinetix_paper_side(
                video_src=kx_v2 / "mjc_walker_local_ada_seed51_N5.mp4",
                dest_video_name="kx_walker_ada_n5.mp4",
                title_zh="RTX 6000 Ada · 5 步",
                title_en="RTX 6000 Ada · N=5",
                primitive_steps=175,
                latency_ms=6.90,
                success=True,
                flow_steps=5,
            ),
            "right": build_kinetix_paper_side(
                video_src=kx_v2 / "mjc_walker_agx15_seed51_N5.mp4",
                dest_video_name="kx_walker_agx15_n5.mp4",
                title_zh="AGX 15W · 5 步",
                title_en="AGX 15W · N=5",
                primitive_steps=256,
                latency_ms=57.63,
                success=False,
                flow_steps=5,
            ),
        },
        {
            "id": "walker_s1_0_vs_agx30",
            "label": {
                "zh": "1 步 · 0 ms vs AGX 30W (21.9 ms)",
                "en": "N=1 · 0 ms vs AGX 30W (21.9 ms)",
            },
            "left": build_kinetix_side(
                run_dir=kinetix_smoke,
                cell_index=4,
                dest_video_name="kinetix_walker_0ms.mp4",
                title_zh="零延迟（0 ms）",
                title_en="Zero Delay (0 ms)",
            ),
            "right": build_kinetix_side(
                run_dir=kinetix_smoke,
                cell_index=5,
                dest_video_name="kinetix_walker_22ms.mp4",
                title_zh="AGX 30W（21.9 ms）",
                title_en="AGX 30W (21.9 ms)",
            ),
        },
    ]

    # 3. KINETIX Trampoline / Grasp / Car Launch
    kx_more_variants = [
        {
            "id": "trampoline_ada_n1_vs_n5",
            "label": {
                "zh": "蹦床 · RTX 6000 Ada：1 步 vs 5 步",
                "en": "Trampoline · RTX 6000 Ada: N=1 vs N=5",
            },
            "left": build_kinetix_paper_side(
                video_src=kx_v2 / "trampoline_local_ada_seed2_N1.mp4",
                dest_video_name="kx_trampoline_ada_n1.mp4",
                title_zh="RTX 6000 Ada · 1 步",
                title_en="RTX 6000 Ada · N=1",
                primitive_steps=156,
                latency_ms=1.37,
                success=False,
                flow_steps=1,
            ),
            "right": build_kinetix_paper_side(
                video_src=kx_v2 / "trampoline_local_ada_seed2_N5.mp4",
                dest_video_name="kx_trampoline_ada_n5.mp4",
                title_zh="RTX 6000 Ada · 5 步",
                title_en="RTX 6000 Ada · N=5",
                primitive_steps=162,
                latency_ms=6.90,
                success=True,
                flow_steps=5,
            ),
        },
        {
            "id": "grasp_agx15_n1_vs_n3",
            "label": {
                "zh": "抓取 · AGX Orin 15W：1 步 vs 3 步",
                "en": "Grasp · AGX Orin 15W: N=1 vs N=3",
            },
            "left": build_kinetix_paper_side(
                video_src=kx_v3 / "grasp_easy_agx15_seed4_N1.mp4",
                dest_video_name="kx_grasp_agx15_n1.mp4",
                title_zh="AGX 15W · 1 步",
                title_en="AGX 15W · N=1",
                primitive_steps=39,
                latency_ms=11.35,
                success=True,
                flow_steps=1,
            ),
            "right": build_kinetix_paper_side(
                video_src=kx_v3 / "grasp_easy_agx15_seed4_N3.mp4",
                dest_video_name="kx_grasp_agx15_n3.mp4",
                title_zh="AGX 15W · 3 步",
                title_en="AGX 15W · N=3",
                primitive_steps=12,
                latency_ms=32.68,
                success=False,
                flow_steps=3,
            ),
        },
        {
            "id": "car_s5_0_vs_agx30",
            "label": {
                "zh": "小车弹射 · 0 ms vs AGX 30W (21.9 ms)",
                "en": "Car Launch · 0 ms vs AGX 30W (21.9 ms)",
            },
            "left": build_kinetix_side(
                run_dir=kinetix_smoke,
                cell_index=2,
                dest_video_name="kinetix_car_0ms.mp4",
                title_zh="零延迟（0 ms）",
                title_en="Zero Delay (0 ms)",
            ),
            "right": build_kinetix_side(
                run_dir=kinetix_smoke,
                cell_index=3,
                dest_video_name="kinetix_car_22ms.mp4",
                title_zh="AGX 30W（21.9 ms）",
                title_en="AGX 30W (21.9 ms)",
            ),
        },
    ]

    payload = {
        "static": [
            quant_faucet,
            quant_close_drawer,
            async_span_drawer,
            async_span_microwave,
            {
                "id": "cosmos_robocasa_microwave",
                "label": {
                    "zh": "Cosmos 跨硬件 · 关闭微波炉",
                    "en": "Cosmos Hardware · TurnOffMicrowave",
                },
                "variants": cosmos_async_variants,
                "defaultVariant": 0,
            },
            lingbot_case,
        ],
        "dynamic": [
            {
                "id": "dom_avocado",
                "label": {
                    "zh": "DynamicVLA＋DOM · 放置牛油果",
                    "en": "DynamicVLA + DOM · Place Avocado",
                },
                "variants": dom_variants,
                "defaultVariant": 0,
            },
            {
                "id": "kinetix_walker",
                "label": {
                    "zh": "KINETIX · 双足行走",
                    "en": "KINETIX · Walker",
                },
                "variants": kx_walker_variants,
                "defaultVariant": 0,
            },
            {
                "id": "kinetix_more",
                "label": {
                    "zh": "KINETIX · 蹦床 / 抓取 / 弹射",
                    "en": "KINETIX · Trampoline / Grasp / Car",
                },
                "variants": kx_more_variants,
                "defaultVariant": 0,
            },
        ],
    }

    out_path = DATA_DIR / "cases.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_path} ({out_path.stat().st_size // 1024} KB)")
    mp4s = sorted(VIDEOS_DIR.glob("*.mp4"))
    print(
        f"Total videos: {len(mp4s)} ({sum(p.stat().st_size for p in mp4s) / (1024 * 1024):.1f} MB)"
    )


if __name__ == "__main__":
    main()
