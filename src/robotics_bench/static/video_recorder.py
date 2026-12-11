"""Per-task quota episode video capture with a caller-supplied writer."""

from copy import deepcopy
import math
from pathlib import Path


class EpisodeVideoRecorder:
    def __init__(self, output_dir, limit: int, fps: float, writer):
        if limit < 0:
            raise ValueError("video limit must be >= 0")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("video fps must be a finite positive number")
        self.output_dir = Path(output_dir)
        self.limit = int(limit)
        self.fps = fps
        self.writer = writer
        self.paths: dict[str, list[str]] = {}
        self.records: list[dict] = []
        self._pending: list[dict] | None = None

    def start(self, batch, rollout_index: int):
        """Select slots within per-task quota; return a capture callback or None."""
        pending = []
        reserved: dict[str, int] = {}
        for slot, (task, _, episode_ids) in enumerate(batch):
            if rollout_index >= len(episode_ids):
                continue
            if len(self.paths.get(task, [])) + reserved.get(task, 0) >= self.limit:
                continue
            pending.append(
                {
                    "slot": slot,
                    "task": task,
                    "init_state_id": int(episode_ids[rollout_index]),
                    "frames": [],
                }
            )
            reserved[task] = reserved.get(task, 0) + 1
        self._pending = pending
        if not pending:
            return None

        def capture(env):
            rendered = env.render()
            for entry in pending:
                entry["frames"].append(deepcopy(rendered[entry["slot"]]))

        return capture

    def start_single(self, task: str, init_state_id: int):
        """Start recording a single-environment episode; returns on_frame(frame) or None."""
        capture = self.start([(task, None, [init_state_id])], 0)
        if capture is None:
            return None
        entry = self._pending[0]

        def record_frame(frame):
            entry["frames"].append(deepcopy(frame))

        return record_frame

    def finish(self, rows):
        """Write selected episodes through their terminal frame and record outputs."""
        pending = self._pending or []
        by_episode = {(row["task"], row["init_state_id"]): row for row in rows}
        for entry in pending:
            key = (entry["task"], entry["init_state_id"])
            row = by_episode[key]
            count = int(row["primitive_steps"]) + 1
            if len(entry["frames"]) < count:
                raise RuntimeError(f"missing frames for {key}")
            success = bool(row["success"])
            status = "success" if success else "fail"
            path = (
                self.output_dir / "videos" / key[0] / f"init_{key[1]:03d}_{status}.mp4"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            self.writer(path, entry["frames"][:count], self.fps)
            self.paths.setdefault(key[0], []).append(str(path))
            self.records.append(
                {
                    "task": key[0],
                    "init_state_id": key[1],
                    "frame_count": count,
                    "fps": self.fps,
                    "path": str(path),
                    "success": success,
                }
            )
        self._pending = None


def make_imageio_recorder(output_dir, limit: int, fps: float) -> EpisodeVideoRecorder:
    """Build an EpisodeVideoRecorder backed by imageio.mimsave."""
    import imageio.v2 as imageio  # lazy import: keep module stdlib-only on CPU CI

    return EpisodeVideoRecorder(
        output_dir,
        limit,
        fps,
        lambda path, frames, rate: imageio.mimsave(path, frames, fps=rate),
    )
