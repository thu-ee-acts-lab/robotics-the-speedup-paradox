"""Compatibility re-export for the shared EpisodeVideoRecorder."""

from pathlib import Path
import sys

_SRC = str(Path(__file__).resolve().parents[3] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from robotics_bench.protocols.video_recorder import (  # noqa: E402
    EpisodeVideoRecorder as EpisodeVideoRecorder,
)
