"""Compatibility re-export for the shared paper_async_contract helper."""

from pathlib import Path
import sys

_SRC = str(Path(__file__).resolve().parents[3] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from robotics_bench.protocols.paper_async import (  # noqa: E402
    chunk_timing as chunk_timing,
    paper_async_contract as paper_async_contract,
)
