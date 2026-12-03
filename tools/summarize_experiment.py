"""CLI entry for summarizing episode ledgers; implementation lives in robotics_bench.summary."""

from pathlib import Path
import sys

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from robotics_bench.summary import *  # noqa: E402, F403
from robotics_bench.summary import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
