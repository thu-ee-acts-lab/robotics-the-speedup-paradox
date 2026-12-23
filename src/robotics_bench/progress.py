"""In-place terminal progress for completed work, independent of simulator clocks."""

from contextlib import contextmanager
import math
import shutil
import sys
import threading
from time import monotonic


def _duration(seconds):
    hours, rest = divmod(math.ceil(seconds), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


class Progress:
    """Write one line on interactive stderr. Keep redirects and run.log plain."""

    def __init__(self, label, total, *, initial=0):
        self.label = label
        self.total = total
        self.initial = self.completed = initial
        # case_run.console_log tees normal messages to disk.
        self.stream = getattr(sys.stderr, "original", sys.stderr)
        self.enabled = self.stream.isatty() and total > 0
        self.full, self.empty = (
            ("█", "░")
            if getattr(self.stream, "encoding", None) == "utf-8"
            else ("#", "-")
        )
        self.width = 0
        self.last_draw = None
        self.displayed = None

    def __enter__(self):
        self.start = monotonic()
        self.update(self.initial)
        return self

    def __exit__(self, *_):
        if self.width and self.displayed != self.completed:
            self.last_draw = None
            self.update(self.completed)
        if self.width:
            self.stream.write("\n")
            self.stream.flush()

    def log(self, message):
        """Keep per-episode detail in the existing log while the bar is visible."""
        dest = getattr(sys.stdout, "log", None) if self.enabled else sys.stdout
        if dest is not None:
            print(message, file=dest, flush=True)

    def advance(self, detail=""):
        self.update(self.completed + 1, detail)

    def update(self, completed, detail=""):
        if completed < self.completed:
            return
        self.completed = completed = min(completed, self.total)
        if not self.enabled:
            return
        now = monotonic()
        if self.displayed == self.total:
            return
        if (
            self.last_draw is not None
            and completed < self.total
            and self.displayed != self.initial
            and now - self.last_draw < 0.2
        ):
            return
        self.last_draw = now
        self.displayed = completed
        done = completed - self.initial
        remaining = self.total - completed
        eta = "--:--:--"
        if remaining == 0:
            eta = "00:00:00"
        elif done > 0:
            eta = _duration((now - self.start) * remaining / done)

        stats = f"{100 * completed // self.total:3}% {completed}/{self.total} ETA {eta}"
        label = f"{self.label} {detail}".rstrip()
        columns = shutil.get_terminal_size().columns - 1
        space = columns - len(stats) - 4
        size = max(4, min(30, space - len(label)))
        filled = completed * size // self.total
        bar = self.full * filled + self.empty * (size - filled)
        label = label[: max(0, space - size)]
        line = f"{label} [{bar}] {stats}" if space >= size else stats
        self.stream.write("\r" + line.ljust(min(columns, self.width)))
        self.width = len(line)
        if not remaining:
            self.stream.write("\n")
            self.width = 0
        self.stream.flush()


class LedgerCounts:
    """Read only appended bytes from each worker's flushed JSONL ledger."""

    def __init__(self):
        self.positions = {}

    def __call__(self, path):
        offset, count = self.positions.get(path, (0, 0))
        try:
            with path.open("rb") as ledger:
                if ledger.seek(0, 2) < offset:
                    offset = count = 0
                ledger.seek(offset)
                count += ledger.read().count(b"\n")
                self.positions[path] = ledger.tell(), count
        except OSError:
            # An unavailable status file must not interrupt a running worker.
            return count
        return count


@contextmanager
def follow(label, total, count):
    """Observe parallel or external workers without changing their control loops."""
    if not sys.stderr.isatty():
        yield Progress(label, total)
        return
    stop = threading.Event()
    with Progress(label, total, initial=count()) as bar:

        def refresh():
            while not stop.wait(1):
                bar.update(count())

        thread = threading.Thread(target=refresh, name="episode-progress", daemon=True)
        thread.start()
        try:
            yield bar
        finally:
            stop.set()
            thread.join()
            bar.update(count())
