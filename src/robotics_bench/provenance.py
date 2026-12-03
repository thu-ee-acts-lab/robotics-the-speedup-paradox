"""Shared stdlib-only provenance, atomic JSON, console logging, and GPU helpers."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def write_json(path: Path, value) -> None:
    target = Path(path)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)


class Tee:
    def __init__(self, original, log):
        self.original, self.log = original, log

    def write(self, text):
        self.log.write(text)
        self.log.flush()
        return self.original.write(text)

    def flush(self):
        self.log.flush()
        self.original.flush()

    def __getattr__(self, name):
        return getattr(self.original, name)


@contextmanager
def console_log(path: Path):
    with Path(path).open("x", encoding="utf-8", buffering=1) as log:
        with (
            redirect_stdout(Tee(sys.stdout, log)),
            redirect_stderr(Tee(sys.stderr, log)),
        ):
            yield


def egl_index(selector: str) -> str:
    if selector.isdigit():
        return selector
    listing = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    for line in listing.splitlines():
        index, uuid = (part.strip() for part in line.split(",", 1))
        if uuid == selector:
            return index
    raise ValueError("GPU UUID is not present in the NVIDIA device list")


def source_identity(
    root: Path,
    *,
    subdirs: tuple[str, ...] | None = None,
    include_untracked: bool = True,
    include_tree_hash: bool = True,
    relative_to_subdir: bool = False,
) -> dict:
    root = Path(root)
    files: dict[str, str] = {}
    if subdirs is None:
        for path in sorted(root.rglob("*.py")):
            if path.is_file():
                files[path.relative_to(root).as_posix()] = file_hash(path)
    else:
        for subdir in subdirs:
            base = root / subdir
            rel_root = base if relative_to_subdir else root
            for path in sorted(base.rglob("*.py")):
                if path.is_file():
                    files[path.relative_to(rel_root).as_posix()] = file_hash(path)
    identity: dict = {"python_files_sha256": files}
    if include_tree_hash:
        identity["python_tree_sha256"] = json_hash(files)
    git_available = (root / ".git").exists()
    identity["git_available"] = git_available
    if git_available:
        try:

            def git(*arguments: str) -> bytes:
                return subprocess.check_output(
                    ["git", "-C", str(root), *arguments],
                    stderr=subprocess.PIPE,
                    timeout=10,
                )

            identity["git_head"] = git("rev-parse", "HEAD").decode().strip()
            if include_untracked:
                identity["git_dirty"] = bool(
                    git("status", "--porcelain", "--untracked-files=all")
                )
            else:
                identity["git_dirty"] = bool(
                    git("status", "--porcelain", "--untracked-files=no")
                )
            identity["git_diff_sha256"] = hashlib.sha256(
                git("diff", "HEAD")
            ).hexdigest()
        except (OSError, subprocess.SubprocessError) as exc:
            identity["git_identity_error"] = type(exc).__name__
    return identity
