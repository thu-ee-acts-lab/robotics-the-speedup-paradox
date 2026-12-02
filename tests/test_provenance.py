"""CPU-only checks for shared provenance, atomic JSON, logging, and GPU helpers."""

import json
import sys

import pytest

from robotics_bench.provenance import (
    console_log,
    egl_index,
    file_hash,
    json_hash,
    source_identity,
    write_json,
)


def test_file_and_json_hashes_are_deterministic_and_reject_nan(tmp_path):
    target = tmp_path / "payload.bin"
    target.write_bytes(b"robotics-bench")
    assert len(file_hash(target)) == 64
    assert json_hash({"b": 2, "a": 1}) == json_hash({"a": 1, "b": 2})
    with pytest.raises(ValueError):
        json_hash({"bad": float("nan")})


def test_write_json_replaces_atomically_and_console_log_tees(tmp_path):
    out = tmp_path / "manifest.json"
    write_json(out, {"status": "ok", "count": 2})
    assert json.loads(out.read_text()) == {"status": "ok", "count": 2}
    assert not (tmp_path / "manifest.json.tmp").exists()

    log = tmp_path / "run.log"
    with console_log(log):
        print("stdout line")
        print("stderr line", file=sys.stderr)
    logged = log.read_text(encoding="utf-8")
    assert "stdout line" in logged
    assert "stderr line" in logged


def test_source_identity_supports_subdir_and_relative_keys(tmp_path):
    pkg = tmp_path / "robocasa"
    (pkg / "env").mkdir(parents=True)
    (pkg / "env" / "task.py").write_text("VALUE = 1\n")
    (tmp_path / "other.py").write_text("IGNORED = 2\n")

    ident = source_identity(tmp_path, subdirs=("robocasa",), relative_to_subdir=True)
    assert list(ident["python_files_sha256"]) == ["env/task.py"]
    assert ident["python_tree_sha256"] == json_hash(ident["python_files_sha256"])
    assert ident["git_available"] is False


def test_egl_index_accepts_numeric_selector():
    assert egl_index("2") == "2"
