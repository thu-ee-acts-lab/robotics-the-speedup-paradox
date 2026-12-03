"""CPU-only checks for --paths-file resolution and unidirectional model dependencies."""

import argparse
import ast
import json
from pathlib import Path

import pytest

from robotics_bench.paths_config import add_paths_file_argument, resolve_path_args


def test_paths_file_resolution_priority_and_validation(tmp_path, monkeypatch):
    cfg = tmp_path / "paths.json"
    cfg.write_text(
        json.dumps({"checkpoint": "/from/file/ckpt", "tokenizer": "/from/file/tok"})
    )
    monkeypatch.setenv("TEST_CKPT", "/from/env/ckpt")
    monkeypatch.setenv("TEST_TOK", "/from/env/tok")

    parser = argparse.ArgumentParser()
    add_paths_file_argument(parser)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    args = parser.parse_args(
        ["--paths-file", str(cfg), "--checkpoint", "/from/cli/ckpt"]
    )
    resolved = resolve_path_args(
        args, {"checkpoint": "TEST_CKPT", "tokenizer": "TEST_TOK"}
    )
    assert resolved["checkpoint"] == Path("/from/cli/ckpt")
    assert resolved["tokenizer"] == Path("/from/file/tok")


def test_paths_file_rejects_unknown_keys_and_missing_paths(tmp_path):
    cfg = tmp_path / "bad.json"
    cfg.write_text(json.dumps({"unknown_key": "/some/path"}))
    args = argparse.Namespace(paths_file=cfg, checkpoint=None)
    with pytest.raises(ValueError, match="Unknown keys"):
        resolve_path_args(args, {"checkpoint": "UNSET_TEST_ENV"})

    empty_args = argparse.Namespace(paths_file=None, checkpoint=None)
    with pytest.raises(ValueError, match="Missing required"):
        resolve_path_args(empty_args, {"checkpoint": "UNSET_TEST_ENV"})


def test_models_package_does_not_import_optimizations():
    models_root = Path(__file__).parents[1] / "src/robotics_bench/models"
    offenders = []
    for path in sorted(models_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if "optimizations" in node.module.split("."):
                    offenders.append(f"{path.name}:{node.lineno}:{node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "optimizations" in alias.name.split("."):
                        offenders.append(f"{path.name}:{node.lineno}:{alias.name}")
    assert not offenders, f"Circular model->optimizations imports: {offenders}"
