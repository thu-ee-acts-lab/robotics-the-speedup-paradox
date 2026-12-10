"""Pure-CLI preflight and plan contract tests for pi05_libero and lingbot_robotwin."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PI05_RUN = ROOT / "benchmarks/static/pi05_libero/run.py"
LINGBOT_RUN = ROOT / "benchmarks/static/lingbot_robotwin/run.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_pi05_args(tmp_path: Path, extra: list[str] | None = None) -> list[str]:
    for name in ("sim", "ckpt", "tok", "libero_cfg"):
        (tmp_path / name).mkdir()
    return [
        "--sim-source",
        str(tmp_path / "sim"),
        "--checkpoint",
        str(tmp_path / "ckpt"),
        "--tokenizer",
        str(tmp_path / "tok"),
        "--libero-config-dir",
        str(tmp_path / "libero_cfg"),
        "--output-dir",
        str(tmp_path / "out"),
        *(extra or []),
    ]


def test_pi05_dry_run_plan_and_paper_async_auto_schedule(tmp_path):
    mod = _load(PI05_RUN, "pi05_run_test")
    args = mod.build_parser().parse_args(
        _make_pi05_args(tmp_path, ["--overlap-actions", "2", "--dry-run"])
    )
    plan = mod.build_plan(args)
    assert plan["case_id"] == "pi05_libero"
    assert plan["options"]["schedule"] == "paper_async"
    assert "--eval.async_delay=2" in plan["upstream_arguments"]
    assert not Path(plan["output_dir"]).exists()


def test_pi05_rejects_compile_with_owned_optimizations(tmp_path):
    mod = _load(PI05_RUN, "pi05_run_opt")
    args = mod.build_parser().parse_args(
        _make_pi05_args(
            tmp_path, ["--precision", "int8", "--compile-model", "--dry-run"]
        )
    )
    with pytest.raises(ValueError, match="compile-model"):
        mod.build_plan(args)


def test_pi05_requires_gpu_when_not_dry_run(tmp_path):
    mod = _load(PI05_RUN, "pi05_run_gpu")
    args = mod.build_parser().parse_args(_make_pi05_args(tmp_path))
    with pytest.raises(ValueError, match="--gpu"):
        mod.build_plan(args)


def test_lingbot_robotwin_dry_run_plan_and_unified_flags(tmp_path):
    mod = _load(LINGBOT_RUN, "lingbot_run_test")
    lingbot = tmp_path / "lingbot"
    lingbot.mkdir()
    robotwin = tmp_path / "robotwin"
    (robotwin / "task_config").mkdir(parents=True)
    (robotwin / "task_config/_eval_step_limit.yml").write_text("adjust_bottle: 400\n")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    py = tmp_path / "python"
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)

    args = mod.build_parser().parse_args(
        [
            "--lingbot-source",
            str(lingbot),
            "--robotwin-source",
            str(robotwin),
            "--checkpoint",
            str(ckpt),
            "--model-python",
            str(py),
            "--overlap-actions",
            "4",
            "--seed",
            "7",
            "--env-seed",
            "10001",
            "--output-dir",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    plan = mod.build_plan(args)
    assert plan["case_id"] == "lingbot_robotwin"
    assert plan["options"]["schedule"] == "paper_async"
    assert plan["options"]["max_steps"] == 400
    assert plan["options"]["seed"] == 7
    assert plan["options"]["env_seed"] == 10001
