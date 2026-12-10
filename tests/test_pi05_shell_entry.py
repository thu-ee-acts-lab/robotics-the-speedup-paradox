"""Uniform pure-CLI shell launcher checks across all four static cases."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATIC_CASES = (
    "cosmos_libero",
    "cosmos_robocasa",
    "pi05_libero",
    "lingbot_robotwin",
)


@pytest.mark.parametrize("case", STATIC_CASES)
def test_static_run_sh_is_uniform_and_env_free(case):
    case_dir = ROOT / "benchmarks/static" / case
    shell = case_dir / "run.sh"
    assert shell.is_file()
    text = shell.read_text()
    assert 'exec python "$script_dir/run.py" "$@"' in text
    assert "ROBOTICS_" not in text
    assert not (case_dir / "paths.env.example").exists()
