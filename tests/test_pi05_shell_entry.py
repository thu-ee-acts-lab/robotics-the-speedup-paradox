"""Uniform pure-CLI shell launcher checks across all static and dynamic cases."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALL_CASES = (
    "static/cosmos_libero",
    "static/cosmos_robocasa",
    "static/pi05_libero",
    "static/lingbot_robotwin",
    "dynamic/kinetix",
    "dynamic/dynamicvla_dom",
)


@pytest.mark.parametrize("case", ALL_CASES)
def test_case_run_sh_is_uniform_and_env_free(case):
    case_dir = ROOT / "benchmarks" / case
    shell = case_dir / "run.sh"
    assert shell.is_file()
    text = shell.read_text()
    assert 'exec python "$script_dir/run.py" "$@"' in text
    assert "ROBOTICS_" not in text
    assert not (case_dir / "paths.env.example").exists()
