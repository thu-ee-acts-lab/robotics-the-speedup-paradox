"""CPU-only checks for shared case runner helpers."""

from __future__ import annotations

import json

from robotics_bench.protocols.case_run import (
    console_log,
    coverage_report,
    egl_index,
    evaluation_results,
    write_json,
)


def test_write_json_and_console_log(tmp_path):
    target = tmp_path / "payload.json"
    write_json(target, {"ok": True, "count": 2})
    assert json.loads(target.read_text()) == {"ok": True, "count": 2}

    log_path = tmp_path / "run.log"
    with console_log(log_path):
        print("hello case_run")
    assert "hello case_run" in log_path.read_text()


def test_egl_index_passes_through_numeric_selector():
    assert egl_index("0") == "0"
    assert egl_index("3") == "3"


def test_coverage_report_and_evaluation_results():
    planned = [{"task": "t0", "init_state_id": 0}, {"task": "t0", "init_state_id": 1}]
    rows = [
        {"task": "t0", "init_state_id": 0, "success": True, "primitive_steps": 10},
        {"task": "t0", "init_state_id": 1, "success": False, "primitive_steps": 20},
    ]
    cov = coverage_report(planned, rows, 20, "passed")
    assert cov["expected_episodes"] == 2
    assert cov["completed_episodes"] == 2
    assert cov["successes"] == 1
    res = evaluation_results(rows)
    assert res["overall"]["episodes"] == 2
    assert res["overall"]["pc_successes"] == 50.0
    assert res["overall"]["avg_episode_length"] == 15.0
