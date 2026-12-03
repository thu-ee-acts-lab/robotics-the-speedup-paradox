"""CPU-only checks for decoupled PolicyEngine/SimulatorEnv protocols and case_run helpers."""

import json
import os

import pytest

from robotics_bench.protocols.case_run import (
    PolicyEngine,
    SimulatorEnv,
    coverage_report,
    evaluation_results,
    package_versions,
    require_audit_passed,
    scoped_env,
)


def test_minimal_engine_and_simulator_protocols():
    class DummyEngine:
        def predict(self, observation, *, description, seed):
            return {"actions": [[0.0]]}

        def close(self):
            pass

    class DummySim:
        def reset(self, init_state_id):
            return {"image": None}

        def step(self, action):
            return {"image": None}, True, True

        def close(self):
            pass

    assert isinstance(DummyEngine(), PolicyEngine)
    assert isinstance(DummySim(), SimulatorEnv)


def test_scoped_env_restores_and_removes_keys(monkeypatch):
    monkeypatch.setenv("CASE_RUN_EXISTING", "before")
    monkeypatch.delenv("CASE_RUN_NEW", raising=False)
    with scoped_env({"CASE_RUN_EXISTING": "during", "CASE_RUN_NEW": "added"}):
        assert os.environ["CASE_RUN_EXISTING"] == "during"
        assert os.environ["CASE_RUN_NEW"] == "added"
    assert os.environ["CASE_RUN_EXISTING"] == "before"
    assert "CASE_RUN_NEW" not in os.environ


def test_require_audit_passed_and_summary_helpers(tmp_path):
    audit_path = tmp_path / "checkpoint-load.json"
    with pytest.raises(RuntimeError, match="missing"):
        require_audit_passed(audit_path)
    audit_path.write_text(json.dumps({"status": "failed"}))
    with pytest.raises(RuntimeError, match="did not pass"):
        require_audit_passed(audit_path)
    audit_path.write_text(json.dumps({"status": "passed", "loaded": 10}))
    assert require_audit_passed(audit_path)["loaded"] == 10

    planned = [{"task": "t1", "init_state_id": 0}, {"task": "t1", "init_state_id": 1}]
    rows = [
        {"task": "t1", "init_state_id": 0, "success": True, "primitive_steps": 10},
        {"task": "t1", "init_state_id": 1, "success": False, "primitive_steps": 20},
    ]
    cov = coverage_report(planned, rows, 20, "passed")
    assert cov["completed_episodes"] == 2
    assert cov["successes"] == 1
    res = evaluation_results(rows)
    assert res["overall"]["pc_successes"] == 50.0
    assert res["overall"]["avg_episode_length"] == 15.0

    pkgs = package_versions(["pytest", "nonexistent-robotics-pkg-xyz"])
    assert pkgs["nonexistent-robotics-pkg-xyz"] is None
