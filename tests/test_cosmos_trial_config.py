"""Pure-CLI preflight and plan contract tests for Cosmos LIBERO and RoboCasa."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIBERO_RUN = ROOT / "benchmarks/static/cosmos_libero/run.py"
ROBOCASA_RUN = ROOT / "benchmarks/static/cosmos_robocasa/run.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_cosmos_libero_args(
    tmp_path: Path, extra: list[str] | None = None
) -> list[str]:
    source = tmp_path / "cosmos"
    source.mkdir()
    libero_cfg = tmp_path / "libero_cfg"
    libero_cfg.mkdir()
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"ckpt")
    stats = tmp_path / "stats.json"
    stats.write_text("{}")
    emb = tmp_path / "emb.pkl"
    emb.write_bytes(b"emb")
    vae = tmp_path / "vae.pt"
    vae.write_bytes(b"vae")
    return [
        "--cosmos-source",
        str(source),
        "--checkpoint",
        str(ckpt),
        "--dataset-stats",
        str(stats),
        "--text-embeddings",
        str(emb),
        "--vae-checkpoint",
        str(vae),
        "--libero-config-dir",
        str(libero_cfg),
        "--output-dir",
        str(tmp_path / "out"),
        *(extra or []),
    ]


@pytest.mark.parametrize(
    "suite,limit",
    [
        ("libero_spatial", 220),
        ("libero_object", 280),
        ("libero_goal", 300),
        ("libero_10", 520),
    ],
)
def test_cosmos_libero_suite_step_limits_and_schedule(tmp_path, suite, limit):
    mod = _load(LIBERO_RUN, "cosmos_libero_run_test")
    args = mod.build_parser().parse_args(
        _make_cosmos_libero_args(tmp_path, ["--suite", suite, "--dry-run"])
    )
    plan = mod.build_plan(args)
    assert plan["case_id"] == "cosmos_libero"
    assert plan["options"]["max_steps"] == limit
    assert plan["options"]["schedule"] == "sync"
    assert not Path(plan["output_dir"]).exists()


def test_cosmos_libero_overlap_auto_selects_paper_async(tmp_path):
    mod = _load(LIBERO_RUN, "cosmos_libero_run_async")
    args = mod.build_parser().parse_args(
        _make_cosmos_libero_args(
            tmp_path,
            [
                "--overlap-actions",
                "8",
                "--task-ids",
                "0,2",
                "--record-video",
                "--precision",
                "int8",
                "--dry-run",
            ],
        )
    )
    plan = mod.build_plan(args)
    assert plan["options"]["schedule"] == "paper_async"
    assert plan["options"]["task_ids"] == [0, 2]
    assert plan["options"]["record_video"] is True
    assert plan["options"]["optimizations"]["precision"] == "int8"


def test_cosmos_libero_requires_gpu_when_not_dry_run(tmp_path):
    mod = _load(LIBERO_RUN, "cosmos_libero_run_gpu")
    args = mod.build_parser().parse_args(_make_cosmos_libero_args(tmp_path))
    with pytest.raises(ValueError, match="--gpu"):
        mod.build_plan(args)


def test_cosmos_libero_rejects_existing_output_and_missing_paths(tmp_path):
    mod = _load(LIBERO_RUN, "cosmos_libero_run_err")
    argv = _make_cosmos_libero_args(tmp_path, ["--dry-run"])
    (tmp_path / "out").mkdir()
    with pytest.raises(ValueError, match="already exists"):
        mod.build_plan(mod.build_parser().parse_args(argv))

    (tmp_path / "out").rmdir()
    (tmp_path / "model.pt").unlink()
    with pytest.raises(FileNotFoundError):
        mod.build_plan(mod.build_parser().parse_args(argv))


def test_cosmos_libero_resolves_policy_directory_automatically(tmp_path):
    mod = _load(LIBERO_RUN, "cosmos_libero_run_dir")
    (tmp_path / "cosmos").mkdir()
    (tmp_path / "libero_cfg").mkdir()
    (tmp_path / "vae.pt").write_bytes(b"vae")
    policy_dir = tmp_path / "policy"
    policy_dir.mkdir()
    (policy_dir / "Cosmos-Policy-LIBERO.pt").write_bytes(b"ckpt")
    (policy_dir / "libero_dataset_statistics.json").write_text("{}")
    (policy_dir / "libero_t5_embeddings.pkl").write_bytes(b"emb")

    args = mod.build_parser().parse_args(
        [
            "--cosmos-source",
            str(tmp_path / "cosmos"),
            "--checkpoint",
            str(policy_dir),
            "--vae-checkpoint",
            str(tmp_path / "vae.pt"),
            "--libero-config-dir",
            str(tmp_path / "libero_cfg"),
            "--output-dir",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    plan = mod.build_plan(args)
    assert plan["resources"]["checkpoint"].endswith("Cosmos-Policy-LIBERO.pt")
    assert plan["resources"]["dataset_stats"].endswith("libero_dataset_statistics.json")
    assert plan["resources"]["text_embeddings"].endswith("libero_t5_embeddings.pkl")
    assert plan["options"]["model_config"] is None


def test_cosmos_robocasa_dry_run_plan(tmp_path):
    mod = _load(ROBOCASA_RUN, "cosmos_robocasa_run_test")
    for name in ("cosmos", "robocasa"):
        (tmp_path / name).mkdir()
    for name in ("model.pt", "stats.json", "emb.pkl", "vae.pt", "ctrl.json"):
        (tmp_path / name).write_text("{}")
    args = mod.build_parser().parse_args(
        [
            "--cosmos-source",
            str(tmp_path / "cosmos"),
            "--robocasa-source",
            str(tmp_path / "robocasa"),
            "--checkpoint",
            str(tmp_path / "model.pt"),
            "--dataset-stats",
            str(tmp_path / "stats.json"),
            "--text-embeddings",
            str(tmp_path / "emb.pkl"),
            "--vae-checkpoint",
            str(tmp_path / "vae.pt"),
            "--controller-config",
            str(tmp_path / "ctrl.json"),
            "--overlap-actions",
            "4",
            "--output-dir",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    plan = mod.build_plan(args)
    assert plan["case_id"] == "cosmos_robocasa"
    assert plan["options"]["schedule"] == "paper_async"
    assert plan["options"]["action_horizon"] == 32
