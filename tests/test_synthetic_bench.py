"""CPU checks for zero-checkpoint cross-device synthetic benchmark CLI and protocols."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks/inference/bench_synthetic.py"


def _load_script(path=SCRIPT, name="_bench_synthetic"):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_vae_exact_prefix_config_validation():
    from robotics_bench.optimizations.config import OptimizationConfig
    from robotics_bench.optimizations.cosmos.vae_fast import exact_prefix_plan

    lb = exact_prefix_plan(33, 4, 4)
    assert lb["prefix_frames"] == 5 and lb["active_frames"] == 8
    assert lb["active_start"] == 5 and lb["active_end"] == 13
    assert lb["skipped_suffix_frames"] == 20

    rc = exact_prefix_plan(41, 5, 4)
    assert rc["prefix_frames"] == 5 and rc["active_frames"] == 12
    assert rc["active_start"] == 5 and rc["active_end"] == 17
    assert rc["skipped_suffix_frames"] == 24

    with pytest.raises(ValueError, match="mutually exclusive"):
        OptimizationConfig(
            switches=("vae_exact_prefix", "vae_condition_prefix"),
            scopes=("dit",),
        )
    with pytest.raises(ValueError, match="vae_exact_prefix"):
        OptimizationConfig(switches=("vae_cuda_graph",), scopes=("dit",))


def test_bench_synthetic_cli_defaults_and_three_protocols():
    mod = _load_script()
    args = mod.build_parser().parse_args(
        ["--model", "cosmos_dit_robocasa", "--output-dir", "/tmp/out"]
    )
    assert args.protocols == ["original", "lossless", "lossy"]
    assert args.tiers == [3, 6, 8]
    plan = mod.build_variant_plan(
        "cosmos_dit_robocasa",
        protocols=("original", "lossless", "lossy"),
        bits=(8, 4),
        tactics=(1,),
        tiers=(3, 6, 8),
    )
    protocols = [p["protocol"] for p in plan]
    assert protocols == [
        "original",
        "lossless",
        "lossy",
        "lossy",
        "lossy",
        "lossy",
        "lossy",
    ]
    ids = [p["id"] for p in plan]
    assert ids == [
        "original-bf16",
        "lossless-bf16",
        "lossy-int8",
        "lossy-w4-tier3",
        "lossy-w4-tier6",
        "lossy-w4-tier8",
        "lossy-int4",
    ]
    assert plan[0]["config"] is None
    assert plan[1]["config"].precision == "bf16"
    assert plan[3]["config"].quant_tier == 3
    assert plan[-1]["config"].precision == "int4"


def test_bench_synthetic_pi05_three_protocols():
    mod = _load_script()
    plan = mod.build_variant_plan(
        "pi05",
        protocols=("original", "lossless", "lossy"),
        bits=(8, 4),
        tactics=(0,),
        tiers=(),
    )
    ids = [p["id"] for p in plan]
    assert ids == [
        "original-bf16",
        "lossless-bf16",
        "lossy-int8-text",
        "lossy-int8-text+expert",
        "lossy-int4-text",
    ]
