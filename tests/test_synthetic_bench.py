"""CPU checks for zero-checkpoint cross-device synthetic benchmark CLI and protocols."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks/inference/bench_synthetic.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("_bench_synthetic", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
