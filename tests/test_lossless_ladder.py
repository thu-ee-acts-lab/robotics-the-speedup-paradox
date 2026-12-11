"""CPU contract tests for the tiered lossless ladder protocol in bench_synthetic.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks/inference/bench_synthetic.py"

MODEL_FAMILY_KEY: dict[str, str] = {
    "cosmos_robocasa": "cosmos",
    "cosmos_libero": "cosmos",
    "cosmos_dit_robocasa": "cosmos",
    "cosmos_dit_libero": "cosmos",
    "pi05": "pi05",
    "psi0": "psi0",
    "psi0_sonic": "psi0",
}


def _load_bench() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_bench_synthetic_ladder", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_bench_synthetic_ladder"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_lossless_ladder_cli_defaults_and_choices() -> None:
    mod = _load_bench()
    parser = mod.build_parser()
    default_args = parser.parse_args(["--model", "psi0", "--output-dir", "/tmp/out"])
    assert default_args.lossless_ladder == "off"

    for mode in ("off", "progressive", "graph-first"):
        args = parser.parse_args(
            [
                "--model",
                "psi0",
                "--protocols",
                "original",
                "lossless",
                "--lossless-ladder",
                mode,
                "--output-dir",
                "/tmp/out",
            ]
        )
        assert args.lossless_ladder == mode


@pytest.mark.parametrize("mode", ("progressive", "graph-first"))
def test_lossless_ladder_cumulative_and_valid_across_models(mode: str) -> None:
    mod = _load_bench()
    for model_name in mod.MODEL_CHOICES:
        base_plan = mod.build_variant_plan(
            model_name,
            protocols=("original", "lossless"),
            bits=(8,),
            tactics=(0,),
            tiers=(),
            lossless_ladder="off",
        )
        ladder_plan = mod.build_variant_plan(
            model_name,
            protocols=("original", "lossless"),
            bits=(8,),
            tactics=(0,),
            tiers=(),
            lossless_ladder=mode,
        )
        assert ladder_plan[0]["id"] == "original-bf16"
        lossless_rows = [r for r in ladder_plan if r["protocol"] == "lossless"]
        assert lossless_rows[-1]["id"] == "lossless-bf16"
        assert lossless_rows[-1]["is_lossless_anchor"] is True
        assert all(not r["is_lossless_anchor"] for r in lossless_rows[:-1])

        full_switches = set(base_plan[-1]["config"].enabled)
        prev_switches: set[str] = set()
        for row in lossless_rows:
            cfg = row["config"]
            assert cfg.precision == "bf16"
            if model_name in MODEL_FAMILY_KEY:
                cfg.validate_for_model(MODEL_FAMILY_KEY[model_name])
            curr_switches = set(cfg.enabled)
            assert prev_switches <= curr_switches
            if prev_switches:
                assert curr_switches > prev_switches
            prev_switches = curr_switches
        assert prev_switches == full_switches


def test_psi0_and_pi05_graph_first_capture_prerequisites() -> None:
    mod = _load_bench()
    psi0_plan = mod.build_variant_plan(
        "psi0",
        protocols=("original", "lossless", "lossy"),
        bits=(8,),
        tactics=(0,),
        tiers=(),
        precisions=("fp8", "fp4"),
        lossless_ladder="graph-first",
    )
    lossless_ids = [r["id"] for r in psi0_plan if r["protocol"] == "lossless"]
    assert lossless_ids == [
        "lossless-B1",
        "lossless-B2",
        "lossless-B3",
        "lossless-bf16",
    ]
    b1_switches = set(psi0_plan[1]["config"].enabled)
    assert {"condition_cache", "cuda_graph"} <= b1_switches

    pi05_plan = mod.build_variant_plan(
        "pi05",
        protocols=("lossless",),
        bits=(8,),
        tactics=(0,),
        tiers=(),
        lossless_ladder="graph-first",
    )
    assert {"flow_loop", "mask_cache", "cuda_graph"} <= set(
        pi05_plan[0]["config"].enabled
    )

    cosmos_plan = mod.build_variant_plan(
        "cosmos_robocasa",
        protocols=("lossless",),
        bits=(8,),
        tactics=(0,),
        tiers=(),
        lossless_ladder="graph-first",
    )
    assert {"vae_exact_prefix", "vae_cuda_graph", "cuda_graph"} <= set(
        cosmos_plan[0]["config"].enabled
    )


def test_invalid_lossless_ladder_mode_raises() -> None:
    mod = _load_bench()
    with pytest.raises(ValueError, match="Unsupported lossless_ladder"):
        mod.build_lossless_ladder(
            "psi0",
            mode="invalid",
            full_switches=("condition_cache", "cuda_graph"),
        )
