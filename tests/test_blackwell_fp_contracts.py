"""CPU-only contracts for Blackwell FP8 / NVFP4 configuration, plan, and profiler buckets."""

import importlib.util
from pathlib import Path
import sys

import pytest

from robotics_bench.optimizations.config import (
    OptimizationConfig,
    measurement_configurations,
)

ROOT = Path(__file__).resolve().parents[1]
BENCH_SCRIPT = ROOT / "benchmarks/inference/bench_synthetic.py"
BUILD_SCRIPT = ROOT / "tools/build_blackwell.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_blackwell_fp_low_precision_switches_and_integer_isolation():
    for prec in ("fp8", "fp4"):
        cosmos_cfg = OptimizationConfig(
            switches=(
                "modulation",
                "gated_residual",
                "modulation_quant",
                "norm_modulation_quant",
                "residual_norm_modulation_quant",
                "shared_quant",
                "activation_quant_fusion",
                "cuda_graph",
            ),
            precision=prec,
            scopes=("dit",),
        ).validate_for_model("cosmos")
        rows = dict(measurement_configurations(cosmos_cfg))
        assert rows["optimized-bf16"].enabled == (
            "modulation",
            "gated_residual",
            "cuda_graph",
        )

        psi0_cfg = OptimizationConfig(
            switches=(
                "projection_fusion",
                "condition_cache",
                "modulation",
                "gated_residual",
                "rope",
                "cuda_graph",
                "rmsnorm_quant",
                "modulation_quant",
                "activation_quant_fusion",
            ),
            precision=prec,
            scopes=("vision", "text", "dit"),
        ).validate_for_model("psi0")
        assert psi0_cfg.precision == prec

        pi05_cfg = OptimizationConfig(
            switches=(
                "flow_loop",
                "mask_cache",
                "projection_fusion",
                "rmsnorm_quant",
                "shared_quant",
                "activation_quant_fusion",
                "cuda_graph",
            ),
            precision=prec,
            scopes=("text", "expert"),
        ).validate_for_model("pi05")
        assert pi05_cfg.precision == prec

        with pytest.raises(ValueError, match="Integer-only switches"):
            OptimizationConfig(
                switches=("integer_pack_reuse",),
                precision=prec,
                scopes=("dit",),
            ).validate_for_model("cosmos")


def test_bench_synthetic_blackwell_fp8_fp4_plans():
    mod = _load_module("_bench_synthetic_bw", BENCH_SCRIPT)
    psi0_plan = mod.build_variant_plan(
        "psi0",
        protocols=("original", "lossless", "lossy"),
        bits=(8, 4),
        tactics=(0,),
        tiers=(),
        precisions=("fp8", "fp4"),
    )
    assert [p["id"] for p in psi0_plan] == [
        "original-bf16",
        "lossless-bf16",
        "lossy-fp8-vlm",
        "lossy-fp8-vlm+obs",
        "lossy-fp8-all",
        "lossy-fp4-vlm",
        "lossy-fp4-vlm+obs",
        "lossy-fp4-all",
    ]
    for item in psi0_plan[2:]:
        item["config"].validate_for_model("psi0")

    cosmos_plan = mod.build_variant_plan(
        "cosmos_robocasa",
        protocols=("original", "lossless", "lossy"),
        bits=(8, 4),
        tactics=(0,),
        tiers=(3, 6, 8),
        precisions=("fp8", "fp4"),
    )
    assert [p["id"] for p in cosmos_plan] == [
        "original-bf16",
        "lossless-bf16",
        "lossy-fp8",
        "lossy-fp4",
    ]
    for item in cosmos_plan[2:]:
        item["config"].validate_for_model("cosmos")

    pi05_plan = mod.build_variant_plan(
        "pi05",
        protocols=("original", "lossless", "lossy"),
        bits=(8, 4),
        tactics=(0,),
        tiers=(),
        precisions=("fp8", "fp4"),
    )
    assert [p["id"] for p in pi05_plan] == [
        "original-bf16",
        "lossless-bf16",
        "lossy-fp8-text",
        "lossy-fp8-text+expert",
        "lossy-fp4-text",
        "lossy-fp4-text+expert",
    ]
    for item in pi05_plan[2:]:
        item["config"].validate_for_model("pi05")

    dyn_plan = mod.build_variant_plan(
        "dynamicvla",
        protocols=("original", "lossless", "lossy"),
        bits=(8, 4),
        tactics=(0,),
        tiers=(),
        precisions=("fp8", "fp4"),
    )
    assert [p["id"] for p in dyn_plan] == [
        "original-bf16",
        "lossless-bf16",
        "lossy-fp8-text",
        "lossy-fp8-text+expert",
        "lossy-fp4-text",
        "lossy-fp4-text+expert",
    ]


def test_blackwell_kernel_classifier_and_build_groups():
    bench = _load_module("_bench_synthetic_bw2", BENCH_SCRIPT)
    assert (
        bench.classify_cuda_kernel("nvjet_sm110_tst_448x64_64x3_1x2_h_bz_TNT")
        == "gemm_bf16"
    )
    assert (
        bench.classify_cuda_kernel("KernelTmaWarpSpecialized2SmNvf4Sm100") == "gemm_fp4"
    )
    assert bench.classify_cuda_kernel("cutlass_gemm_float_e2m1_t_sm100") == "gemm_fp4"
    assert bench.classify_cuda_kernel("cutlass_gemm_float_e4m3_t_sm100") == "gemm_fp8"
    assert (
        bench.classify_cuda_kernel("KernelTmaWarpSpecialized2SmMxf8f6f4Sm100")
        == "gemm_fp8"
    )
    assert (
        bench.classify_cuda_kernel("_residual_norm_modulation_fp_kernel")
        == "quant_pack"
    )
    assert (
        bench.classify_cuda_kernel("pack_matrix_fp4_ue_rowmajor_kernel") == "quant_pack"
    )
    assert bench.classify_cuda_kernel("_bf16_to_fp8_stage2_kernel") == "quant_pack"
    assert (
        bench.classify_cuda_kernel("silu_mul_pack_fp4_ue_rowmajor_kernel")
        == "quant_pack"
    )

    build = _load_module("_build_blackwell_mod", BUILD_SCRIPT)
    assert set(build.BACKEND_GROUPS["core"]) == {"fp8", "fp4", "mxfp8"}
    assert set(build.BACKEND_GROUPS["all"]) == set(build.SOURCES)
