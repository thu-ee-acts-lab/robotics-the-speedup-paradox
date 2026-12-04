"""CPU contract and Torch parity tests for standalone Psi0 model & profiler."""

import importlib.util
from pathlib import Path
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks/inference/bench_synthetic.py"


def _load_bench():
    spec = importlib.util.spec_from_file_location("_bench_synthetic_psi0", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_bench_synthetic_psi0"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_psi0_cli_and_three_protocol_variant_plan():
    mod = _load_bench()
    for model_name in ("psi0", "psi0_sonic"):
        args = mod.build_parser().parse_args(
            ["--model", model_name, "--output-dir", "/tmp/out", "--profile"]
        )
        assert args.protocols == ["original", "lossless", "lossy"]
        assert args.profile is True
        plan = mod.build_variant_plan(
            model_name,
            protocols=("original", "lossless", "lossy"),
            bits=(8, 4),
            tactics=(0,),
            tiers=(),
        )
        ids = [p["id"] for p in plan]
        assert ids == [
            "original-bf16",
            "lossless-bf16",
            "lossy-int8-vlm",
            "lossy-int8-vlm+obs",
            "lossy-int8-all",
            "lossy-int4-vlm",
            "lossy-int4-vlm+obs",
            "lossy-int4-all",
        ]
        assert plan[0]["config"] is None
        assert plan[1]["config"].precision == "bf16"
        assert plan[2]["config"].scopes == ("vision", "text")
        assert plan[3]["config"].scopes == ("vision", "text", "dit_obs")
        assert plan[4]["config"].scopes == ("vision", "text", "dit")
        assert plan[5]["config"].precision == "int4"
        assert plan[6]["config"].scopes == ("vision", "text", "dit_obs")
        assert plan[7]["config"].scopes == ("vision", "text", "dit")


def test_kernel_classifier_buckets():
    mod = _load_bench()
    assert mod.classify_cuda_kernel("cutlass_integer_gemm_i16864_s4") == "gemm_int"
    assert mod.classify_cuda_kernel("ampere_bf16_s16816gemm_bf16_128x64") == "gemm_bf16"
    assert mod.classify_cuda_kernel("fmha_cutlassF_bf16_aligned_32x128") == "attention"
    assert mod.classify_cuda_kernel("_rmsnorm_quant_kernel") == "quant_pack"
    assert mod.classify_cuda_kernel("sm86_xmma_fprop_implicit_gemm_bf16") == "conv"
    assert mod.classify_cuda_kernel("_rope") == "norm_rope"
    assert mod.classify_cuda_kernel("Memcpy DtoD (Device -> Device)") == "copy_mem"
    assert mod.classify_cuda_kernel("vectorized_elementwise_kernel") == "elementwise"


def test_psi0_production_block_linear_counts():
    torch = pytest.importorskip("torch")
    from robotics_bench.models.psi0.modeling_psi0 import Psi0Config, Psi0Model

    with torch.device("meta"):
        wbc = Psi0Model(Psi0Config.decoupled_wbc())
        sonic = Psi0Model(Psi0Config.sonic())
    assert wbc.block_linear_counts() == {
        "vision": 96,
        "language": 196,
        "dit": 69,
        "total": 361,
    }
    assert sonic.block_linear_counts() == {
        "vision": 96,
        "language": 196,
        "dit": 69,
        "total": 361,
    }


def test_psi0_small_forward_and_lossless_parity_cpu():
    torch = pytest.importorskip("torch")
    from robotics_bench.models.psi0.modeling_psi0 import Psi0Config, Psi0Model
    from robotics_bench.optimizations.config import OptimizationConfig
    from robotics_bench.optimizations.psi0 import optimize_psi0

    cfg = Psi0Config(
        vision_depth=2,
        vision_hidden_size=32,
        vision_num_heads=4,
        vision_intermediate_size=64,
        vision_patch_size=4,
        vision_temporal_patch_size=2,
        vision_spatial_merge_size=2,
        vision_out_hidden_size=48,
        vision_deepstack_indexes=(0,),
        vision_grid_thw=(1, 4, 4),
        text_num_layers=2,
        text_hidden_size=48,
        text_intermediate_size=96,
        text_num_heads=4,
        text_num_kv_heads=2,
        text_head_dim=12,
        text_vocab_size=128,
        text_seq_len=10,
        text_visual_start=2,
        action_num_blocks=2,
        action_hidden_dim=32,
        action_num_heads=4,
        action_head_dim=8,
        action_mlp_ratio=2,
        action_chunk_size=6,
        action_dim=12,
        odim=10,
        time_dim=16,
        num_inference_steps=3,
    )
    torch.manual_seed(5)
    model = Psi0Model(cfg).eval()
    patch_dim = 3 * 2 * 4 * 4
    pixel_values = torch.randn(cfg.num_vision_patches, patch_dim)
    input_ids = torch.randint(1, 100, (1, cfg.text_seq_len))
    visual_idx = torch.arange(2, 2 + cfg.num_visual_tokens, dtype=torch.long)
    states = torch.randn(1, 1, cfg.odim)
    noise = torch.randn(1, cfg.action_chunk_size, cfg.action_dim)

    ref = model.predict_action(pixel_values, input_ids, visual_idx, states, noise)
    assert ref.shape == (1, cfg.action_chunk_size, cfg.action_dim)

    opt_cfg = OptimizationConfig(
        switches=(
            "projection_fusion",
            "condition_cache",
            "modulation",
            "gated_residual",
            "rope",
        ),
        precision="bf16",
        scopes=("vision", "text", "dit"),
    )
    with optimize_psi0(model, opt_cfg) as rep:
        actual = model.predict_action(
            pixel_values, input_ids, visual_idx, states, noise
        )
        assert rep["packed_projections"] == {
            "text_qkv": 2,
            "text_gate_up": 2,
            "dit_qkv": 2,
        }
    torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)
    # Verify restoration
    assert not hasattr(model.vlm.language_model.layers[0].self_attn, "merged_qkv")
    assert not hasattr(model.action_header.transformer_blocks[0].attn, "merged_act_qkv")
