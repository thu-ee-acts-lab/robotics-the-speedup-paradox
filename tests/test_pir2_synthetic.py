"""CPU contract and Torch parity tests for standalone piR2 model & profiler."""

import importlib.util
from pathlib import Path
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks/inference/bench_synthetic.py"


def _load_bench():
    spec = importlib.util.spec_from_file_location("_bench_synthetic_pir2", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_bench_synthetic_pir2"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pir2_cli_and_variant_plan():
    mod = _load_bench()
    args = mod.build_parser().parse_args(
        ["--model", "pir2", "--output-dir", "/tmp/out", "--profile"]
    )
    assert args.protocols == ["original", "lossless", "lossy"]
    assert args.profile is True
    plan = mod.build_variant_plan(
        "pir2",
        protocols=("original", "lossless", "lossy"),
        bits=(8, 4),
        tactics=(0,),
        tiers=(),
    )
    assert [p["id"] for p in plan] == [
        "original-bf16",
        "lossless-bf16",
        "lossy-int8-vlm",
        "lossy-int8-dit",
        "lossy-int8-all",
        "lossy-int4-vlm",
        "lossy-int4-dit",
        "lossy-int4-all",
    ]
    assert plan[0]["config"] is None
    assert plan[1]["config"].precision == "bf16"
    assert plan[2]["config"].scopes == ("vision", "text")
    assert plan[3]["config"].scopes == ("dit",)
    assert plan[4]["config"].scopes == ("vision", "text", "dit")
    assert plan[7]["config"].precision == "int4"

    hit_plan = mod.build_variant_plan(
        "pir2_dit_hit",
        protocols=("original", "lossless", "lossy"),
        bits=(8, 4),
        tactics=(0,),
        tiers=(),
    )
    assert [p["id"] for p in hit_plan] == [
        "original-bf16",
        "lossless-bf16",
        "lossy-int8-dit",
        "lossy-int4-dit",
    ]


def test_pir2_kernel_classifier_buckets():
    mod = _load_bench()
    assert mod.classify_cuda_kernel("_vision_qkv_rope_bhsd_kernel") == "norm_rope"
    assert mod.classify_cuda_kernel("_qkv_qknorm_rope_bhsd_kernel") == "norm_rope"
    assert mod.classify_cuda_kernel("_layernorm_modulation_kernel") == "norm_rope"
    assert mod.classify_cuda_kernel("_residual_layernorm_kernel") == "norm_rope"
    assert mod.classify_cuda_kernel("_pir2_rmsnorm_kernel") == "norm_rope"
    assert mod.classify_cuda_kernel("_gelu_tanh_kernel") == "elementwise"
    assert mod.classify_cuda_kernel("_swiglu_merged_kernel") == "elementwise"
    assert mod.classify_cuda_kernel("_qkv_bhsd_masked_kernel") == "copy_mem"
    assert mod.classify_cuda_kernel("_kv_bhsd_masked_kernel") == "copy_mem"


def test_pir2_production_block_linear_counts():
    torch = pytest.importorskip("torch")
    from robotics_bench.models.pir2.modeling_pir2 import PiR2Config, PiR2Model

    with torch.device("meta"):
        model = PiR2Model(PiR2Config.libero_spatial())
    assert model.block_linear_counts() == {
        "vision": 96,
        "language": 112,
        "vl_self_attention": 24,
        "dit": 226,
        "total": 458,
    }


def test_pir2_small_forward_lossless_parity_and_rollback_cpu():
    torch = pytest.importorskip("torch")
    from robotics_bench.models.pir2.modeling_pir2 import PiR2Config, PiR2Model
    from robotics_bench.optimizations.config import OptimizationConfig
    from robotics_bench.optimizations.pir2 import optimize_pir2

    cfg = PiR2Config(
        vision_depth=2,
        vision_hidden_size=32,
        vision_num_heads=4,
        vision_intermediate_size=64,
        vision_patch_size=4,
        vision_temporal_patch_size=2,
        vision_spatial_merge_size=2,
        vision_out_hidden_size=48,
        vision_deepstack_indexes=(0,),
        vision_num_cameras=2,
        vision_grid_hw=(4, 4),
        text_num_layers=2,
        text_hidden_size=48,
        text_intermediate_size=96,
        text_num_heads=4,
        text_num_kv_heads=2,
        text_head_dim=12,
        text_vocab_size=128,
        text_seq_len=14,
        text_visual_start=2,
        vlsa_num_layers=2,
        vlsa_num_heads=4,
        vlsa_head_dim=12,
        dit_num_layers=4,
        dit_num_heads=4,
        dit_head_dim=8,
        dit_output_dim=24,
        action_horizon=6,
        max_state_dim=10,
        max_action_dim=12,
        hidden_size=24,
        max_num_embodiments=4,
    )
    torch.manual_seed(7)
    model = PiR2Model(cfg).eval()
    patch_dim = 3 * 2 * 4 * 4
    pixel_values = torch.randn(cfg.num_vision_patches, patch_dim)
    input_ids = torch.randint(1, 100, (1, cfg.text_seq_len))
    visual_idx = torch.arange(2, 2 + cfg.num_visual_tokens, dtype=torch.long)
    image_mask = torch.zeros(1, cfg.text_seq_len, dtype=torch.bool)
    image_mask[0, visual_idx] = True
    state = torch.randn(1, 1, cfg.max_state_dim)
    emb_id = torch.tensor([0], dtype=torch.long)
    buf = torch.randn(1, cfg.action_horizon, cfg.max_action_dim)
    buf_t = torch.zeros(1, cfg.action_horizon)
    noise = torch.randn(1, cfg.slide_steps, cfg.max_action_dim)

    with torch.inference_mode():
        ref = model.predict_action(
            pixel_values,
            input_ids,
            visual_idx,
            image_mask,
            state,
            emb_id,
            buf,
            buf_t,
            noise,
        )
        assert ref.shape == (1, cfg.action_horizon, cfg.max_action_dim)

        opt_cfg = OptimizationConfig(
            switches=("projection_fusion", "condition_cache", "modulation", "rope"),
            precision="bf16",
            scopes=("vision", "text", "dit"),
        )
        with optimize_pir2(model, opt_cfg) as rep:
            actual = model.predict_action(
                pixel_values,
                input_ids,
                visual_idx,
                image_mask,
                state,
                emb_id,
                buf,
                buf_t,
                noise,
            )
            # Second call with same VLM tensor tests derived_vl_cache hit
            vl_raw = model.encode_vlm(pixel_values, input_ids, visual_idx)
            actual_hit_1 = model.predict_action(
                pixel_values,
                input_ids,
                visual_idx,
                image_mask,
                state,
                emb_id,
                buf,
                buf_t,
                noise,
                cached_vl_raw=vl_raw,
            )
            actual_hit_2 = model.predict_action(
                pixel_values,
                input_ids,
                visual_idx,
                image_mask,
                state,
                emb_id,
                buf,
                buf_t,
                noise,
                cached_vl_raw=vl_raw,
            )
            assert rep["derived_hits"] >= 1

        assert torch.allclose(actual, ref, atol=1e-4, rtol=1e-4)
        assert torch.allclose(actual_hit_1, actual_hit_2, atol=1e-5, rtol=1e-5)

        # Rollback must be bit-exact
        post = model.predict_action(
            pixel_values,
            input_ids,
            visual_idx,
            image_mask,
            state,
            emb_id,
            buf,
            buf_t,
            noise,
        )
        assert torch.equal(post, ref)
