"""CPU checks for zero-checkpoint cross-device synthetic benchmark CLI and protocols."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks/inference/bench_synthetic.py"
VAE_SCRIPT = (
    Path(__file__).resolve().parents[1] / "benchmarks/inference/synthetic_wan_vae.py"
)


def _load_script(path=SCRIPT, name="_bench_synthetic"):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bench_synthetic_cosmos_full_includes_vae_switches():
    mod = _load_script()
    for model_name in ("cosmos_robocasa", "cosmos_libero"):
        args = mod.build_parser().parse_args(
            ["--model", model_name, "--output-dir", "/tmp/out"]
        )
        assert args.protocols == ["original", "lossless", "lossy"]
        plan = mod.build_variant_plan(
            model_name,
            protocols=("original", "lossless", "lossy"),
            bits=(8, 4),
            tactics=(1,),
            tiers=(3, 6, 8),
        )
        assert plan[0]["config"] is None
        for item in plan[1:]:
            sw = set(item["config"].enabled)
            assert {
                "vae_exact_prefix",
                "vae_channels_last",
                "vae_spatial_padding",
                "vae_norm_fusion",
                "vae_silu_fusion",
                "vae_cuda_graph",
            }.issubset(sw)


def test_vae_exact_prefix_config_validation():
    from robotics_bench.optimizations.config import OptimizationConfig
    from robotics_bench.optimizations.cosmos_vae_fast import exact_prefix_plan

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


def test_synthetic_wan_vae_shapes_and_prefix_equivalence():
    torch = pytest.importorskip("torch")
    from robotics_bench.optimizations.cosmos_prefix import optimize_conditioning_prefix

    wan = _load_script(VAE_SCRIPT, "_synthetic_wan_vae")
    for suite, t_lat, cond_frames, raw_frames, horizon, images in (
        (
            "robocasa",
            11,
            5,
            41,
            32,
            ("primary_image", "secondary_image", "wrist_image"),
        ),
        ("libero", 9, 4, 33, 16, ("primary_image", "wrist_image")),
    ):
        torch.manual_seed(7)
        core = wan.WanVAE_(dim=8, z_dim=4).eval()
        assert core._enc_conv_num == 24
        rms_count = sum(1 for m in core.modules() if type(m).__name__ == "RMS_norm")
        assert rms_count == 22

        mean = torch.zeros(1, 4, 1, 1, 1)
        std = torch.ones(1, 4, 1, 1, 1)

        class _Tok:
            keep_encoder_cache = False
            temporal_compression_factor = 4
            model = SimpleNamespace(
                model=core, is_parallel=False, video_mean=mean, video_std=std
            )

            def get_pixel_num_frames(self, n):
                return 1 + 4 * (n - 1)

            def encode(self, state):
                return core.encode(state, (mean, 1.0 / std))

        class _Policy:
            def __init__(self):
                self.tokenizer = _Tok()
                self.net = SimpleNamespace(
                    training=False, is_context_parallel_enabled=False
                )
                self.config = SimpleNamespace(
                    state_t=t_lat,
                    min_num_conditional_frames=cond_frames,
                    max_num_conditional_frames=cond_frames,
                    use_flowunipc_scheduler=False,
                    denoise_replace_gt_frames=True,
                )

            def denoise(self, x, sigma, condition):
                del sigma, condition
                return x

        policy = _Policy()
        x = torch.randn(1, 3, raw_frames, 32, 32)
        with torch.inference_mode():
            expected = policy.tokenizer.encode(x)
            assert expected.shape == (1, 4, t_lat, 4, 4)

            with optimize_conditioning_prefix(policy) as report:
                with policy._robotics_action_only_context(
                    suite=suite,
                    action_horizon=horizon,
                    image_keys=images,
                    use_proprio=True,
                ):
                    actual = policy.tokenizer.encode(x)
                    mask = torch.zeros(1, 1, t_lat, 4, 4)
                    mask[:, :, :cond_frames] = 1.0
                    policy.denoise(
                        actual,
                        torch.ones(1),
                        SimpleNamespace(condition_video_input_mask_B_C_T_H_W=mask),
                    )
            assert report["encoded_pixel_frames"] == 17
            assert report["skipped_pixel_frames"] == raw_frames - 17
            assert torch.equal(actual[:, :, :cond_frames], expected[:, :, :cond_frames])


def test_vae_exact_prefix_cache_hit_miss_and_channels_last_restore():
    torch = pytest.importorskip("torch")
    from robotics_bench.optimizations.cosmos_vae_fast import (
        optimize_vae_channels_last,
        optimize_vae_exact_prefix,
    )

    wan = _load_script(VAE_SCRIPT, "_synthetic_wan_vae")
    for suite, t_lat, cond_frames, raw_frames, horizon, images, active_frames in (
        (
            "robocasa",
            11,
            5,
            41,
            32,
            ("primary_image", "secondary_image", "wrist_image"),
            12,
        ),
        ("libero", 9, 4, 33, 16, ("primary_image", "wrist_image"), 8),
    ):
        torch.manual_seed(11)
        core = wan.WanVAE_(dim=8, z_dim=4).eval()
        mean = torch.zeros(1, 4, 1, 1, 1)
        std = torch.ones(1, 4, 1, 1, 1)

        class _Tok:
            keep_encoder_cache = False
            temporal_compression_factor = 4
            model = SimpleNamespace(
                model=core, is_parallel=False, video_mean=mean, video_std=std
            )

            def get_pixel_num_frames(self, n):
                return 1 + 4 * (n - 1)

            def encode(self, state):
                return core.encode(state, (mean, 1.0 / std))

        class _Policy:
            def __init__(self):
                self.tokenizer = _Tok()
                self.net = SimpleNamespace(
                    training=False, is_context_parallel_enabled=False
                )
                self.config = SimpleNamespace(
                    state_t=t_lat,
                    min_num_conditional_frames=cond_frames,
                    max_num_conditional_frames=cond_frames,
                    use_flowunipc_scheduler=False,
                    denoise_replace_gt_frames=True,
                )

            def denoise(self, x, sigma, condition):
                del sigma, condition
                return x

        policy = _Policy()
        x1 = torch.randn(1, 3, raw_frames, 32, 32)
        x1[:, :, :5] = -1.0
        x2 = torch.randn(1, 3, raw_frames, 32, 32)
        x2[:, :, :5] = -1.0
        x3 = torch.randn(1, 3, raw_frames, 32, 32)
        boundary = dict(
            suite=suite,
            action_horizon=horizon,
            image_keys=images,
            use_proprio=True,
        )
        mask = torch.zeros(1, 1, t_lat, 4, 4)
        mask[:, :, :cond_frames] = 1.0
        cond = SimpleNamespace(condition_video_input_mask_B_C_T_H_W=mask)

        with torch.inference_mode():
            ref1 = policy.tokenizer.encode(x1)
            ref2 = policy.tokenizer.encode(x2)
            ref3 = policy.tokenizer.encode(x3)

            with (
                optimize_vae_exact_prefix(policy) as rep,
                optimize_vae_channels_last(policy) as cl_rep,
            ):
                assert cl_rep["conv3d_converted"] > 0
                assert cl_rep["resample_patched"] == 3
                for x, ref in ((x1, ref1), (x2, ref2), (x3, ref3)):
                    with policy._robotics_action_only_context(**boundary):
                        out = policy.tokenizer.encode(x)
                        policy.denoise(out, torch.ones(1), cond)
                    torch.testing.assert_close(
                        out[:, :, :cond_frames],
                        ref[:, :, :cond_frames],
                        atol=1e-4,
                        rtol=1e-4,
                    )
            assert rep["prefix_cache_misses"] == 2
            assert rep["prefix_cache_hits"] == 1
            assert rep["requests"] == 3
            assert rep["plan"]["active_frames"] == active_frames
            assert core.conv1.weight.is_contiguous()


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
