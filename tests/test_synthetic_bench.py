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
                "vae_condition_prefix",
                "vae_norm_fusion",
                "vae_silu_fusion",
            }.issubset(sw)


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
