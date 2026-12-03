#!/usr/bin/env python3
"""Zero-checkpoint, zero-simulator cross-device end-to-end model timing benchmark.

Supports 3 explicit protocols selectable via `--protocols`:
  1. `original` : Unmodified BF16 model, 0 optimizations.
  2. `lossless` : Lossless optimizations only (fusion + CUDA Graph, BF16).
  3. `lossy`    : Quantization tiers (INT8, progressive mixed W4/W8 tiers, INT4)
                  layered on top of the lossless protocol.

Instantiates repository-owned model architectures with random BF16 weights and
synthetic inputs matching production shapes, so any CUDA GPU (e.g. RTX 6000 Ada,
RTX 3090/4090, A100, Jetson AGX Orin SM87, AGX Thor) can be benchmarked without
downloading checkpoints, datasets, tokenizers, or simulators.

Outputs explicitly tag `weights: "random_init_timing_only"` so timing results
are never confused with trained-model accuracy or closed-loop task success.
"""

from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import importlib.util
import json
import logging
import os
from pathlib import Path
from statistics import median
import sys
import time
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from robotics_bench.optimizations.config import OptimizationConfig, TACTIC_IDS  # noqa: E402


MODEL_CHOICES = (
    "cosmos_robocasa",
    "cosmos_libero",
    "cosmos_dit_robocasa",
    "cosmos_dit_libero",
    "pi05",
)
COSMOS_FULL_MODELS = ("cosmos_robocasa", "cosmos_libero")
PROTOCOL_CHOICES = ("original", "lossless", "lossy")


def _install_cosmos_stubs_if_missing():
    """Allow importing owned minimal_v4_dit.py on bare devices without cosmos_policy."""
    if importlib.util.find_spec("cosmos_policy") is not None:
        return

    import torch
    import torch.nn.functional as F

    def _register(name: str, attrs: dict | None = None):
        mod = sys.modules.get(name)
        if mod is None:
            mod = ModuleType(name)
            mod.__path__ = []
            sys.modules[name] = mod
        if attrs:
            for k, v in attrs.items():
                setattr(mod, k, v)
        return mod

    for pkg in (
        "cosmos_policy",
        "cosmos_policy._src",
        "cosmos_policy._src.imaginaire",
        "cosmos_policy._src.imaginaire.utils",
        "cosmos_policy._src.predict2",
        "cosmos_policy._src.predict2.modules",
        "cosmos_policy._src.predict2.networks",
        "cosmos_policy._src.predict2.utils",
    ):
        _register(pkg)

    def _sdpa_attention(q, k, v, backend="torch", **_kwargs):
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return out.transpose(1, 2).reshape(q.shape[0], q.shape[1], -1)

    class _DataType(Enum):
        IMAGE = "image"
        VIDEO = "video"

    @dataclass
    class _SACConfig:
        mode: str = "none"

        def get_context_fn(self):
            return None

    class _DummyOp:
        pass

    class _WeightTrainingStat(torch.nn.Module):
        pass

    _register(
        "cosmos_policy._src.predict2.utils.kv_cache",
        {"AttentionOpWithKVCache": _DummyOp, "KVCacheConfig": _DummyOp},
    )
    _register("cosmos_policy._src.imaginaire.attention", {"attention": _sdpa_attention})
    _register(
        "cosmos_policy._src.imaginaire.utils", {"log": logging.getLogger("cosmos_stub")}
    )
    _register(
        "cosmos_policy._src.imaginaire.utils.context_parallel",
        {"split_inputs_cp": lambda x, *a, **kw: x},
    )
    _register("cosmos_policy._src.predict2.conditioner", {"DataType": _DataType})
    _register(
        "cosmos_policy._src.predict2.modules.neighborhood_attn",
        {"NeighborhoodAttention": _DummyOp},
    )
    _register(
        "cosmos_policy._src.predict2.networks.a2a_cp",
        {"MinimalA2AAttnOp": _DummyOp, "NattenA2AAttnOp": _DummyOp},
    )
    _register(
        "cosmos_policy._src.predict2.networks.model_weights_stats",
        {"WeightTrainingStat": _WeightTrainingStat},
    )
    _register(
        "cosmos_policy._src.predict2.networks.selective_activation_checkpoint",
        {"SACConfig": _SACConfig},
    )


def _install_lerobot_stubs_if_missing():
    """Allow importing owned PI05Pytorch on bare devices without lerobot installed."""
    if importlib.util.find_spec("lerobot") is not None:
        return
    import torch

    def _register(name: str, attrs: dict | None = None):
        mod = sys.modules.get(name)
        if mod is None:
            mod = ModuleType(name)
            mod.__path__ = []
            sys.modules[name] = mod
        if attrs:
            for k, v in attrs.items():
                setattr(mod, k, v)
        return mod

    for pkg in (
        "lerobot",
        "lerobot.utils",
        "lerobot.configs",
        "lerobot.policies",
        "lerobot.policies.pi05",
    ):
        _register(pkg)

    _register("lerobot.utils.import_utils", {"_transformers_available": True})
    _register("lerobot.configs.policies", {"PreTrainedConfig": object})
    _register("lerobot.policies.pi05.configuration_pi05", {"PI05Config": object})
    _register(
        "lerobot.policies.pretrained",
        {"PreTrainedPolicy": torch.nn.Module, "T": object},
    )
    _register(
        "lerobot.utils.constants",
        {
            "ACTION": "action",
            "OBS_LANGUAGE_ATTENTION_MASK": "observation.language.attention_mask",
            "OBS_LANGUAGE_TOKENS": "observation.language.tokens",
            "OPENPI_ATTENTION_MASK_VALUE": -2.3819763e38,
        },
    )


def build_variant_plan(
    model_name: str,
    *,
    protocols: tuple[str, ...],
    bits: tuple[int, ...],
    tactics: tuple[int, ...],
    tiers: tuple[int, ...],
) -> list[dict]:
    """Build ordered (protocol, id, tier_label, OptimizationConfig | None) plan."""
    is_pi05 = model_name == "pi05"
    is_cosmos_full = model_name in COSMOS_FULL_MODELS
    if is_pi05:
        lossless_sw = (
            "flow_loop",
            "mask_cache",
            "rope",
            "gated_residual",
            "gelu_mul",
            "norm",
            "cuda_graph",
        )
        lossy_extra = (
            "rmsnorm_quant",
            "shared_quant",
            "activation_quant_fusion",
            "integer_pack_reuse",
        )
        default_scopes = ("text",)
    else:
        vae_lossless = (
            (
                "vae_exact_prefix",
                "vae_channels_last",
                "vae_spatial_padding",
                "vae_norm_fusion",
                "vae_silu_fusion",
                "vae_cuda_graph",
            )
            if is_cosmos_full
            else ()
        )
        lossless_sw = (
            *vae_lossless,
            "modulation",
            "gated_residual",
            "cuda_graph",
            "adaln_batch",
            "qk_norm_rope",
        )
        lossy_extra = (
            "modulation_quant",
            "shared_quant",
            "activation_quant_fusion",
            "integer_pack_reuse",
        )
        default_scopes = ("dit",)

    plan: list[dict] = []
    if "original" in protocols:
        plan.append(
            {
                "protocol": "original",
                "id": "original-bf16",
                "tier_label": "bf16 (0 opt)",
                "config": None,
            }
        )
    if "lossless" in protocols:
        plan.append(
            {
                "protocol": "lossless",
                "id": "lossless-bf16",
                "tier_label": "bf16 (lossless)",
                "config": OptimizationConfig(
                    switches=lossless_sw, precision="bf16", scopes=default_scopes
                ),
            }
        )
    if "lossy" in protocols:
        if is_pi05:
            # Tiered lossy configs for PI0.5: INT8 text, INT8 text+expert, INT4 text
            pi05_tiers: list[tuple[str, str, tuple[str, ...]]] = []
            if 8 in bits:
                pi05_tiers.append(("int8-text", "int8", ("text",)))
                pi05_tiers.append(("int8-text+expert", "int8", ("text", "expert")))
            if 4 in bits:
                pi05_tiers.append(("int4-text", "int4", ("text",)))
            for label, prec, scopes in pi05_tiers:
                for tactic in tactics:
                    suffix = f"-t{tactic}" if len(tactics) > 1 else ""
                    plan.append(
                        {
                            "protocol": "lossy",
                            "id": f"lossy-{label}{suffix}",
                            "tier_label": f"{label} (t{tactic})",
                            "config": OptimizationConfig(
                                switches=(*lossless_sw, *lossy_extra),
                                precision=prec,
                                scopes=scopes,
                                tactic=tactic,
                            ),
                        }
                    )
        else:
            # Tiered lossy configs for Cosmos DiT: INT8, mixed W4-T{k}, INT4
            for tactic in tactics:
                suffix = f"-t{tactic}" if len(tactics) > 1 else ""
                if 8 in bits:
                    plan.append(
                        {
                            "protocol": "lossy",
                            "id": f"lossy-int8{suffix}",
                            "tier_label": f"W8A8 all (t{tactic})",
                            "config": OptimizationConfig(
                                switches=(*lossless_sw, *lossy_extra),
                                precision="int8",
                                scopes=("dit",),
                                tactic=tactic,
                            ),
                        }
                    )
                for tier in tiers:
                    if 1 <= tier <= 10:
                        plan.append(
                            {
                                "protocol": "lossy",
                                "id": f"lossy-w4-tier{tier}{suffix}",
                                "tier_label": f"mixed W4-T{tier} (t{tactic})",
                                "config": OptimizationConfig(
                                    switches=(*lossless_sw, *lossy_extra),
                                    precision="int8",
                                    scopes=("dit",),
                                    tactic=tactic,
                                    quant_tier=tier,
                                ),
                            }
                        )
                if 4 in bits:
                    plan.append(
                        {
                            "protocol": "lossy",
                            "id": f"lossy-int4{suffix}",
                            "tier_label": f"W4A4 all (t{tactic})",
                            "config": OptimizationConfig(
                                switches=(*lossless_sw, *lossy_extra),
                                precision="int4",
                                scopes=("dit",),
                                tactic=tactic,
                            ),
                        }
                    )
    return plan


def _load_synthetic_wan_vae():
    module_path = Path(__file__).resolve().parent / "synthetic_wan_vae.py"
    spec = importlib.util.spec_from_file_location("_synthetic_wan_vae", module_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_cosmos_net(*, attn_backend: str, device: str):
    import torch

    _install_cosmos_stubs_if_missing()
    from robotics_bench.models.cosmos import minimal_v4_dit as dit
    from robotics_bench.optimizations.cosmos import optimize_cosmos

    if attn_backend == "auto":
        backend = "transformer_engine" if dit._HAS_TRANSFORMER_ENGINE else "torch"
    else:
        backend = attn_backend

    torch.manual_seed(0)
    net = (
        dit.MiniTrainDIT(
            max_img_h=240,
            max_img_w=240,
            max_frames=128,
            in_channels=16,
            out_channels=16,
            patch_spatial=2,
            patch_temporal=1,
            concat_padding_mask=True,
            model_channels=2048,
            num_blocks=28,
            num_heads=16,
            mlp_ratio=4.0,
            atten_backend=backend,
            crossattn_emb_channels=1024,
            use_adaln_lora=True,
            adaln_lora_dim=256,
            pos_emb_cls="rope3d",
            rope_enable_fps_modulation=False,
        )
        .eval()
        .to(device=device, dtype=torch.bfloat16)
    )
    return dit, optimize_cosmos, backend, net


def _build_cosmos_dit(model_name: str, *, steps: int, attn_backend: str, device: str):
    import torch

    dit, optimize_cosmos, backend, net = _build_cosmos_net(
        attn_backend=attn_backend, device=device
    )

    t_latent = 11 if model_name == "cosmos_dit_robocasa" else 9
    h_latent, w_latent = 28, 28
    in_channels = 16
    cross_len = 512

    wrapper = SimpleNamespace(net=net)

    x = torch.randn(
        1,
        in_channels,
        t_latent,
        h_latent,
        w_latent,
        device=device,
        dtype=torch.bfloat16,
    )
    timesteps = torch.full((1, t_latent), 0.5, device=device, dtype=torch.bfloat16)
    crossattn = torch.randn(1, cross_len, 1024, device=device, dtype=torch.bfloat16)
    fps = torch.tensor([16.0], device=device, dtype=torch.bfloat16)
    pad_mask = torch.zeros(
        1, 1, h_latent, w_latent, device=device, dtype=torch.bfloat16
    )

    def call():
        cur = x
        with torch.inference_mode():
            for _ in range(steps):
                cur = wrapper.net(
                    cur,
                    timesteps,
                    crossattn,
                    fps=fps,
                    padding_mask=pad_mask,
                    data_type=dit.DataType.VIDEO,
                )
        return cur

    meta = {
        "architecture": "Cosmos-Policy-Predict2-2B-DiT",
        "attn_backend": backend,
        "steps": steps,
        "latent_shape": [1, in_channels, t_latent, h_latent, w_latent],
        "tokens_per_step": t_latent * (h_latent // 2) * (w_latent // 2),
        "scope": "dit_only_no_vae",
    }
    return call, lambda cfg: optimize_cosmos(wrapper, cfg), meta


def _build_cosmos_full(model_name: str, *, steps: int, attn_backend: str, device: str):
    """Build full action-only Cosmos policy: Wan2.1 3D VAE Encoder + 5-step 2B DiT."""
    import torch

    dit, optimize_cosmos, backend, net = _build_cosmos_net(
        attn_backend=attn_backend, device=device
    )
    wan_mod = _load_synthetic_wan_vae()

    is_robocasa = model_name == "cosmos_robocasa"
    suite = "robocasa" if is_robocasa else "libero"
    t_latent, cond_frames = (11, 5) if is_robocasa else (9, 4)
    action_horizon = 32 if is_robocasa else 16
    image_keys = (
        ("primary_image", "secondary_image", "wrist_image")
        if is_robocasa
        else ("primary_image", "wrist_image")
    )
    raw_frames = 1 + 4 * (t_latent - 1)
    h_latent, w_latent = 28, 28
    in_channels = 16
    cross_len = 512

    torch.manual_seed(1)
    tokenizer = wan_mod.SyntheticWanTokenizer(device=device, dtype=torch.bfloat16)

    timesteps = torch.full((1, t_latent), 0.5, device=device, dtype=torch.bfloat16)
    crossattn = torch.randn(1, cross_len, 1024, device=device, dtype=torch.bfloat16)
    fps = torch.tensor([16.0], device=device, dtype=torch.bfloat16)
    pad_mask = torch.zeros(
        1, 1, h_latent, w_latent, device=device, dtype=torch.bfloat16
    )

    class _SyntheticCosmosPolicy:
        def __init__(self):
            self.net = net
            self.tokenizer = tokenizer
            self.config = SimpleNamespace(
                state_t=t_latent,
                min_num_conditional_frames=cond_frames,
                max_num_conditional_frames=cond_frames,
                use_flowunipc_scheduler=False,
                denoise_replace_gt_frames=True,
            )

        def denoise(self, x, sigma, condition):
            del sigma, condition
            return self.net(
                x,
                timesteps,
                crossattn,
                fps=fps,
                padding_mask=pad_mask,
                data_type=dit.DataType.VIDEO,
            )

    policy = _SyntheticCosmosPolicy()

    raw_video = torch.randn(
        1, 3, raw_frames, 224, 224, device=device, dtype=torch.bfloat16
    )
    # Match real Cosmos action input: frame 0 + frames 1..4 (proprio) are constant blank frames.
    raw_video[:, :, :5] = -1.0
    noise = torch.randn(
        1,
        in_channels,
        t_latent,
        h_latent,
        w_latent,
        device=device,
        dtype=torch.bfloat16,
    )
    cond_mask = torch.zeros(
        1, 1, t_latent, h_latent, w_latent, device=device, dtype=torch.bfloat16
    )
    cond_mask[:, :, :cond_frames] = 1.0
    condition = SimpleNamespace(condition_video_input_mask_B_C_T_H_W=cond_mask)
    sigma = torch.ones(1, device=device, dtype=torch.bfloat16)
    boundary = dict(
        suite=suite,
        action_horizon=action_horizon,
        image_keys=image_keys,
        use_proprio=True,
    )

    def call():
        with torch.inference_mode():
            ctx = (
                policy._robotics_action_only_context(**boundary)
                if hasattr(policy, "_robotics_action_only_context")
                else nullcontext()
            )
            with ctx:
                latent_cond = policy.tokenizer.encode(raw_video)
                cur = latent_cond * cond_mask + noise * (1.0 - cond_mask)
                for _ in range(steps):
                    cur = policy.denoise(cur, sigma, condition)
                    cur = latent_cond * cond_mask + cur * (1.0 - cond_mask)
        return cur

    meta = {
        "architecture": "Cosmos-Policy-Predict2-2B (Wan2.1 3D VAE Encoder + 28L DiT)",
        "attn_backend": backend,
        "steps": steps,
        "raw_video_shape": [1, 3, raw_frames, 224, 224],
        "latent_shape": [1, in_channels, t_latent, h_latent, w_latent],
        "condition_frames": cond_frames,
        "tokens_per_step": t_latent * (h_latent // 2) * (w_latent // 2),
        "scope": "full_action_policy_vae_encoder_plus_dit",
    }
    return call, lambda cfg: optimize_cosmos(policy, cfg), meta


def _build_pi05(*, steps: int, device: str):
    import torch

    _install_lerobot_stubs_if_missing()
    from robotics_bench.models.pi05.modeling_pi05 import PI05Pytorch
    from robotics_bench.optimizations.pi05 import optimize_pi05

    cfg = SimpleNamespace(
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        dtype="bfloat16",
        max_action_dim=32,
        chunk_size=50,
        n_action_steps=5,
        num_inference_steps=steps,
        min_period=4e-3,
        max_period=4.0,
        image_resolution=(224, 224),
        compile_model=False,
        compile_mode="default",
        gradient_checkpointing=False,
    )
    torch.manual_seed(0)
    model = PI05Pytorch(cfg).eval().to(device=device)

    images = [
        torch.randn(1, 3, 224, 224, device=device, dtype=torch.bfloat16),
        torch.randn(1, 3, 224, 224, device=device, dtype=torch.bfloat16),
        torch.zeros(1, 3, 224, 224, device=device, dtype=torch.bfloat16),
    ]
    img_masks = [
        torch.ones(1, device=device, dtype=torch.bool),
        torch.ones(1, device=device, dtype=torch.bool),
        torch.zeros(1, device=device, dtype=torch.bool),
    ]
    tokens = torch.randint(1, 1000, (1, 200), device=device, dtype=torch.long)
    masks = torch.ones(1, 200, device=device, dtype=torch.bool)
    noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, device=device)

    def call():
        with torch.inference_mode():
            return model.sample_actions(
                images, img_masks, tokens, masks, noise=noise, num_steps=steps
            )

    meta = {
        "architecture": "PI0.5 (PaliGemma-2B + Gemma-300M Expert)",
        "steps": steps,
        "chunk_size": cfg.chunk_size,
        "text_tokens": 200,
        "scope": "full_policy_model",
    }
    return call, lambda opt_cfg: optimize_pi05(model, opt_cfg), meta


def _measure(call, *, warmup: int, repeats: int):
    import torch

    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    wall_samples = []
    gpu_samples = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        torch.cuda.synchronize()
        start_ev.record()
        t0 = time.perf_counter()
        call()
        end_ev.record()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        wall_samples.append((t1 - t0) * 1000.0)
        gpu_samples.append(float(start_ev.elapsed_time(end_ev)))
    return {
        "wall_median_ms": median(wall_samples),
        "gpu_median_ms": median(gpu_samples),
        "wall_samples_ms": wall_samples,
        "gpu_samples_ms": gpu_samples,
    }


def _collect_profile(call, output_dir: Path, variant_id: str):
    import torch

    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
    ) as prof:
        call()
        torch.cuda.synchronize()
    table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
    (output_dir / f"{variant_id}-profile.txt").write_text(table, encoding="utf-8")
    prof.export_chrome_trace(str(output_dir / f"{variant_id}-trace.json"))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODEL_CHOICES, required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--steps", type=int)
    p.add_argument(
        "--protocols",
        choices=PROTOCOL_CHOICES,
        nargs="+",
        default=list(PROTOCOL_CHOICES),
        help="Protocols to run: original (0 opt), lossless (BF16 fusion+graph), lossy (quant tiers)",
    )
    p.add_argument("--bits", type=int, choices=(4, 8), nargs="+", default=[8, 4])
    p.add_argument("--tactics", type=int, choices=TACTIC_IDS, nargs="+", default=[0])
    p.add_argument(
        "--tiers",
        type=int,
        choices=range(0, 11),
        nargs="*",
        default=[3, 6, 8],
        help="Cosmos progressive mixed W4/W8 tiers (1..10); pass 0 or empty to skip mixed tiers",
    )
    p.add_argument(
        "--attn-backend",
        choices=("auto", "torch", "transformer_engine"),
        default="auto",
    )
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--output-dir", type=Path, required=True)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.warmup < 1 or args.repeats < 3:
        raise ValueError("Require --warmup >= 1 and --repeats >= 3")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for bench_synthetic.py")

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    steps = args.steps or (10 if args.model == "pi05" else 5)

    if args.model == "pi05":
        call, apply_opt, model_meta = _build_pi05(steps=steps, device=device)
    elif args.model in COSMOS_FULL_MODELS:
        call, apply_opt, model_meta = _build_cosmos_full(
            args.model, steps=steps, attn_backend=args.attn_backend, device=device
        )
    else:
        call, apply_opt, model_meta = _build_cosmos_dit(
            args.model, steps=steps, attn_backend=args.attn_backend, device=device
        )

    plan = build_variant_plan(
        args.model,
        protocols=tuple(args.protocols),
        bits=tuple(args.bits),
        tactics=tuple(args.tactics),
        tiers=tuple(args.tiers),
    )

    rows = []
    orig_wall = orig_gpu = lossless_wall = lossless_gpu = None
    for item in plan:
        vid = item["id"]
        opt_cfg = item["config"]
        if opt_cfg is None:
            stats = _measure(call, warmup=args.warmup, repeats=args.repeats)
            if args.profile:
                _collect_profile(call, out_dir, vid)
        else:
            with apply_opt(opt_cfg):
                stats = _measure(call, warmup=args.warmup, repeats=args.repeats)
                if args.profile:
                    _collect_profile(call, out_dir, vid)
        if item["protocol"] == "original":
            orig_wall, orig_gpu = stats["wall_median_ms"], stats["gpu_median_ms"]
        elif item["protocol"] == "lossless":
            lossless_wall, lossless_gpu = (
                stats["wall_median_ms"],
                stats["gpu_median_ms"],
            )
        rows.append(
            {
                "protocol": item["protocol"],
                "id": vid,
                "tier_label": item["tier_label"],
                "precision": "bf16" if opt_cfg is None else opt_cfg.precision_label,
                "tactic": (
                    None
                    if opt_cfg is None or opt_cfg.precision == "bf16"
                    else opt_cfg.tactic
                ),
                **stats,
                "speedup_vs_original": (
                    None if orig_wall is None else orig_wall / stats["wall_median_ms"]
                ),
                "gpu_speedup_vs_original": (
                    None if orig_gpu is None else orig_gpu / stats["gpu_median_ms"]
                ),
                "speedup_vs_lossless": (
                    None
                    if lossless_wall is None
                    else lossless_wall / stats["wall_median_ms"]
                ),
                "gpu_speedup_vs_lossless": (
                    None
                    if lossless_gpu is None
                    else lossless_gpu / stats["gpu_median_ms"]
                ),
            }
        )

    props = torch.cuda.get_device_properties(0)
    summary = {
        "weights": "random_init_timing_only",
        "model": args.model,
        **model_meta,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "results": rows,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "gpu",
                "sm_cc",
                "model",
                "protocol",
                "variant",
                "tier_label",
                "precision",
                "tactic",
                "wall_median_ms",
                "gpu_median_ms",
                "gpu_speedup_vs_original",
                "gpu_speedup_vs_lossless",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    summary["gpu"],
                    summary["compute_capability"],
                    args.model,
                    r["protocol"],
                    r["id"],
                    r["tier_label"],
                    r["precision"],
                    "" if r["tactic"] is None else r["tactic"],
                    f"{r['wall_median_ms']:.3f}",
                    f"{r['gpu_median_ms']:.3f}",
                    ""
                    if r["gpu_speedup_vs_original"] is None
                    else f"{r['gpu_speedup_vs_original']:.3f}",
                    ""
                    if r["gpu_speedup_vs_lossless"] is None
                    else f"{r['gpu_speedup_vs_lossless']:.3f}",
                ]
            )

    print(
        f"\n[{summary['gpu']} (SM{summary['compute_capability']}, {summary['sm_count']} SMs)] "
        f"{args.model} (weights=random_init_timing_only)"
    )
    print(
        f"{'Protocol':<10} {'Variant':<24} {'Wall(ms)':>10} {'GPU(ms)':>10} {'vsOrig':>9} {'vsLossless':>11}"
    )
    print("-" * 78)
    for r in rows:
        vs_orig = (
            "—"
            if r["gpu_speedup_vs_original"] is None
            else f"{r['gpu_speedup_vs_original']:.3f}x"
        )
        vs_ll = (
            "—"
            if r["gpu_speedup_vs_lossless"] is None
            else f"{r['gpu_speedup_vs_lossless']:.3f}x"
        )
        print(
            f"{r['protocol']:<10} {r['id']:<24} {r['wall_median_ms']:>10.2f} "
            f"{r['gpu_median_ms']:>10.2f} {vs_orig:>9} {vs_ll:>11}"
        )


if __name__ == "__main__":
    main()
