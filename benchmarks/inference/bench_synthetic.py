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
    "psi0",
    "psi0_sonic",
)
COSMOS_FULL_MODELS = ("cosmos_robocasa", "cosmos_libero")
PSI0_MODELS = ("psi0", "psi0_sonic")
PROTOCOL_CHOICES = ("original", "lossless", "lossy")

PROFILE_CATEGORIES = (
    "gemm_bf16",
    "gemm_int",
    "conv",
    "attention",
    "quant_pack",
    "norm_rope",
    "elementwise",
    "copy_mem",
    "other",
)


def classify_cuda_kernel(name: str) -> str:
    """Classify a PyTorch profiler CUDA kernel name into a coarse breakdown bucket."""
    low = name.lower()
    if any(
        tok in low
        for tok in (
            "_prepare",
            "_rmsnorm_quant",
            "_layernorm_quant",
            "_residual_rmsnorm_quant",
            "_bhsd_quant",
            "_silu_mul_quant",
            "_pack_modulated",
            "pack_activation",
            "_dual_modulation_quant",
            "normalize_pack",
        )
    ):
        return "quant_pack"
    if any(
        tok in low
        for tok in (
            "fmha",
            "flash_attn",
            "flash_fwd",
            "efficient_attention",
            "cudnn_sdpa",
            "scaled_dot_product",
        )
    ):
        return "attention"
    if any(
        tok in low
        for tok in ("xmma_fprop", "implicit_convolve", "cudnn", "conv3d", "conv2d")
    ):
        return "conv"
    if any(
        tok in low
        for tok in (
            "integer_subbyte",
            "defaultgemmwithvisitor",
            "i16832",
            "i16864",
            "i8816",
            "int4",
            "int8",
            "cutlass_integer",
            "gemm_s8",
            "gemm_s4",
            "s8_s8",
            "s4_s4",
        )
    ):
        return "gemm_int"
    if any(
        tok in low
        for tok in (
            "gemm",
            "gemv",
            "cutlass",
            "cublas",
            "splitk",
            "s1688",
            "s16816",
            "hmma",
        )
    ):
        return "gemm_bf16"
    if any(
        tok in low
        for tok in (
            "layer_norm",
            "rms_norm",
            "rmsnorm",
            "_rope",
            "rotary",
            "qk_norm",
            "_vae_norm",
            "reduce_kernel",
            "_qkv_rope",
            "_qkv_rmsnorm",
            "_joint_qkv",
        )
    ):
        return "norm_rope"
    if any(tok in low for tok in ("memcpy", "memset", "catarray", "copy_kernel")):
        return "copy_mem"
    if any(
        tok in low
        for tok in (
            "elementwise",
            "modulate",
            "residual",
            "gelu",
            "silu",
            "swiglu",
            "index_",
            "scatter",
            "gather",
            "fill",
            "softmax",
        )
    ):
        return "elementwise"
    return "other"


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
    is_psi0 = model_name in PSI0_MODELS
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
    elif is_psi0:
        lossless_sw = (
            "projection_fusion",
            "condition_cache",
            "modulation",
            "gated_residual",
            "rope",
            "cuda_graph",
        )
        lossy_extra = (
            "rmsnorm_quant",
            "modulation_quant",
            "activation_quant_fusion",
            "integer_pack_reuse",
            "integer_biasless",
        )
        default_scopes = ("vision", "text", "dit")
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
        elif is_psi0:
            # Tiered lossy configs for Psi0:
            # VLM-only (vision+text), VLM+DiT-obs (M>=110, keeping small-M=30 act BF16), and All
            psi0_tiers: list[tuple[str, str, tuple[str, ...]]] = []
            if 8 in bits:
                psi0_tiers.append(("int8-vlm", "int8", ("vision", "text")))
                psi0_tiers.append(
                    ("int8-vlm+obs", "int8", ("vision", "text", "dit_obs"))
                )
                psi0_tiers.append(("int8-all", "int8", ("vision", "text", "dit")))
            if 4 in bits:
                psi0_tiers.append(("int4-vlm", "int4", ("vision", "text")))
                psi0_tiers.append(
                    ("int4-vlm+obs", "int4", ("vision", "text", "dit_obs"))
                )
                psi0_tiers.append(("int4-all", "int4", ("vision", "text", "dit")))
            for label, prec, scopes in psi0_tiers:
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


def _build_psi0(model_name: str, *, steps: int, device: str):
    """Build standalone Psi0 (Qwen3-VL-2B + 6-block Flow-Matching Action DiT)."""
    import torch

    from robotics_bench.models.psi0.modeling_psi0 import Psi0Config, Psi0Model
    from robotics_bench.optimizations.psi0 import optimize_psi0

    cfg = (
        Psi0Config.sonic() if model_name == "psi0_sonic" else Psi0Config.decoupled_wbc()
    )
    cfg.num_inference_steps = steps
    torch.manual_seed(0)
    model = Psi0Model(cfg).eval().to(device=device, dtype=torch.bfloat16)

    patch_dim = (
        3
        * cfg.vision_temporal_patch_size
        * cfg.vision_patch_size
        * cfg.vision_patch_size
    )
    pixel_values = torch.randn(
        cfg.num_vision_patches, patch_dim, device=device, dtype=torch.bfloat16
    )
    input_ids = torch.randint(
        1, 1000, (1, cfg.text_seq_len), device=device, dtype=torch.long
    )
    visual_idx = torch.arange(
        cfg.text_visual_start,
        cfg.text_visual_start + cfg.num_visual_tokens,
        device=device,
        dtype=torch.long,
    )
    states = torch.randn(1, 1, cfg.odim, device=device, dtype=torch.bfloat16)
    noise = torch.randn(
        1, cfg.action_chunk_size, cfg.action_dim, device=device, dtype=torch.bfloat16
    )

    def call(stage_events=None):
        with torch.inference_mode():
            return model.predict_action(
                pixel_values,
                input_ids,
                visual_idx,
                states,
                noise,
                num_steps=steps,
                stage_events=stage_events,
            )

    meta = {
        "architecture": (
            f"Psi0 ({'78-D SONIC' if model_name == 'psi0_sonic' else '36-D Decoupled-WBC'}: "
            "Qwen3-VL-2B + 6L Dual-Stream Flow DiT)"
        ),
        "steps": steps,
        "action_dim": cfg.action_dim,
        "state_dim": cfg.odim,
        "action_chunk_size": cfg.action_chunk_size,
        "vision_patches": cfg.num_vision_patches,
        "visual_tokens": cfg.num_visual_tokens,
        "text_seq_len": cfg.text_seq_len,
        "block_linears": model.block_linear_counts(),
        "has_stage_events": True,
        "scope": "full_policy_model",
    }
    return call, lambda opt_cfg: optimize_psi0(model, opt_cfg), meta


def _measure(call, *, warmup: int, repeats: int, has_stage_events: bool = False):
    import torch

    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    wall_samples = []
    gpu_samples = []
    stage_samples: dict[str, list[float]] = {
        "vision_ms": [],
        "language_ms": [],
        "dit_ms": [],
    }
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    stage_events = (
        {
            "start": torch.cuda.Event(enable_timing=True),
            "vision_end": torch.cuda.Event(enable_timing=True),
            "language_end": torch.cuda.Event(enable_timing=True),
            "end": torch.cuda.Event(enable_timing=True),
        }
        if has_stage_events
        else None
    )
    for _ in range(repeats):
        torch.cuda.synchronize()
        start_ev.record()
        t0 = time.perf_counter()
        if stage_events is not None:
            call(stage_events=stage_events)
        else:
            call()
        end_ev.record()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        wall_samples.append((t1 - t0) * 1000.0)
        gpu_samples.append(float(start_ev.elapsed_time(end_ev)))
        if stage_events is not None:
            stage_samples["vision_ms"].append(
                float(stage_events["start"].elapsed_time(stage_events["vision_end"]))
            )
            stage_samples["language_ms"].append(
                float(
                    stage_events["vision_end"].elapsed_time(
                        stage_events["language_end"]
                    )
                )
            )
            stage_samples["dit_ms"].append(
                float(stage_events["language_end"].elapsed_time(stage_events["end"]))
            )
    result = {
        "wall_median_ms": median(wall_samples),
        "gpu_median_ms": median(gpu_samples),
        "wall_samples_ms": wall_samples,
        "gpu_samples_ms": gpu_samples,
    }
    if has_stage_events:
        result["stages_median_ms"] = {k: median(v) for k, v in stage_samples.items()}
    return result


def _collect_profile(call, output_dir: Path, variant_id: str) -> dict:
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
    averages = prof.key_averages()
    table = averages.table(sort_by="self_cuda_time_total", row_limit=40)
    (output_dir / f"{variant_id}-profile.txt").write_text(table, encoding="utf-8")
    prof.export_chrome_trace(str(output_dir / f"{variant_id}-trace.json"))

    buckets = {cat: 0.0 for cat in PROFILE_CATEGORIES}
    top_kernels = []
    for item in averages:
        cuda_us = float(
            getattr(item, "self_device_time_total", None)
            or getattr(item, "self_cuda_time_total", 0.0)
        )
        if cuda_us <= 0.0:
            continue
        ms = cuda_us / 1000.0
        cat = classify_cuda_kernel(item.key)
        buckets[cat] += ms
        top_kernels.append(
            {"name": item.key, "category": cat, "cuda_ms": ms, "calls": item.count}
        )
    top_kernels.sort(key=lambda row: -row["cuda_ms"])
    total_ms = sum(buckets.values())
    pct = {
        cat: (0.0 if total_ms <= 0.0 else 100.0 * buckets[cat] / total_ms)
        for cat in PROFILE_CATEGORIES
    }
    return {
        "variant": variant_id,
        "total_cuda_kernel_ms": total_ms,
        "categories_ms": buckets,
        "categories_pct": pct,
        "top_kernels": top_kernels[:15],
    }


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
    steps = args.steps or (10 if args.model in ("pi05", *PSI0_MODELS) else 5)

    if args.model == "pi05":
        call, apply_opt, model_meta = _build_pi05(steps=steps, device=device)
    elif args.model in PSI0_MODELS:
        call, apply_opt, model_meta = _build_psi0(
            args.model, steps=steps, device=device
        )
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

    has_stages = bool(model_meta.get("has_stage_events", False))
    rows = []
    profile_rows = []
    orig_wall = orig_gpu = lossless_wall = lossless_gpu = None
    for item in plan:
        vid = item["id"]
        opt_cfg = item["config"]
        if opt_cfg is None:
            stats = _measure(
                call,
                warmup=args.warmup,
                repeats=args.repeats,
                has_stage_events=has_stages,
            )
            if args.profile:
                profile_rows.append(_collect_profile(call, out_dir, vid))
        else:
            with apply_opt(opt_cfg):
                stats = _measure(
                    call,
                    warmup=args.warmup,
                    repeats=args.repeats,
                    has_stage_events=has_stages,
                )
                if args.profile:
                    profile_rows.append(_collect_profile(call, out_dir, vid))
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
        header = [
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
        if has_stages:
            header.extend(["vision_ms", "language_ms", "dit_ms"])
        writer.writerow(header)
        for r in rows:
            csv_row = [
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
            if has_stages:
                st = r["stages_median_ms"]
                csv_row.extend(
                    [
                        f"{st['vision_ms']:.3f}",
                        f"{st['language_ms']:.3f}",
                        f"{st['dit_ms']:.3f}",
                    ]
                )
            writer.writerow(csv_row)

    print(
        f"\n[{summary['gpu']} (SM{summary['compute_capability']}, {summary['sm_count']} SMs)] "
        f"{args.model} (weights=random_init_timing_only)"
    )
    if has_stages:
        print(
            f"{'Protocol':<10} {'Variant':<22} {'Vision':>8} {'Lang':>8} {'DiT':>8} "
            f"{'GPU(ms)':>9} {'Wall(ms)':>9} {'vsOrig':>8} {'vsLL':>8}"
        )
        print("-" * 98)
        for r in rows:
            st = r["stages_median_ms"]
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
                f"{r['protocol']:<10} {r['id']:<22} {st['vision_ms']:>8.2f} "
                f"{st['language_ms']:>8.2f} {st['dit_ms']:>8.2f} "
                f"{r['gpu_median_ms']:>9.2f} {r['wall_median_ms']:>9.2f} "
                f"{vs_orig:>8} {vs_ll:>8}"
            )
    else:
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

    if profile_rows:
        (out_dir / "profile_breakdown.json").write_text(
            json.dumps(profile_rows, indent=2) + "\n", encoding="utf-8"
        )
        md_lines = [
            f"# Operator Breakdown: `{args.model}` on {summary['gpu']} (SM{summary['compute_capability']})",
            "",
            "| Variant | Kernel Sum (ms) | BF16 GEMM | INT GEMM | Conv | Attention | Quant/Pack | Norm/RoPE | Elementwise | Copy/Mem | Other |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        print("\nOperator Breakdown (self CUDA kernel ms):")
        print(
            f"{'Variant':<22} {'Sum':>7} {'BF16':>7} {'INT':>7} {'Conv':>6} "
            f"{'Attn':>6} {'Quant':>6} {'Norm':>6} {'Elem':>6} {'Copy':>6} {'Other':>6}"
        )
        print("-" * 96)
        for p in profile_rows:
            c = p["categories_ms"]
            md_lines.append(
                f"| `{p['variant']}` | {p['total_cuda_kernel_ms']:.2f} | "
                f"{c['gemm_bf16']:.2f} | {c['gemm_int']:.2f} | {c['conv']:.2f} | "
                f"{c['attention']:.2f} | {c['quant_pack']:.2f} | {c['norm_rope']:.2f} | "
                f"{c['elementwise']:.2f} | {c['copy_mem']:.2f} | {c['other']:.2f} |"
            )
            print(
                f"{p['variant']:<22} {p['total_cuda_kernel_ms']:>7.2f} "
                f"{c['gemm_bf16']:>7.2f} {c['gemm_int']:>7.2f} {c['conv']:>6.2f} "
                f"{c['attention']:>6.2f} {c['quant_pack']:>6.2f} {c['norm_rope']:>6.2f} "
                f"{c['elementwise']:>6.2f} {c['copy_mem']:>6.2f} {c['other']:>6.2f}"
            )
        (out_dir / "profile_breakdown.md").write_text(
            "\n".join(md_lines) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
