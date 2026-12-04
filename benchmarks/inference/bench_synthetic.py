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
from typing import NamedTuple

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
    "pir2",
    "pir2_dit_hit",
    "dynamicvla",
)
COSMOS_FULL_MODELS = ("cosmos_robocasa", "cosmos_libero")
PSI0_MODELS = ("psi0", "psi0_sonic")
PIR2_MODELS = ("pir2", "pir2_dit_hit")
PROTOCOL_CHOICES = ("original", "lossless", "lossy")
LOSSLESS_LADDER_CHOICES = ("off", "progressive", "graph-first")


class LosslessTier(NamedTuple):
    """Single step in a cumulative lossless optimization ladder."""

    variant_id: str
    tier_label: str
    switches: tuple[str, ...]
    is_anchor: bool = False


PROFILE_CATEGORIES = (
    "gemm_bf16",
    "gemm_int",
    "gemm_fp8",
    "gemm_fp4",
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
            "_rmsnorm_fp_kernel",
            "_residual_rmsnorm_fp_kernel",
            "_layernorm_fp_kernel",
            "_norm_modulation_fp_kernel",
            "_residual_norm_modulation_fp_kernel",
            "_bhsd_fp_",
            "_silu_mul_fp_",
            "_prepare_fp_act_",
            "_bf16_to_fp8",
            "bf16_to_fp8",
            "bf16_amax",
            "finalize_scale",
            "pack_matrix_fp4",
            "pack_bf16_mxfp8",
            "silu_mul_pack_fp4",
            "swiglu_to_fp8",
            "swiglu_to_bf16_amax",
            "add_rms_norm_quant",
            "add_rms_norm_amax",
            "rms_norm_fp4_quant",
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
    if any(tok in low for tok in ("e2m1", "nvf4", "nvfp4", "fp4")):
        return "gemm_fp4"
    if any(tok in low for tok in ("e4m3", "mx_float8", "mxfp8", "mxf8f6f4", "fp8")):
        return "gemm_fp8"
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
            "nvjet",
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
            "layernorm",
            "rms_norm",
            "rmsnorm",
            "_rope",
            "rotary",
            "qk_norm",
            "qknorm",
            "_vae_norm",
            "reduce_kernel",
            "_qkv_rope",
            "_qkv_rmsnorm",
            "_joint_qkv",
        )
    ):
        return "norm_rope"
    if any(
        tok in low
        for tok in (
            "memcpy",
            "memset",
            "catarray",
            "copy_kernel",
            "_qkv_bhsd",
            "_kv_bhsd",
        )
    ):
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


def _install_transformers_compat_shims():
    """Backfill tiny transformers >=4.53 import symbols when running on 4.51.x."""
    import torch
    import transformers.utils as tf_utils

    if not hasattr(tf_utils, "auto_docstring"):

        def _auto_docstring(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]

            def _decorator(obj):
                return obj

            return _decorator

        tf_utils.auto_docstring = _auto_docstring

    if importlib.util.find_spec("transformers.masking_utils") is None:
        mod = ModuleType("transformers.masking_utils")
        mod.create_causal_mask = lambda *a, **kw: None
        sys.modules["transformers.masking_utils"] = mod

    if importlib.util.find_spec("transformers.modeling_layers") is None:
        mod = ModuleType("transformers.modeling_layers")

        class GradientCheckpointingLayer(torch.nn.Module):
            gradient_checkpointing = False

        mod.GradientCheckpointingLayer = GradientCheckpointingLayer
        sys.modules["transformers.modeling_layers"] = mod


def _install_lerobot_stubs_if_missing():
    """Allow importing owned PI05Pytorch / DynamicVLA on bare devices without lerobot."""
    _install_transformers_compat_shims()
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
        "lerobot.constants",
        "lerobot.utils",
        "lerobot.utils.utils",
        "lerobot.configs",
        "lerobot.configs.types",
        "lerobot.optim",
        "lerobot.optim.optimizers",
        "lerobot.optim.schedulers",
        "lerobot.policies",
        "lerobot.policies.pi05",
        "lerobot.policies.normalize",
        "lerobot.policies.utils",
    ):
        _register(pkg)

    _register(
        "lerobot.constants",
        {"ACTION": "action", "OBS_STATE": "observation.state"},
    )
    _register("lerobot.utils.utils", {"get_safe_dtype": lambda d, _dev: d})
    _register("lerobot.policies.utils", {"populate_queues": lambda *a, **kw: None})

    class _PreTrainedConfig:
        @classmethod
        def register_subclass(cls, _name):
            def _dec(sub):
                return sub

            return _dec

        def __post_init__(self):
            pass

    class _FeatureType(Enum):
        VISUAL = "VISUAL"
        STATE = "STATE"
        ACTION = "ACTION"

    class _NormalizationMode(Enum):
        IDENTITY = "IDENTITY"
        MEAN_STD = "MEAN_STD"

    _register("lerobot.utils.import_utils", {"_transformers_available": True})
    _register("lerobot.configs.policies", {"PreTrainedConfig": _PreTrainedConfig})
    _register(
        "lerobot.configs.types",
        {
            "FeatureType": _FeatureType,
            "NormalizationMode": _NormalizationMode,
            "PolicyFeature": SimpleNamespace,
        },
    )
    _register("lerobot.optim.optimizers", {"AdamWConfig": SimpleNamespace})
    _register(
        "lerobot.optim.schedulers",
        {"CosineDecayWithWarmupSchedulerConfig": SimpleNamespace},
    )
    _register("lerobot.policies.pi05.configuration_pi05", {"PI05Config": object})
    _register(
        "lerobot.policies.normalize",
        {"Normalize": torch.nn.Identity, "Unnormalize": torch.nn.Identity},
    )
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


def _cumulative_tiers(
    step_defs: tuple[tuple[str, str, tuple[str, ...]], ...],
    *,
    full_switches: tuple[str, ...],
) -> tuple[LosslessTier, ...]:
    """Expand incremental switch groups into cumulative LosslessTier records."""
    tiers: list[LosslessTier] = []
    accumulated: list[str] = []
    seen: set[str] = set()
    for variant_id, tier_label, additions in step_defs:
        for sw in additions:
            if sw not in seen:
                seen.add(sw)
                accumulated.append(sw)
        tiers.append(
            LosslessTier(
                variant_id=variant_id,
                tier_label=tier_label,
                switches=tuple(accumulated),
                is_anchor=False,
            )
        )
    tiers.append(
        LosslessTier(
            variant_id="lossless-bf16",
            tier_label="bf16 (lossless)",
            switches=full_switches,
            is_anchor=True,
        )
    )
    return tuple(tiers)


def build_lossless_ladder(
    model_name: str,
    *,
    mode: str = "off",
    full_switches: tuple[str, ...],
) -> tuple[LosslessTier, ...]:
    """Build cumulative lossless optimization tiers ending at full `lossless-bf16`.

    Modes:
    - `off`: single full `lossless-bf16` anchor (default, backwards-compatible).
    - `progressive`: engineering progression placing `cuda_graph` last.
    - `graph-first`: attribution-first ordering placing `cuda_graph` (plus any
      required capture prerequisite such as `condition_cache` / `flow_loop`)
      first so subsequent tiers isolate pure GPU compute/memory savings.
    """
    if mode not in LOSSLESS_LADDER_CHOICES:
        raise ValueError(
            f"Unsupported lossless_ladder {mode!r}; expected one of {LOSSLESS_LADDER_CHOICES}"
        )
    if mode == "off" or model_name == "dynamicvla":
        return (
            LosslessTier(
                variant_id="lossless-bf16",
                tier_label="bf16 (lossless)",
                switches=full_switches,
                is_anchor=True,
            ),
        )

    if model_name in PSI0_MODELS:
        steps = (
            (
                ("lossless-L1", "L1: +condition_cache", ("condition_cache",)),
                ("lossless-L2", "L2: +projection_fusion", ("projection_fusion",)),
                ("lossless-L3", "L3: +rope", ("rope",)),
                (
                    "lossless-L4",
                    "L4: +modulation+residual",
                    ("modulation", "gated_residual"),
                ),
            )
            if mode == "progressive"
            else (
                (
                    "lossless-B1",
                    "B1: cache+cuda_graph",
                    ("condition_cache", "cuda_graph"),
                ),
                ("lossless-B2", "B2: +projection_fusion", ("projection_fusion",)),
                ("lossless-B3", "B3: +rope", ("rope",)),
            )
        )
        return _cumulative_tiers(steps, full_switches=full_switches)

    if model_name == "pi05":
        steps = (
            (
                (
                    "lossless-L1",
                    "L1: +flow_loop+mask_cache",
                    ("flow_loop", "mask_cache"),
                ),
                ("lossless-L2", "L2: +rope+norm", ("rope", "norm")),
                (
                    "lossless-L3",
                    "L3: +residual+gelu_mul",
                    ("gated_residual", "gelu_mul"),
                ),
            )
            if mode == "progressive"
            else (
                (
                    "lossless-B1",
                    "B1: loop+mask+cuda_graph",
                    ("flow_loop", "mask_cache", "cuda_graph"),
                ),
                ("lossless-B2", "B2: +rope+norm", ("rope", "norm")),
            )
        )
        return _cumulative_tiers(steps, full_switches=full_switches)

    if model_name in COSMOS_FULL_MODELS:
        steps = (
            (
                (
                    "lossless-L1",
                    "L1: +prefix+adaln_batch",
                    ("vae_exact_prefix", "adaln_batch"),
                ),
                (
                    "lossless-L2",
                    "L2: +vae_layout",
                    ("vae_channels_last", "vae_spatial_padding"),
                ),
                (
                    "lossless-L3",
                    "L3: +triton_fusions",
                    (
                        "vae_norm_fusion",
                        "vae_silu_fusion",
                        "qk_norm_rope",
                        "modulation",
                        "gated_residual",
                    ),
                ),
                ("lossless-L4", "L4: +vae_cuda_graph", ("vae_cuda_graph",)),
            )
            if mode == "progressive"
            else (
                (
                    "lossless-B1",
                    "B1: prefix+cuda_graph",
                    ("vae_exact_prefix", "vae_cuda_graph", "cuda_graph"),
                ),
                (
                    "lossless-B2",
                    "B2: +adaln+vae_layout",
                    ("adaln_batch", "vae_channels_last", "vae_spatial_padding"),
                ),
                (
                    "lossless-B3",
                    "B3: +norm+rope",
                    ("vae_norm_fusion", "vae_silu_fusion", "qk_norm_rope"),
                ),
            )
        )
        return _cumulative_tiers(steps, full_switches=full_switches)

    # Cosmos DiT-only models
    steps = (
        (
            ("lossless-L1", "L1: +adaln_batch", ("adaln_batch",)),
            ("lossless-L2", "L2: +qk_norm_rope", ("qk_norm_rope",)),
            (
                "lossless-L3",
                "L3: +modulation+residual",
                ("modulation", "gated_residual"),
            ),
        )
        if mode == "progressive"
        else (
            ("lossless-B1", "B1: cuda_graph", ("cuda_graph",)),
            ("lossless-B2", "B2: +adaln_batch", ("adaln_batch",)),
            ("lossless-B3", "B3: +qk_norm_rope", ("qk_norm_rope",)),
        )
    )
    return _cumulative_tiers(steps, full_switches=full_switches)


def build_variant_plan(
    model_name: str,
    *,
    protocols: tuple[str, ...],
    bits: tuple[int, ...],
    tactics: tuple[int, ...],
    tiers: tuple[int, ...],
    precisions: tuple[str, ...] | None = None,
    lossless_ladder: str = "off",
) -> list[dict]:
    """Build ordered (protocol, id, tier_label, OptimizationConfig | None) plan."""
    is_pi05 = model_name == "pi05"
    is_psi0 = model_name in PSI0_MODELS
    is_pir2 = model_name in PIR2_MODELS
    is_dynamicvla = model_name == "dynamicvla"
    is_cosmos_full = model_name in COSMOS_FULL_MODELS
    if precisions is None:
        selected_precisions = tuple(
            p for b, p in ((8, "int8"), (4, "int4")) if b in bits
        )
    else:
        selected_precisions = tuple(precisions)
    if is_dynamicvla:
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
            for tier in build_lossless_ladder(
                model_name, mode=lossless_ladder, full_switches=("cuda_graph",)
            ):
                plan.append(
                    {
                        "protocol": "lossless",
                        "id": tier.variant_id,
                        "tier_label": tier.tier_label,
                        "is_lossless_anchor": tier.is_anchor,
                        "config": OptimizationConfig(
                            switches=tier.switches,
                            precision="bf16",
                            scopes=("text", "expert"),
                        ),
                    }
                )
        if "lossy" in protocols:
            dyn_tiers: list[tuple[str, str, tuple[str, ...]]] = []
            for prec in ("int8", "int4", "fp8", "fp4"):
                if prec in selected_precisions:
                    dyn_tiers.append((f"{prec}-text", prec, ("text",)))
                    dyn_tiers.append((f"{prec}-text+expert", prec, ("text", "expert")))
            for label, prec, scopes in dyn_tiers:
                is_int = prec.startswith("int")
                run_tactics = tactics if is_int else (0,)
                for tactic in run_tactics:
                    suffix = f"-t{tactic}" if len(run_tactics) > 1 else ""
                    plan.append(
                        {
                            "protocol": "lossy",
                            "id": f"lossy-{label}{suffix}",
                            "tier_label": (f"{label} (t{tactic})" if is_int else label),
                            "config": OptimizationConfig(
                                switches=("cuda_graph",),
                                precision=prec,
                                scopes=scopes,
                                tactic=tactic,
                            ),
                        }
                    )
        return plan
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
        lossy_int_extra = (
            "rmsnorm_quant",
            "shared_quant",
            "activation_quant_fusion",
            "integer_pack_reuse",
        )
        lossy_fp_extra = (
            "projection_fusion",
            "rmsnorm_quant",
            "shared_quant",
            "activation_quant_fusion",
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
        lossy_int_extra = (
            "rmsnorm_quant",
            "modulation_quant",
            "activation_quant_fusion",
            "integer_pack_reuse",
            "integer_biasless",
        )
        lossy_fp_extra = (
            "rmsnorm_quant",
            "modulation_quant",
            "activation_quant_fusion",
        )
        default_scopes = ("vision", "text", "dit")
    elif is_pir2:
        lossless_sw = (
            "projection_fusion",
            "condition_cache",
            "modulation",
            "rope",
            "cuda_graph",
        )
        lossy_int_extra = (
            "rmsnorm_quant",
            "modulation_quant",
            "activation_quant_fusion",
            "integer_pack_reuse",
            "integer_biasless",
        )
        lossy_fp_extra = (
            "rmsnorm_quant",
            "modulation_quant",
            "activation_quant_fusion",
        )
        default_scopes = (
            ("dit",) if model_name == "pir2_dit_hit" else ("vision", "text", "dit")
        )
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
        lossy_int_extra = (
            "modulation_quant",
            "shared_quant",
            "activation_quant_fusion",
            "integer_pack_reuse",
        )
        lossy_fp_extra = (
            "modulation_quant",
            "norm_modulation_quant",
            "residual_norm_modulation_quant",
            "shared_quant",
            "activation_quant_fusion",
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
        for tier in build_lossless_ladder(
            model_name, mode=lossless_ladder, full_switches=lossless_sw
        ):
            plan.append(
                {
                    "protocol": "lossless",
                    "id": tier.variant_id,
                    "tier_label": tier.tier_label,
                    "is_lossless_anchor": tier.is_anchor,
                    "config": OptimizationConfig(
                        switches=tier.switches,
                        precision="bf16",
                        scopes=default_scopes,
                    ),
                }
            )
    if "lossy" in protocols:
        if is_pi05:
            pi05_tiers: list[tuple[str, str, tuple[str, ...]]] = []
            if "int8" in selected_precisions:
                pi05_tiers.append(("int8-text", "int8", ("text",)))
                pi05_tiers.append(("int8-text+expert", "int8", ("text", "expert")))
            if "int4" in selected_precisions:
                pi05_tiers.append(("int4-text", "int4", ("text",)))
            if "fp8" in selected_precisions:
                pi05_tiers.append(("fp8-text", "fp8", ("text",)))
                pi05_tiers.append(("fp8-text+expert", "fp8", ("text", "expert")))
            if "fp4" in selected_precisions:
                pi05_tiers.append(("fp4-text", "fp4", ("text",)))
                pi05_tiers.append(("fp4-text+expert", "fp4", ("text", "expert")))
            for label, prec, scopes in pi05_tiers:
                is_int = prec.startswith("int")
                extra = lossy_int_extra if is_int else lossy_fp_extra
                run_tactics = tactics if is_int else (0,)
                for tactic in run_tactics:
                    suffix = f"-t{tactic}" if len(run_tactics) > 1 else ""
                    plan.append(
                        {
                            "protocol": "lossy",
                            "id": f"lossy-{label}{suffix}",
                            "tier_label": (f"{label} (t{tactic})" if is_int else label),
                            "config": OptimizationConfig(
                                switches=(*lossless_sw, *extra),
                                precision=prec,
                                scopes=scopes,
                                tactic=tactic,
                            ),
                        }
                    )
        elif is_psi0:
            psi0_tiers: list[tuple[str, str, tuple[str, ...]]] = []
            for prec in ("int8", "int4", "fp8", "fp4"):
                if prec in selected_precisions:
                    psi0_tiers.append((f"{prec}-vlm", prec, ("vision", "text")))
                    psi0_tiers.append(
                        (f"{prec}-vlm+obs", prec, ("vision", "text", "dit_obs"))
                    )
                    psi0_tiers.append((f"{prec}-all", prec, ("vision", "text", "dit")))
            for label, prec, scopes in psi0_tiers:
                is_int = prec.startswith("int")
                extra = lossy_int_extra if is_int else lossy_fp_extra
                run_tactics = tactics if is_int else (0,)
                for tactic in run_tactics:
                    suffix = f"-t{tactic}" if len(run_tactics) > 1 else ""
                    plan.append(
                        {
                            "protocol": "lossy",
                            "id": f"lossy-{label}{suffix}",
                            "tier_label": (f"{label} (t{tactic})" if is_int else label),
                            "config": OptimizationConfig(
                                switches=(*lossless_sw, *extra),
                                precision=prec,
                                scopes=scopes,
                                tactic=tactic,
                            ),
                        }
                    )
        elif is_pir2:
            pir2_tiers: list[tuple[str, str, tuple[str, ...]]] = []
            for prec in ("int8", "int4", "fp8", "fp4"):
                if prec in selected_precisions:
                    if model_name == "pir2_dit_hit":
                        pir2_tiers.append((f"{prec}-dit", prec, ("dit",)))
                    else:
                        pir2_tiers.append((f"{prec}-vlm", prec, ("vision", "text")))
                        pir2_tiers.append((f"{prec}-dit", prec, ("dit",)))
                        pir2_tiers.append(
                            (f"{prec}-all", prec, ("vision", "text", "dit"))
                        )
            for label, prec, scopes in pir2_tiers:
                is_int = prec.startswith("int")
                extra = lossy_int_extra if is_int else lossy_fp_extra
                run_tactics = tactics if is_int else (0,)
                for tactic in run_tactics:
                    suffix = f"-t{tactic}" if len(run_tactics) > 1 else ""
                    plan.append(
                        {
                            "protocol": "lossy",
                            "id": f"lossy-{label}{suffix}",
                            "tier_label": (f"{label} (t{tactic})" if is_int else label),
                            "config": OptimizationConfig(
                                switches=(*lossless_sw, *extra),
                                precision=prec,
                                scopes=scopes,
                                tactic=tactic,
                            ),
                        }
                    )
        else:
            has_int = any(p in selected_precisions for p in ("int8", "int4"))
            if has_int:
                for tactic in tactics:
                    suffix = f"-t{tactic}" if len(tactics) > 1 else ""
                    if "int8" in selected_precisions:
                        plan.append(
                            {
                                "protocol": "lossy",
                                "id": f"lossy-int8{suffix}",
                                "tier_label": f"W8A8 all (t{tactic})",
                                "config": OptimizationConfig(
                                    switches=(*lossless_sw, *lossy_int_extra),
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
                                        switches=(*lossless_sw, *lossy_int_extra),
                                        precision="int8",
                                        scopes=("dit",),
                                        tactic=tactic,
                                        quant_tier=tier,
                                    ),
                                }
                            )
                    if "int4" in selected_precisions:
                        plan.append(
                            {
                                "protocol": "lossy",
                                "id": f"lossy-int4{suffix}",
                                "tier_label": f"W4A4 all (t{tactic})",
                                "config": OptimizationConfig(
                                    switches=(*lossless_sw, *lossy_int_extra),
                                    precision="int4",
                                    scopes=("dit",),
                                    tactic=tactic,
                                ),
                            }
                        )
            for prec, label in (("fp8", "FP8 E4M3 all"), ("fp4", "NVFP4 W4A4 all")):
                if prec in selected_precisions:
                    plan.append(
                        {
                            "protocol": "lossy",
                            "id": f"lossy-{prec}",
                            "tier_label": label,
                            "config": OptimizationConfig(
                                switches=(*lossless_sw, *lossy_fp_extra),
                                precision=prec,
                                scopes=("dit",),
                                tactic=0,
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


def _build_pir2(model_name: str, *, steps: int, device: str):
    """Build standalone piR2 (GR00T-N1.7-LIBERO: Qwen3-VL 24V+16L + 4L VLSA + 32L DiT)."""
    import torch

    from robotics_bench.models.pir2.modeling_pir2 import PiR2Config, PiR2Model
    from robotics_bench.optimizations.pir2 import optimize_pir2

    cfg = PiR2Config.libero_spatial()
    cfg.num_substeps = steps
    torch.manual_seed(0)
    model = PiR2Model(cfg).eval().to(device=device, dtype=torch.bfloat16)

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
    image_mask = torch.zeros(1, cfg.text_seq_len, device=device, dtype=torch.bool)
    image_mask[0, visual_idx] = True
    state = torch.randn(1, 1, cfg.max_state_dim, device=device, dtype=torch.bfloat16)
    emb_id = torch.tensor([0], device=device, dtype=torch.long)
    buf = torch.randn(
        1, cfg.action_horizon, cfg.max_action_dim, device=device, dtype=torch.bfloat16
    )
    buf_t = torch.zeros(1, cfg.action_horizon, device=device, dtype=torch.bfloat16)
    noise = torch.randn(
        1, cfg.slide_steps, cfg.max_action_dim, device=device, dtype=torch.bfloat16
    )
    cached_vl = None
    if model_name == "pir2_dit_hit":
        with torch.inference_mode():
            cached_vl = model.encode_vlm(pixel_values, input_ids, visual_idx).detach()

    def call(stage_events=None):
        with torch.inference_mode():
            return model.predict_action(
                pixel_values,
                input_ids,
                visual_idx,
                image_mask,
                state,
                emb_id,
                buf,
                buf_t,
                noise,
                cached_vl_raw=cached_vl,
                stage_events=stage_events,
            )

    meta = {
        "architecture": (
            "piR2 GR00T-N1.7-LIBERO "
            + (
                "(1-step Streaming DiT Cache-HIT)"
                if model_name == "pir2_dit_hit"
                else "(Qwen3-VL 24V+16L + 4L VLSA + 32L AlternateVLDiT, 1-step Streaming)"
            )
        ),
        "steps": steps,
        "action_horizon": cfg.action_horizon,
        "vision_patches": cfg.num_vision_patches,
        "visual_tokens": cfg.num_visual_tokens,
        "text_seq_len": cfg.text_seq_len,
        "block_linears": model.block_linear_counts(),
        "has_stage_events": True,
        "scope": "dit_cache_hit"
        if model_name == "pir2_dit_hit"
        else "full_policy_model",
    }
    return call, lambda opt_cfg: optimize_pir2(model, opt_cfg), meta


def _build_dynamicvla(*, steps: int, device: str):
    """Build repository-owned DynamicVLA (FastVLM-0.5B Qwen2 + 16L Action Expert) zero-download."""
    import torch
    import transformers
    from transformers import Qwen2Config

    _install_lerobot_stubs_if_missing()
    from robotics_bench.models.dynamicvla.configuration_dynamicvla import (
        DynamicVLAConfig,
    )
    from robotics_bench.models.dynamicvla.modeling_dynamicvla import (
        VLAFlowMatching,
    )
    from robotics_bench.optimizations.dynamicvla import optimize_dynamicvla

    qwen_cfg = Qwen2Config(
        vocab_size=151936,
        hidden_size=896,
        intermediate_size=4864,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
    )
    dummy_tok = SimpleNamespace(pad_token=0, eos_token=0)
    orig_auto_cfg = transformers.AutoConfig.from_pretrained
    orig_auto_tok = transformers.AutoTokenizer.from_pretrained
    try:
        transformers.AutoConfig.from_pretrained = staticmethod(
            lambda *a, **kw: qwen_cfg
        )
        transformers.AutoTokenizer.from_pretrained = staticmethod(
            lambda *a, **kw: dummy_tok
        )
        cfg = DynamicVLAConfig(
            vlm_model_name="Qwen/Qwen2.5-0.5B-Instruct",
            num_vlm_layers=16,
            num_expert_layers=-1,
            expert_width_multiplier=0.75,
            chunk_size=50,
            n_action_steps=50,
            num_steps=steps,
            max_state_dim=32,
            max_action_dim=32,
            resize_imgs_with_padding=(512, 512),
            temporal_fusion="conv",
            attention_mode="cross_attn",
            self_attn_every_n_layers=2,
            fastvlm_inference_mode=True,
        )
        torch.manual_seed(0)
        model = VLAFlowMatching(cfg).eval().to(device=device)
        model.vlm_with_expert.to(dtype=torch.bfloat16)
        model.state_proj.to(dtype=torch.bfloat16)
        if hasattr(model, "mults_proj"):
            model.mults_proj.to(dtype=torch.bfloat16)
    finally:
        transformers.AutoConfig.from_pretrained = orig_auto_cfg
        transformers.AutoTokenizer.from_pretrained = orig_auto_tok

    images = [torch.randn(1, 3, 512, 512, device=device, dtype=torch.bfloat16)]
    img_masks = [torch.ones(1, dtype=torch.bool, device=device)]
    lang_tokens = torch.randint(0, 1000, (1, 48), dtype=torch.long, device=device)
    lang_masks = torch.ones(1, 48, dtype=torch.bool, device=device)
    state = torch.randn(1, 32, device=device, dtype=torch.bfloat16)
    noise = torch.randn(1, 50, 32, device=device, dtype=torch.float32)

    def call():
        with torch.inference_mode():
            return model.sample_actions(
                images, img_masks, lang_tokens, lang_masks, state, noise=noise.clone()
            )

    def apply_opt(opt_cfg):
        return optimize_dynamicvla(
            model,
            precision=opt_cfg.precision,
            scopes=opt_cfg.scopes,
            tactic=opt_cfg.tactic,
            shared_quant=True,
            group_siblings=False,
            biasless_epilogue=True,
            fuse_norm_quant=True,
            fuse_act_quant=True,
            pack_reuse=True,
            cuda_graph="cuda_graph" in opt_cfg.enabled,
        )

    meta = {
        "architecture": "DynamicVLA-FastVLM0.5B-16L-Expert",
        "steps": steps,
        "image_shape": [1, 3, 512, 512],
        "lang_tokens": 48,
        "chunk_size": 50,
        "scope": "full_policy_model",
    }
    return call, apply_opt, meta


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
    p.add_argument(
        "--lossless-ladder",
        choices=LOSSLESS_LADDER_CHOICES,
        default="off",
        help=(
            "Expand lossless protocol into cumulative tiers ending at lossless-bf16: "
            "off (single full anchor), progressive (cuda_graph last), or "
            "graph-first (cuda_graph first to isolate pure GPU savings)"
        ),
    )
    p.add_argument("--bits", type=int, choices=(4, 8), nargs="+", default=[8, 4])
    p.add_argument(
        "--precisions",
        choices=("auto", "int8", "int4", "fp8", "fp4"),
        nargs="+",
        default=None,
        help="Explicit low-precision backends (e.g. fp8 fp4 on Blackwell/Thor, or auto)",
    )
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
    steps = args.steps or (
        1
        if args.model in PIR2_MODELS
        else (10 if args.model in ("pi05", "dynamicvla", *PSI0_MODELS) else 5)
    )

    if args.model == "pi05":
        call, apply_opt, model_meta = _build_pi05(steps=steps, device=device)
    elif args.model == "dynamicvla":
        call, apply_opt, model_meta = _build_dynamicvla(steps=steps, device=device)
    elif args.model in PSI0_MODELS:
        call, apply_opt, model_meta = _build_psi0(
            args.model, steps=steps, device=device
        )
    elif args.model in PIR2_MODELS:
        call, apply_opt, model_meta = _build_pir2(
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

    precisions = None
    if args.precisions is not None:
        if "auto" in args.precisions:
            cc_major, _ = torch.cuda.get_device_capability(0)
            precisions = ("fp8", "fp4") if cc_major >= 10 else ("int8", "int4")
        else:
            precisions = tuple(args.precisions)

    plan = build_variant_plan(
        args.model,
        protocols=tuple(args.protocols),
        bits=tuple(args.bits),
        tactics=tuple(args.tactics),
        tiers=tuple(args.tiers),
        precisions=precisions,
        lossless_ladder=args.lossless_ladder,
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
        elif item["protocol"] == "lossless" and item.get("is_lossless_anchor", True):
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
                    if opt_cfg is None or not opt_cfg.precision.startswith("int")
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
        "lossless_ladder": args.lossless_ladder,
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
            "| Variant | Kernel Sum (ms) | BF16 GEMM | INT GEMM | FP8 GEMM | FP4 GEMM | Conv | Attention | Quant/Pack | Norm/RoPE | Elementwise | Copy/Mem | Other |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        print("\nOperator Breakdown (self CUDA kernel ms):")
        print(
            f"{'Variant':<22} {'Sum':>7} {'BF16':>7} {'INT':>6} {'FP8':>6} {'FP4':>6} "
            f"{'Conv':>6} {'Attn':>6} {'Quant':>6} {'Norm':>6} {'Elem':>6} {'Copy':>6} {'Other':>6}"
        )
        print("-" * 110)
        for p in profile_rows:
            c = p["categories_ms"]
            md_lines.append(
                f"| `{p['variant']}` | {p['total_cuda_kernel_ms']:.2f} | "
                f"{c['gemm_bf16']:.2f} | {c['gemm_int']:.2f} | {c['gemm_fp8']:.2f} | {c['gemm_fp4']:.2f} | "
                f"{c['conv']:.2f} | {c['attention']:.2f} | {c['quant_pack']:.2f} | {c['norm_rope']:.2f} | "
                f"{c['elementwise']:.2f} | {c['copy_mem']:.2f} | {c['other']:.2f} |"
            )
            print(
                f"{p['variant']:<22} {p['total_cuda_kernel_ms']:>7.2f} "
                f"{c['gemm_bf16']:>7.2f} {c['gemm_int']:>6.2f} {c['gemm_fp8']:>6.2f} {c['gemm_fp4']:>6.2f} "
                f"{c['conv']:>6.2f} {c['attention']:>6.2f} {c['quant_pack']:>6.2f} {c['norm_rope']:>6.2f} "
                f"{c['elementwise']:>6.2f} {c['copy_mem']:>6.2f} {c['other']:>6.2f}"
            )
        (out_dir / "profile_breakdown.md").write_text(
            "\n".join(md_lines) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
