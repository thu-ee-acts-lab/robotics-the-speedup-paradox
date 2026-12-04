"""CPU-only optimization settings and direct measured comparisons."""

from dataclasses import dataclass
import math
import re
from statistics import median
from robotics_kernels.ampere_ada.tactics import TACTIC_IDS
from robotics_kernels.ampere_ada.convolution import TACTICS as CONVOLUTION_TACTICS

ATTENTION_SWITCHES = {
    "attention_sdpa_flash": "sdpa_flash",
    "attention_sdpa_efficient": "sdpa_efficient",
    "attention_sdpa_math": "sdpa_math",
    "attention_flash_attn": "flash_attn",
}
CONVOLUTION_SWITCHES = {
    **{f"conv_cutlass_{tactic}": tactic for tactic in CONVOLUTION_TACTICS},
    **{f"conv_cutlass_c96_{tactic}": tactic for tactic in CONVOLUTION_TACTICS},
    "conv_cutlass_c96": 0,
}
COSMOS_HOTSPOT_SWITCHES = (
    *ATTENTION_SWITCHES,
    *CONVOLUTION_SWITCHES,
    "vae_norm_fusion",
    "vae_silu_fusion",
    "vae_spatial_padding",
    "vae_condition_prefix",
    "vae_exact_prefix",
    "vae_channels_last",
    "vae_cuda_graph",
    "cross_kv_cache",
    "fast_preprocess",
    "adaln_batch",
    "qk_norm_rope",
)

PRECISIONS = ("bf16", "int8", "int4", "fp8", "fp4")
SCOPES = ("text", "expert", "vision", "projector", "dit", "dit_obs")

LOW_PRECISION_SWITCHES = {
    "residual_norm_modulation_quant",
    "norm_modulation_quant",
    "modulation_quant",
    "rmsnorm_quant",
    "shared_quant",
    "activation_quant_fusion",
}
INTEGER_ONLY_SWITCHES = {
    "integer_grouped",
    "integer_pack_reuse",
    "integer_qkv",
    "integer_gate_up",
    "integer_group_views",
    "integer_biasless",
}
PRECISION_SWITCHES = LOW_PRECISION_SWITCHES | INTEGER_ONLY_SWITCHES

SWITCHES = (
    *COSMOS_HOTSPOT_SWITCHES,
    "residual_norm_modulation_quant",
    "norm_modulation_quant",
    "modulation_quant",
    "rmsnorm_quant",
    "flow_loop",
    "mask_cache",
    "condition_cache",
    "condition_projection_cache",
    "empty_image_cache",
    "rope",
    "gated_residual",
    "gelu_mul",
    "norm",
    "projection_fusion",
    "cuda_graph",
    "shared_quant",
    "modulation",
    "activation_quant_fusion",
    "integer_grouped",
    "integer_pack_reuse",
    "integer_qkv",
    "integer_gate_up",
    "integer_group_views",
    "integer_biasless",
)

COSMOS_SWITCHES = (
    *COSMOS_HOTSPOT_SWITCHES,
    "modulation",
    "modulation_quant",
    "norm_modulation_quant",
    "residual_norm_modulation_quant",
    "gated_residual",
    "cuda_graph",
    "shared_quant",
    "activation_quant_fusion",
    "integer_grouped",
    "integer_pack_reuse",
    "integer_qkv",
    "integer_group_views",
    "integer_biasless",
)

PI05_SWITCHES = tuple(
    s
    for s in SWITCHES
    if s
    not in {
        "modulation",
        "modulation_quant",
        "norm_modulation_quant",
        "residual_norm_modulation_quant",
        *COSMOS_HOTSPOT_SWITCHES,
    }
)

PSI0_SWITCHES = (
    "projection_fusion",
    "condition_cache",
    "modulation",
    "gated_residual",
    "rope",
    "cuda_graph",
    "rmsnorm_quant",
    "modulation_quant",
    "shared_quant",
    "activation_quant_fusion",
    "integer_pack_reuse",
    "integer_biasless",
)

PIR2_SWITCHES = (
    "projection_fusion",
    "condition_cache",
    "modulation",
    "rope",
    "cuda_graph",
    "rmsnorm_quant",
    "modulation_quant",
    "shared_quant",
    "activation_quant_fusion",
    "integer_pack_reuse",
    "integer_biasless",
)

MODEL_SWITCHES = {
    "pi05": PI05_SWITCHES,
    "cosmos": COSMOS_SWITCHES,
    "psi0": PSI0_SWITCHES,
    "pir2": PIR2_SWITCHES,
}

PRESETS = {
    "cosmos-bf16": ("modulation", "gated_residual", "cuda_graph"),
    "cosmos-int": (
        "modulation",
        "gated_residual",
        "cuda_graph",
        "shared_quant",
        "activation_quant_fusion",
        "integer_pack_reuse",
    ),
    "pi05-bf16": (
        "flow_loop",
        "mask_cache",
        "rope",
        "gated_residual",
        "gelu_mul",
        "norm",
        "cuda_graph",
    ),
    "pir2-bf16": (
        "projection_fusion",
        "condition_cache",
        "modulation",
        "rope",
        "cuda_graph",
    ),
}


def expand_switches(switches=(), preset=None):
    merged = list(PRESETS[preset]) if preset else []
    for name in switches:
        if name not in merged:
            merged.append(name)
    return tuple(merged)


@dataclass(frozen=True)
class OptimizationConfig:
    switches: tuple[str, ...] = ()
    precision: str = "bf16"
    scopes: tuple[str, ...] = ("text",)
    tactic: int = 0
    quant_tier: int | None = None

    def __post_init__(self):
        if not isinstance(self.switches, tuple):
            raise ValueError("switches must be a tuple of names")
        if any(not isinstance(s, str) or s not in SWITCHES for s in self.switches):
            raise ValueError("Unknown optimization switch")
        if len(set(self.switches)) != len(self.switches):
            raise ValueError("Duplicate optimization switch")
        if "residual_norm_modulation_quant" in self.switches and not {
            "norm_modulation_quant",
            "gated_residual",
        } <= set(self.switches):
            raise ValueError(
                "residual_norm_modulation_quant requires norm_modulation_quant and gated_residual"
            )
        if "norm_modulation_quant" in self.switches and (
            not {"modulation", "modulation_quant"} <= set(self.switches)
            or self.precision not in ("int4", "int8", "fp4", "fp8")
            or self.scopes != ("dit",)
        ):
            raise ValueError(
                "norm_modulation_quant requires modulation, modulation_quant, "
                "a low-precision backend (INT4/INT8/FP4/FP8) and the Cosmos dit scope"
            )
        if len(set(self.switches) & ATTENTION_SWITCHES.keys()) > 1:
            raise ValueError("Choose one attention backend per configuration")
        if len(set(self.switches) & CONVOLUTION_SWITCHES.keys()) > 1:
            raise ValueError("Choose one convolution tactic per configuration")
        if (
            "vae_silu_fusion" in self.switches
            and "vae_norm_fusion" not in self.switches
        ):
            raise ValueError("vae_silu_fusion requires vae_norm_fusion")
        if (
            "vae_exact_prefix" in self.switches
            and "vae_condition_prefix" in self.switches
        ):
            raise ValueError(
                "vae_exact_prefix and vae_condition_prefix are mutually exclusive"
            )
        if (
            "vae_cuda_graph" in self.switches
            and "vae_exact_prefix" not in self.switches
        ):
            raise ValueError("vae_cuda_graph requires vae_exact_prefix")
        if not self.scopes or any(s not in SCOPES for s in self.scopes):
            raise ValueError("Unknown quantization scope")
        if type(self.tactic) is not int or self.tactic not in TACTIC_IDS:
            raise ValueError("Unknown integer tactic")
        if self.precision not in PRECISIONS:
            raise ValueError("Unknown precision")
        if "condition_projection_cache" in self.enabled and not {
            "condition_cache",
            "flow_loop",
        } <= set(self.enabled):
            raise ValueError(
                "condition_projection_cache requires condition_cache and flow_loop"
            )
        if "integer_group_views" in self.enabled and not set(self.enabled) & {
            "integer_grouped",
            "integer_qkv",
            "integer_gate_up",
        }:
            raise ValueError(
                "integer_group_views requires an integer projection grouping switch"
            )
        if self.quant_tier is not None and (
            type(self.quant_tier) is not int
            or not 0 <= self.quant_tier <= 10
            or self.precision != "int8"
            or self.scopes != ("dit",)
        ):
            raise ValueError(
                "Progressive tiers require INT8 base precision and the Cosmos dit scope"
            )

    @property
    def precision_label(self):
        return f"w4-t{self.quant_tier}" if self.quant_tier else self.precision

    @property
    def enabled(self):
        return self.switches

    def validate_for_model(self, model="pi05"):
        if model not in MODEL_SWITCHES:
            raise ValueError(f"Unknown optimization model: {model}")
        if (
            set(self.enabled) & INTEGER_ONLY_SWITCHES
        ) and not self.precision.startswith("int"):
            raise ValueError("Integer-only switches require int8 or int4 precision")
        if (set(self.enabled) & LOW_PRECISION_SWITCHES) and self.precision == "bf16":
            raise ValueError(
                "Low-precision preparation switches require int8, int4, fp8, or fp4 precision"
            )
        if set(self.enabled) - set(MODEL_SWITCHES[model]):
            raise ValueError(f"Unsupported {model} optimization switch")
        if (
            model == "pi05"
            and "condition_cache" in self.enabled
            and "flow_loop" not in self.enabled
        ):
            raise ValueError("condition_cache requires flow_loop")
        if "empty_image_cache" in self.enabled and "cuda_graph" not in self.enabled:
            raise ValueError("empty_image_cache requires cuda_graph")
        if (
            model == "pi05"
            and "cuda_graph" in self.enabled
            and "flow_loop" not in self.enabled
        ):
            raise ValueError("PI0.5 cuda_graph requires flow_loop")
        if model == "cosmos" and self.scopes != ("dit",):
            raise ValueError("Cosmos quantization scope must be dit")
        if model == "pi05" and "dit" in self.scopes:
            raise ValueError("PI0.5 does not support the dit quantization scope")
        return self

    def to_dict(self):
        data = {
            "switches": list(self.enabled),
            "precision": self.precision,
            "scopes": list(self.scopes),
            "tactic": self.tactic,
        }
        if self.quant_tier is not None:
            data["quant_tier"] = self.quant_tier
        return data


def _samples(values):
    values = list(values)
    if not values or any(
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not math.isfinite(v)
        or v <= 0
        for v in values
    ):
        raise ValueError("Timing samples must be nonempty finite positive numbers")
    return values


def measurement_configurations(config, variants=None, *, allow_shared_variants=False):
    """Build an explicit common-anchor cohort before loading the model."""
    rows = [("original", OptimizationConfig())]
    shared = tuple(s for s in config.enabled if s not in PRECISION_SWITCHES)
    if variants is not None or config.precision != "bf16":
        rows.append(
            (
                "optimized-bf16",
                OptimizationConfig(shared, "bf16", config.scopes, config.tactic),
            )
        )
    if variants is None:
        return rows + [("candidate", config)]
    if not isinstance(variants, list) or not variants:
        raise ValueError("Variants must be a nonempty list")
    used = {name for name, _ in rows}
    shared_references = {frozenset(shared)}
    allowed = {"id", "switches", "precision", "scopes", "tactic", "quant_tier"}
    for data in variants:
        if not isinstance(data, dict) or set(data) - allowed:
            raise ValueError("Unknown variant fields")
        name = data.get("id")
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name)
            or name in used
            or name.startswith("optimized-bf16-")
        ):
            raise ValueError(
                "Variant IDs must be unique, safe filenames and not reference IDs"
            )
        current = OptimizationConfig(
            tuple(data.get("switches", config.enabled)),
            data.get("precision", config.precision),
            tuple(data.get("scopes", config.scopes)),
            data.get("tactic", config.tactic),
            data.get("quant_tier", config.quant_tier),
        )
        current_shared = tuple(
            s for s in current.enabled if s not in PRECISION_SWITCHES
        )
        if set(current_shared) != set(shared) and not allow_shared_variants:
            raise ValueError(
                "Variants must use the same shared optimization switches as their matched BF16 reference"
            )
        if set(
            current.enabled
        ) & INTEGER_ONLY_SWITCHES and not current.precision.startswith("int"):
            raise ValueError("Integer-only switches require integer precision")
        if (
            set(current.enabled) & LOW_PRECISION_SWITCHES
            and current.precision == "bf16"
        ):
            raise ValueError(
                "Low-precision switches require int8, int4, fp8, or fp4 precision"
            )
        if frozenset(current_shared) not in shared_references:
            reference_id = f"optimized-bf16-{len(shared_references) + 1}"
            rows.append(
                (
                    reference_id,
                    OptimizationConfig(
                        current_shared, "bf16", current.scopes, current.tactic
                    ),
                )
            )
            used.add(reference_id)
            shared_references.add(frozenset(current_shared))
        used.add(name)
        rows.append((name, current))
    return rows


def compare_samples(baseline, candidate, *, exact, max_abs):
    baseline, candidate = _samples(baseline), _samples(candidate)
    if type(exact) is not bool or not math.isfinite(max_abs) or max_abs < 0:
        raise ValueError("Invalid numerical comparison")
    if exact and max_abs != 0:
        raise ValueError("Exact comparison must have zero error")
    before, after = median(baseline), median(candidate)
    return {
        "statistic": "median",
        "baseline_samples_ms": baseline,
        "candidate_samples_ms": candidate,
        "baseline_ms": before,
        "candidate_ms": after,
        "speedup_vs_baseline": before / after,
        "saved_ms": before - after,
        "exact": exact,
        "max_abs": max_abs,
    }
