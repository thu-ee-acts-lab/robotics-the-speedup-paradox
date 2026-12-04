"""Model-agnostic declarative FusionSpec engine for the 4 quantized fusion rules.

Any Transformer / DiT / VLM / VLA model declares its structural boundaries via
`ModelFusionSpec` (without importing optimization kernels inside model code).
`apply_fusion_spec()` then applies:
  - Rule 1 (GEMM-In): Norm -> Quant/Pack and Act -> Quant/Pack
  - Rule 2 (Fan-Out): Shared ActivationCache / IntegerProjectionGroup
  - Rule 3 (GEMM-Out): CUTLASS INT GEMM + EVT epilogue (bias / biasless)
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any

from .patching import Patches


@dataclass(frozen=True)
class NormQuantBoundary:
    """Declares a Norm module whose output feeds one or more quantized Linears."""

    name: str
    norm_module: Any
    consumer_refs: tuple[tuple[Any, str], ...]
    norm_kind: str  # "rmsnorm" | "layernorm"
    scale_offset: float = 0.0
    eps_attr: str = "eps"
    has_modulation: bool = False
    returns_tuple: bool = False  # e.g. GemmaRMSNorm returns (normed, gate)

    def live_consumers(self) -> tuple[Any, ...]:
        return tuple(
            getattr(parent, attr)
            for parent, attr in self.consumer_refs
            if hasattr(parent, attr)
        )


@dataclass(frozen=True)
class ActQuantBoundary:
    """Declares an MLP activation boundary feeding a quantized Linear consumer."""

    name: str
    parent_module: Any
    act_kind: str  # "gelu" | "gelu_mul" | "silu_mul"
    producer_names: tuple[str, ...]
    consumer_name: str
    gelu_approximate: str = "tanh"


@dataclass(frozen=True)
class SiblingLinearGroup:
    """Declares sibling Linear modules sharing the exact same input activation."""

    name: str
    parent_module: Any
    member_names: tuple[str, ...]


@dataclass(frozen=True)
class ModelFusionSpec:
    """Declarative structural description of a model's quantized fusion boundaries."""

    model_name: str
    norm_boundaries: tuple[NormQuantBoundary, ...] = ()
    act_boundaries: tuple[ActQuantBoundary, ...] = ()
    sibling_groups: tuple[SiblingLinearGroup, ...] = ()
    candidate_selector: Callable[[str], str | None] | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def _bind_rmsnorm_quant(
    boundary: NormQuantBoundary, target: int | str, patches: Patches
):
    if isinstance(target, str) and target in ("fp8", "fp4"):
        from robotics_kernels.blackwell.prequant import prepare_rmsnorm_quant
    else:
        from robotics_kernels.ampere_ada.prequant import prepare_rmsnorm_quant

    norm = boundary.norm_module
    eps = float(getattr(norm, boundary.eps_attr, 1e-6))
    scale_offset = boundary.scale_offset

    if boundary.returns_tuple:
        # GemmaRMSNorm(x, cond=None) -> (packed, gate)
        def forward_gemma_rmsnorm(module, x, cond=None):
            if cond is None or getattr(module, "dense", None) is None:
                return (
                    prepare_rmsnorm_quant(
                        x,
                        module.weight,
                        target,
                        eps=eps,
                        scale_offset=scale_offset,
                    ),
                    None,
                )
            modulation = module.dense(cond).unsqueeze(1)
            scale, shift, gate = modulation.chunk(3, dim=-1)
            return (
                prepare_rmsnorm_quant(
                    x,
                    None,
                    target,
                    eps=eps,
                    cond_scale=scale,
                    cond_shift=shift,
                ),
                gate.to(x.dtype),
            )

        patches.bind(norm, "forward", forward_gemma_rmsnorm)
    else:
        # Standard Qwen2 / Llama RMSNorm(x) -> packed
        def forward_rmsnorm(module, x):
            return prepare_rmsnorm_quant(
                x,
                module.weight,
                target,
                eps=eps,
                scale_offset=scale_offset,
            )

        patches.bind(norm, "forward", forward_rmsnorm)


def _bind_act_quant(boundary: ActQuantBoundary, patches: Patches):
    parent = boundary.parent_module
    consumer_name = boundary.consumer_name

    if boundary.act_kind == "silu_mul":
        gate_name, up_name = boundary.producer_names

        def forward_silu_mlp(module, x):
            gate = getattr(module, gate_name)(x)
            up = getattr(module, up_name)(x)
            down = getattr(module, consumer_name)
            prec = getattr(down, "precision", None)
            if prec in ("fp8", "fp4"):
                from robotics_kernels.blackwell.prequant import prepare_silu_mul_quant

                packed = prepare_silu_mul_quant(gate, up, prec)
            else:
                from robotics_kernels.ampere_ada.prequant import prepare_silu_mul_quant

                packed = prepare_silu_mul_quant(gate, up, down.bits)
            return down.forward_packed(packed)

        patches.bind(parent, "forward", forward_silu_mlp)
    elif boundary.act_kind == "gelu_mul":
        gate_name, up_name = boundary.producer_names
        approx = boundary.gelu_approximate

        def forward_gelu_mul_mlp(module, x):
            gate = getattr(module, gate_name)(x)
            up = getattr(module, up_name)(x)
            down = getattr(module, consumer_name)
            return down.forward_gelu(gate, up, approximate=approx)

        patches.bind(parent, "forward", forward_gelu_mul_mlp)
    elif boundary.act_kind == "gelu":
        (up_name,) = boundary.producer_names
        approx = boundary.gelu_approximate

        def forward_gelu_mlp(module, x):
            h = getattr(module, up_name)(x).contiguous()
            down = getattr(module, consumer_name)
            return down.forward_gelu(h, approximate=approx)

        patches.bind(parent, "forward", forward_gelu_mlp)
    else:
        raise ValueError(f"Unsupported act_kind: {boundary.act_kind}")


@contextmanager
def apply_fusion_spec(
    model,
    spec: ModelFusionSpec,
    *,
    precision: str = "int8",
    scopes: tuple[str, ...] = ("text",),
    tactic: int = 0,
    shared_quant: bool = True,
    group_siblings: bool = False,
    group_views: bool = False,
    biasless_epilogue: bool = True,
    fuse_norm_quant: bool = True,
    fuse_act_quant: bool = True,
    pack_reuse: bool = True,
    site_bits: dict[str, int] | None = None,
):
    """Apply the 4-rule quantized fusion template declaratively to any model."""
    from .quantization import quantize_linears

    is_fp = precision in ("fp8", "fp4")
    if is_fp:
        from robotics_kernels.blackwell.fp4_linear import Fp4CutlassLinear
        from robotics_kernels.blackwell.fp8_linear import Fp8CutlassLinear

        fp_cls = Fp8CutlassLinear if precision == "fp8" else Fp4CutlassLinear
    elif precision != "bf16":
        from robotics_kernels.ampere_ada.integer import (
            IntegerLinear,
            IntegerProjectionSlice,
        )

    patches = Patches()
    stack = ExitStack()
    report: dict[str, Any] = {
        "model": spec.model_name,
        "precision": precision,
        "coverage": {"norm_quant": [], "act_quant": [], "sibling_groups": []},
    }
    try:
        if precision != "bf16":
            report["quantization"] = stack.enter_context(
                quantize_linears(
                    model,
                    precision,
                    scopes=scopes,
                    shared_quant=shared_quant,
                    tactic=tactic,
                    selector=spec.candidate_selector,
                    grouped=False if is_fp else group_siblings,
                    pack_reuse=False if is_fp else pack_reuse,
                    group_qkv=False if is_fp else group_siblings,
                    group_gate_up=False if is_fp else group_siblings,
                    group_views=False if is_fp else group_views,
                    biasless_epilogue=False if is_fp else biasless_epilogue,
                    site_bits=site_bits,
                )
            )
            if fuse_norm_quant:
                for boundary in spec.norm_boundaries:
                    live = boundary.live_consumers()
                    if not live:
                        continue
                    if is_fp:
                        if boundary.norm_kind == "rmsnorm" and all(
                            isinstance(m, fp_cls) for m in live
                        ):
                            _bind_rmsnorm_quant(boundary, precision, patches)
                            report["coverage"]["norm_quant"].append(
                                {
                                    "name": boundary.name,
                                    "precision": precision,
                                    "backend": "fused_rmsnorm_quant",
                                }
                            )
                    elif all(
                        isinstance(m, (IntegerLinear, IntegerProjectionSlice))
                        for m in live
                    ):
                        bit_set = sorted({m.bits for m in live})
                        if boundary.norm_kind == "rmsnorm" and len(bit_set) == 1:
                            _bind_rmsnorm_quant(boundary, bit_set[0], patches)
                            report["coverage"]["norm_quant"].append(
                                {
                                    "name": boundary.name,
                                    "bits": bit_set,
                                    "backend": "fused_rmsnorm_quant",
                                }
                            )
            if fuse_act_quant:
                for boundary in spec.act_boundaries:
                    consumer = getattr(
                        boundary.parent_module, boundary.consumer_name, None
                    )
                    if (is_fp and isinstance(consumer, fp_cls)) or (
                        not is_fp and isinstance(consumer, IntegerLinear)
                    ):
                        _bind_act_quant(boundary, patches)
                        report["coverage"]["act_quant"].append(
                            {
                                "name": boundary.name,
                                "act_kind": boundary.act_kind,
                                "precision" if is_fp else "bits": (
                                    precision if is_fp else consumer.bits
                                ),
                                "backend": f"fused_{boundary.act_kind}_quant",
                            }
                        )
        yield report
    finally:
        stack.close()
        patches.restore()
