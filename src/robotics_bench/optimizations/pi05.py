"""Reversible switches for the repository-owned PI0.5 inference graph."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import math
from typing import Any, Callable, Iterator, Protocol, Sequence, runtime_checkable

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - CPU-only contract CI without torch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .config import OptimizationConfig
from .constant_projection import ConstantProjectionCache
from .fusion_template import NormQuantBoundary, _bind_rmsnorm_quant
from .patching import Patches
from .quantization import quantize_linears


# ---------------------------------------------------------------------------
# Explicit interfaces & init-time loaders
# ---------------------------------------------------------------------------


@runtime_checkable
class _GeluLinearProtocol(Protocol):
    def forward_gelu(
        self, gate: torch.Tensor, up: torch.Tensor | None = None
    ) -> torch.Tensor: ...


@runtime_checkable
class _IntegerConsumerProtocol(Protocol):
    bits: int


@dataclass
class _MaskState:
    mask: torch.Tensor | None = None
    positions: torch.Tensor | None = None

    def clear(self) -> None:
        self.mask = None
        self.positions = None


@dataclass(frozen=True)
class _GraphSignature:
    image_count: int
    steps: int
    padded: tuple[int, ...]


def _load_pi05_modules() -> tuple[Any, Any]:
    from robotics_bench.models.pi05 import modeling_gemma as gemma
    from robotics_bench.models.pi05 import modeling_pi05 as native

    return native, gemma


def _load_projection_types() -> tuple[Any, Any]:
    from robotics_kernels.common.projections import ProjectionGroup, ProjectionSlice

    return ProjectionGroup, ProjectionSlice


def _load_fused_kernels() -> Any:
    from robotics_kernels.common import fused

    return fused


def _load_cuda_graph_call() -> Any:
    from robotics_kernels.common.graph import CudaGraphCall

    return CudaGraphCall


def _resolve_quant_consumer_types(precision: str) -> tuple[bool, tuple[type, ...]]:
    if precision in ("fp8", "fp4"):
        from robotics_kernels.blackwell.fp4_linear import Fp4CutlassLinear
        from robotics_kernels.blackwell.fp8_linear import Fp8CutlassLinear

        cls = Fp8CutlassLinear if precision == "fp8" else Fp4CutlassLinear
        return True, (cls,)
    from robotics_kernels.ampere_ada.integer import (
        IntegerLinear,
        IntegerProjectionSlice,
    )

    return False, (IntegerLinear, IntegerProjectionSlice)


def _padded_cameras(module: Any) -> tuple[int, ...]:
    return tuple(getattr(module, "_robotics_padded_cameras", ()))


def _make_suffix_masks(
    hidden: torch.Tensor, chunk_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    padding = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
    first = torch.ones((hidden.shape[0], 1), dtype=hidden.dtype, device=hidden.device)
    rest = torch.zeros(
        (hidden.shape[0], chunk_size - 1), dtype=hidden.dtype, device=hidden.device
    )
    return padding, torch.cat((first, rest), dim=1)


# ---------------------------------------------------------------------------
# Cohesive PI0.5 optimizer (zero loop closures, zero hot-path imports)
# ---------------------------------------------------------------------------


class _Pi05Optimizer:
    """Applies and manages reversible PI0.5 optimization switches."""

    def __init__(self, model: Any, config: OptimizationConfig) -> None:
        self.native, self.gemma = _load_pi05_modules()
        if not isinstance(model, self.native.PI05Pytorch):
            raise TypeError("Optimization requires the repository-owned PI05Pytorch")
        config.validate_for_model("pi05")
        if model.training:
            raise ValueError("Optimizations require eval mode")

        self.model = model
        self.config = config
        self.enabled = set(config.enabled)
        self.stack = ExitStack()
        self.patches = Patches()
        self.condition_values: dict[tuple[Any, ...], torch.Tensor] = {}
        self.projection_caches: list[ConstantProjectionCache] = []
        self.mask_state = _MaskState()
        self.image_cache: dict[int, torch.Tensor] = {}
        self.image_cache_signature: tuple[Any, ...] | None = None
        self.graph_signature: _GraphSignature | None = None
        self.graph_call: Any | None = None
        self._fused: Any | None = None
        self._cuda_graph_cls: Any | None = None
        self._orig_sample: Callable[..., Any] = model.sample_actions
        self._orig_suffix: Callable[..., Any] = model.embed_suffix
        self._eager_sample: Callable[..., Any] = model.sample_actions
        self._contiguous_gelu_inputs = (
            "integer_group_views" not in self.enabled
            and config.precision not in ("fp8", "fp4")
        )
        self.report: dict[str, Any] = {
            "switches": list(config.enabled),
            "precision": config.precision,
            "coverage": {},
        }

    def install(self) -> None:
        if "projection_fusion" in self.enabled:
            self._install_projection_fusion()
        if self.config.precision != "bf16":
            self._install_quantization()
        if "rmsnorm_quant" in self.enabled:
            self._install_rmsnorm_quant()
        if {
            "rope",
            "gated_residual",
            "gelu_mul",
            "norm",
            "activation_quant_fusion",
        } & self.enabled:
            self._install_fused_ops()
        if "mask_cache" in self.enabled:
            self.patches.bind(self.model, "denoise_step", self._denoise_step)
        if "flow_loop" in self.enabled or "mask_cache" in self.enabled:
            self.patches.bind(self.model, "sample_actions", self._sample_actions)
        if "condition_cache" in self.enabled:
            self._install_condition_cache()
        if "condition_projection_cache" in self.enabled:
            self._install_condition_projection_cache()
        if "cuda_graph" in self.enabled:
            self._install_cuda_graph()

    def _install_projection_fusion(self) -> None:
        projection_group_cls, projection_slice_cls = _load_projection_types()
        for name, module in list(self.model.named_modules()):
            names: tuple[str, ...] | None = None
            if isinstance(module, self.gemma.GemmaAttention):
                names = ("q_proj", "k_proj", "v_proj")
            elif isinstance(module, self.gemma.GemmaMLP):
                names = ("gate_proj", "up_proj")
            if names is not None:
                group = projection_group_cls([getattr(module, n) for n in names])
                self.patches.set(module, "_robotics_projection_group", group)
                for i, attr in enumerate(names):
                    self.patches.set(module, attr, projection_slice_cls(group, i))
                self.report["coverage"][f"{name}.projection"] = "bf16_concatenated_gemm"

    def _install_quantization(self) -> None:
        self.report["quantization"] = self.stack.enter_context(
            quantize_linears(
                self.model,
                self.config.precision,
                scopes=tuple(self.config.scopes),
                shared_quant="shared_quant" in self.enabled,
                grouped="integer_grouped" in self.enabled,
                pack_reuse="integer_pack_reuse" in self.enabled,
                group_qkv="integer_qkv" in self.enabled,
                group_gate_up="integer_gate_up" in self.enabled,
                group_views="integer_group_views" in self.enabled,
                biasless_epilogue="integer_biasless" in self.enabled,
                tactic=self.config.tactic,
            )
        )

    def _install_rmsnorm_quant(self) -> None:
        if self.config.precision == "bf16":
            raise ValueError("rmsnorm_quant requires INT4/INT8/FP4/FP8")
        _, projection_slice_cls = _load_projection_types()
        is_fp, consumer_types = _resolve_quant_consumer_types(self.config.precision)

        for name, mod in list(self.model.named_modules()):
            if not isinstance(mod, self.gemma.GemmaDecoderLayer):
                continue
            for norm_attr, refs in (
                (
                    "input_layernorm",
                    (
                        (mod.self_attn, "q_proj"),
                        (mod.self_attn, "k_proj"),
                        (mod.self_attn, "v_proj"),
                    ),
                ),
                (
                    "post_attention_layernorm",
                    ((mod.mlp, "gate_proj"), (mod.mlp, "up_proj")),
                ),
            ):
                norm_mod = getattr(mod, norm_attr)
                boundary = NormQuantBoundary(
                    name=f"{name}.{norm_attr}",
                    norm_module=norm_mod,
                    consumer_refs=refs,
                    norm_kind="rmsnorm",
                    scale_offset=1.0,
                    eps_attr="eps",
                    has_modulation=norm_mod.dense is not None,
                    returns_tuple=True,
                )
                live = tuple(
                    m._group().linear if isinstance(m, projection_slice_cls) else m
                    for m in boundary.live_consumers()
                )
                if not live or not all(isinstance(m, consumer_types) for m in live):
                    continue
                if is_fp:
                    _bind_rmsnorm_quant(boundary, self.config.precision, self.patches)
                    self.report["coverage"][f"{name}.{norm_attr}.quant"] = {
                        "precision": self.config.precision,
                        "backend": "fused_rmsnorm_quant",
                    }
                else:
                    bit_set = sorted(
                        {
                            m.bits
                            for m in live
                            if isinstance(m, _IntegerConsumerProtocol)
                        }
                    )
                    if len(bit_set) == 1:
                        _bind_rmsnorm_quant(boundary, bit_set[0], self.patches)
                        self.report["coverage"][f"{name}.{norm_attr}.quant"] = {
                            "bits": bit_set,
                            "backend": "fused_rmsnorm_quant",
                        }

    def _install_fused_ops(self) -> None:
        self._fused = _load_fused_kernels()
        use_act_q = "activation_quant_fusion" in self.enabled
        for name, mod in list(self.model.named_modules()):
            if "rope" in self.enabled and isinstance(mod, self.gemma.GemmaAttention):
                self.patches.globals(
                    mod, "forward", {"apply_rotary_pos_emb": self._fused.rope}
                )
                self.report["coverage"][f"{name}.rope"] = "triton_preserve_rounding"
            if "gated_residual" in self.enabled and isinstance(
                mod, self.gemma.GemmaDecoderLayer
            ):
                self.patches.globals(
                    mod, "forward", {"_gated_residual": self._fused.gated_residual}
                )
                self.report["coverage"][f"{name}.residual"] = "triton_preserve_rounding"
            if (
                "norm" in self.enabled
                and isinstance(mod, self.gemma.GemmaRMSNorm)
                and f"{name}.quant" not in self.report["coverage"]
            ):
                self.patches.bind(mod, "forward", self._norm_forward)
                self.report["coverage"][f"{name}.norm"] = (
                    "torch_reference_reduction_triton_affine"
                )
            if isinstance(mod, self.gemma.GemmaMLP):
                can_quant_gelu = use_act_q and isinstance(
                    mod.down_proj, _GeluLinearProtocol
                )
                if "gelu_mul" in self.enabled or can_quant_gelu:
                    self._fused.prepare_gelu(
                        mod.gate_proj.weight.device, mod.gate_proj.weight.dtype
                    )
                    fn = (
                        self._mlp_gelu_quant_forward
                        if can_quant_gelu
                        else self._mlp_gelu_lut_forward
                    )
                    self.patches.bind(mod, "forward", fn)
                    self.report["coverage"][f"{name}.activation"] = (
                        "triton_torch_gelu_lut"
                    )

    def _norm_forward(
        self, module: Any, x: torch.Tensor, cond: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert self._fused is not None
        inv = torch.rsqrt(
            torch.mean(torch.square(x.float()), dim=-1, keepdim=True) + module.eps
        )
        if cond is None or module.dense is None:
            return self._fused.norm_affine(x, inv, module.weight.float()), None
        modulation = module.dense(cond).unsqueeze(1)
        scale, shift, gate = modulation.chunk(3, dim=-1)
        return self._fused.norm_affine(x, inv, scale, shift), gate.to(x.dtype)

    def _mlp_gelu_quant_forward(self, module: Any, x: torch.Tensor) -> torch.Tensor:
        gate, up = module.gate_proj(x), module.up_proj(x)
        if self._contiguous_gelu_inputs:
            gate, up = gate.contiguous(), up.contiguous()
        return module.down_proj.forward_gelu(gate, up)

    def _mlp_gelu_lut_forward(self, module: Any, x: torch.Tensor) -> torch.Tensor:
        assert self._fused is not None
        return module.down_proj(
            self._fused.gelu_mul(
                module.gate_proj(x).contiguous(),
                module.up_proj(x).contiguous(),
            )
        )

    def _denoise_step(
        self,
        module: Any,
        prefix_pad_masks: torch.Tensor,
        past_key_values: Any,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        suffix_embs, suffix_pad_masks, suffix_att_masks, cond = module.embed_suffix(
            x_t, timestep
        )
        if self.mask_state.mask is None:
            b, s = suffix_pad_masks.shape
            prefix = prefix_pad_masks[:, None, :].expand(
                b, s, prefix_pad_masks.shape[1]
            )
            suffix = self.native.make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
            self.mask_state.mask = module._prepare_attention_masks_4d(
                torch.cat([prefix, suffix], dim=2)
            )
            self.mask_state.positions = (
                torch.sum(prefix_pad_masks, dim=-1)[:, None]
                + torch.cumsum(suffix_pad_masks, dim=1)
                - 1
            )
        module.paligemma_with_expert.gemma_expert.model.config._attn_implementation = (
            "eager"
        )
        outputs, _ = module.paligemma_with_expert.forward(
            attention_mask=self.mask_state.mask,
            position_ids=self.mask_state.positions,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, cond],
        )
        suffix_out = outputs[1][:, -module.config.chunk_size :].to(torch.float32)
        return module.action_out_proj(suffix_out)

    def _sample_actions(
        self,
        module: Any,
        images: Sequence[torch.Tensor],
        img_masks: Sequence[torch.Tensor],
        tokens: torch.Tensor,
        masks: torch.Tensor,
        noise: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            self.mask_state.clear()
            try:
                if "flow_loop" not in self.enabled:
                    return self._orig_sample(
                        images,
                        img_masks,
                        tokens,
                        masks,
                        noise=noise,
                        num_steps=num_steps,
                    )
                steps = (
                    module.config.num_inference_steps
                    if num_steps is None
                    else num_steps
                )
                if type(steps) is not int or not 1 <= steps <= 1000:
                    raise ValueError("flow_loop supports 1..1000 integer steps")
                b = tokens.shape[0]
                device = tokens.device
                if noise is None:
                    noise = module.sample_noise(
                        (b, module.config.chunk_size, module.config.max_action_dim),
                        device,
                    )
                embeddings, pad, att = module.embed_prefix(
                    images, img_masks, tokens, masks
                )
                prefix_mask = module._prepare_attention_masks_4d(
                    self.native.make_att_2d_masks(pad, att)
                )
                positions = torch.cumsum(pad, dim=1) - 1
                module.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
                _, cache = module.paligemma_with_expert.forward(
                    attention_mask=prefix_mask,
                    position_ids=positions,
                    past_key_values=None,
                    inputs_embeds=[embeddings, None],
                    use_cache=True,
                )
                dt = torch.full((), -1.0 / steps, dtype=torch.float32, device=device)
                time = torch.ones((), dtype=torch.float32, device=device)
                x = noise
                use_cond_cache = "condition_cache" in self.enabled
                for step in range(steps):
                    if use_cond_cache:
                        module._robotics_flow_step = step
                        module._robotics_flow_steps = steps
                    velocity = module.denoise_step(pad, cache, x, time.expand(b))
                    x = x + dt * velocity
                    time += dt
                return x
            finally:
                self.mask_state.clear()
                if self.projection_caches:
                    self.report["condition_projections"]["entries"] = sum(
                        len(cache) for cache in self.projection_caches
                    )

    def _install_condition_cache(self) -> None:
        if "flow_loop" not in self.enabled:
            raise ValueError("condition_cache requires flow_loop")
        self.patches.set(self.model, "_robotics_flow_step", 0)
        self.patches.set(self.model, "_robotics_flow_steps", 0)
        self._orig_suffix = self.model.embed_suffix
        self.patches.bind(self.model, "embed_suffix", self._cached_suffix)

    def _cached_suffix(
        self, module: Any, actions: torch.Tensor, timestep: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (
            module._robotics_flow_steps,
            module._robotics_flow_step,
            actions.shape[0],
            actions.device,
            actions.dtype,
        )
        if key not in self.condition_values:
            result = self._orig_suffix(actions, timestep)
            self.condition_values[key] = result[3]
            return result
        hidden = module.action_in_proj(actions)
        padding, att = _make_suffix_masks(hidden, module.config.chunk_size)
        return hidden, padding, att, self.condition_values[key]

    def _is_cached_condition(self, condition: torch.Tensor) -> bool:
        return any(condition is value for value in self.condition_values.values())

    def _install_condition_projection_cache(self) -> None:
        for name, module in list(self.model.named_modules()):
            if isinstance(module, self.gemma.GemmaRMSNorm) and module.dense is not None:
                cache = ConstantProjectionCache(
                    module.dense.forward, self._is_cached_condition
                )
                self.projection_caches.append(cache)
                self.patches.set(module.dense, "forward", cache)
                self.report["coverage"][f"{name}.condition_projection"] = (
                    "immutable_timestep_projection_cache"
                )
        self.report["condition_projections"] = {
            "modules": len(self.projection_caches),
            "entries": 0,
        }

    def _install_cuda_graph(self) -> None:
        self._cuda_graph_cls = _load_cuda_graph_call()
        self.patches.bind(self.model, "embed_prefix", self._graph_prefix)
        self.patches.bind(self.model, "embed_suffix", self._graph_suffix)
        self._eager_sample = self.model.sample_actions
        self.patches.bind(self.model, "sample_actions", self._graphed_sample)

    def _graph_prefix(
        self,
        module: Any,
        images: Sequence[torch.Tensor],
        img_masks: Sequence[torch.Tensor],
        tokens: torch.Tensor,
        masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        padded = _padded_cameras(module) if "empty_image_cache" in self.enabled else ()
        signature = (
            tuple((tuple(x.shape), x.dtype, x.device) for x in images),
            padded,
        )
        if signature != self.image_cache_signature:
            self.image_cache.clear()
            self.image_cache_signature = signature
        embeddings = []
        padding = []
        for index, (image, valid) in enumerate(zip(images, img_masks, strict=True)):
            if index in padded and index in self.image_cache:
                encoded = self.image_cache[index]
            else:
                encoded = module.paligemma_with_expert.embed_image(image)
                if index in padded:
                    self.image_cache[index] = encoded
            embeddings.append(encoded)
            padding.append(valid[:, None].expand(encoded.shape[0], encoded.shape[1]))
        language = module.paligemma_with_expert.embed_language_tokens(tokens)
        embeddings.append(language * math.sqrt(language.shape[-1]))
        padding.append(masks)
        hidden = torch.cat(embeddings, dim=1)
        pad = torch.cat(padding, dim=1)
        att = torch.zeros(pad.shape, dtype=torch.bool, device=pad.device)
        return hidden, pad, att

    def _graph_suffix(
        self, module: Any, actions: torch.Tensor, timestep: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cache_key = (
            (
                module._robotics_flow_steps,
                module._robotics_flow_step,
                actions.shape[0],
                actions.device,
                actions.dtype,
            )
            if "condition_cache" in self.enabled
            else None
        )
        if cache_key is not None and cache_key in self.condition_values:
            hidden = module.action_in_proj(actions)
            condition = self.condition_values[cache_key]
        else:
            time_embedding = self.native.create_sinusoidal_pos_embedding(
                timestep,
                module.action_in_proj.out_features,
                min_period=module.config.min_period,
                max_period=module.config.max_period,
                device=timestep.device,
            ).to(timestep.dtype)
            hidden = module.action_in_proj(actions)
            condition = F.silu(
                module.time_mlp_out(F.silu(module.time_mlp_in(time_embedding)))
            )
            if cache_key is not None:
                self.condition_values[cache_key] = condition
        pad, att = _make_suffix_masks(hidden, module.config.chunk_size)
        return hidden, pad, att, condition

    def _retained_graph_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            *self.image_cache.values(),
            *self.condition_values.values(),
            *(
                tensor
                for cache in self.projection_caches
                for tensor in cache.retained_tensors()
            ),
        )

    def _execute_graphed(
        self, count: int, steps: int, *values: torch.Tensor
    ) -> torch.Tensor:
        return self._eager_sample(
            list(values[:count]),
            list(values[count : 2 * count]),
            values[-3],
            values[-2],
            noise=values[-1],
            num_steps=steps,
        )

    def _graphed_sample(
        self,
        module: Any,
        images: Sequence[torch.Tensor],
        img_masks: Sequence[torch.Tensor],
        tokens: torch.Tensor,
        masks: torch.Tensor,
        noise: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> torch.Tensor:
        assert self._cuda_graph_cls is not None
        with torch.no_grad():
            steps = (
                module.config.num_inference_steps if num_steps is None else num_steps
            )
            if noise is None:
                noise = module.sample_noise(
                    (
                        tokens.shape[0],
                        module.config.chunk_size,
                        module.config.max_action_dim,
                    ),
                    tokens.device,
                )
            sig = _GraphSignature(
                image_count=len(images), steps=steps, padded=_padded_cameras(module)
            )
            if self.graph_call is None or sig != self.graph_signature:
                self.graph_signature = sig
                count = sig.image_count
                self.graph_call = self._cuda_graph_cls(
                    lambda *vals: self._execute_graphed(count, steps, *vals),
                    retained_tensors=self._retained_graph_tensors,
                )
            result = self.graph_call(*images, *img_masks, tokens, masks, noise)
            self.report["graph"] = {
                "captures": self.graph_call.captures,
                "replays": self.graph_call.replays,
            }
            return result

    def restore(self) -> None:
        self.stack.close()
        self.patches.restore()
        self.mask_state.clear()
        self.condition_values.clear()
        self.image_cache.clear()


@contextmanager
def optimize_pi05(model: Any, config: OptimizationConfig) -> Iterator[dict[str, Any]]:
    """Apply independent switches to one model; restore every patch on exit.

    Inference is serialized per model instance. Masks live for one observation;
    no generated suffix KV or observation embedding survives a request.
    """
    optimizer = _Pi05Optimizer(model, config)
    try:
        optimizer.install()
        yield optimizer.report
    finally:
        optimizer.restore()
