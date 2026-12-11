"""Strictly-lossless BF16 and low-precision (INT8/INT4/FP8/FP4) adapter for piR2.

Uses `Patches` to dynamically attach opt-in optimizations and fully restore the
original model on context exit. Supports:
- Lossless BF16 (`projection_fusion`, `condition_cache`, `modulation`, `rope`,
  `cuda_graph`) via portable Triton kernels (`robotics_kernels.common.pir2_fused`).
- Lossy quantization on Ampere/Ada (`int8`, `int4` via `robotics_kernels.ampere_ada`)
  and Blackwell / Jetson AGX Thor (`fp8`, `fp4` via `robotics_kernels.blackwell`),
  selectable by scope (`vision`, `text`, `dit`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, replace
import math
from typing import Any, Callable, Iterator, Protocol, Sequence, runtime_checkable

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - CPU-only contract CI without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from robotics_bench.optimizations.config import MODEL_SWITCHES, OptimizationConfig
from robotics_bench.optimizations.patching import Patches


# ---------------------------------------------------------------------------
# Explicit interfaces & resolved quantization backends (init-time only)
# ---------------------------------------------------------------------------


@runtime_checkable
class _PackedLinearProtocol(Protocol):
    def forward_packed(self, packed_input: Any) -> torch.Tensor: ...

    def forward_gelu(
        self, input_tensor: torch.Tensor, *, approximate: str = "tanh"
    ) -> torch.Tensor: ...


class _QuantBackend(ABC):
    """Hardware quantization strategy resolved once at context initialization."""

    supports_non_affine_layernorm: bool = False

    @abstractmethod
    def quantize_linear(
        self, module: nn.Linear, *, role: str, target_name: str
    ) -> nn.Module: ...

    @abstractmethod
    def call_linear(self, linear: nn.Module, x: Any) -> torch.Tensor: ...

    def call_gelu_linear(
        self, linear: nn.Module, x: torch.Tensor, *, approximate: str
    ) -> torch.Tensor:
        if isinstance(linear, _PackedLinearProtocol):
            return linear.forward_gelu(x, approximate=approximate)
        return linear(F.gelu(x, approximate=approximate))

    @abstractmethod
    def prepare_raw(self, x: torch.Tensor) -> Any: ...

    @abstractmethod
    def prepare_layernorm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        *,
        eps: float,
    ) -> Any: ...

    @abstractmethod
    def prepare_rmsnorm(
        self, x: torch.Tensor, weight: torch.Tensor, *, eps: float
    ) -> Any: ...

    @abstractmethod
    def prepare_residual_rmsnorm(
        self,
        residual: torch.Tensor,
        delta: torch.Tensor,
        weight: torch.Tensor,
        *,
        eps: float,
    ) -> tuple[torch.Tensor, Any]: ...

    @abstractmethod
    def prepare_silu_mul(self, gate: torch.Tensor, up: torch.Tensor) -> Any: ...

    @abstractmethod
    def prepare_bhsd(
        self, y: torch.Tensor, *, leading_shape: tuple[int, ...] | None = None
    ) -> Any: ...

    @abstractmethod
    def prepare_norm_modulation(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        *,
        eps: float,
    ) -> Any: ...


class _IntegerQuantBackend(_QuantBackend):
    """Ampere/Ada CUTLASS INT8/INT4 backend (resolved once at init)."""

    supports_non_affine_layernorm: bool = False

    def __init__(
        self,
        *,
        bits: int,
        tactic: int,
        pack_reuse: bool,
        biasless: bool,
    ) -> None:
        from robotics_kernels.ampere_ada import integer, modulation, prequant

        self._bits = bits
        self._tactic = tactic
        self._pack_reuse = pack_reuse
        self._biasless = biasless
        self._linear_cls = integer.IntegerLinear
        self._packed_cls = integer.PackedActivation
        self._multi_packed_cls = modulation.PackedActivations
        self._prepare_activation = integer.prepare_activation
        self._prequant = prequant
        self._modulation = modulation

    def quantize_linear(
        self, module: nn.Linear, *, role: str, target_name: str
    ) -> nn.Module:
        del role, target_name
        return self._linear_cls.from_linear(
            module,
            bits=self._bits,
            tactic=self._tactic,
            pack_reuse=self._pack_reuse,
            biasless_epilogue=self._biasless and module.bias is None,
        )

    def call_linear(self, linear: nn.Module, x: Any) -> torch.Tensor:
        if isinstance(x, self._packed_cls):
            return linear.forward_packed(x)
        if isinstance(x, self._multi_packed_cls):
            return linear.forward_packed(x.for_bits(self._bits))
        return linear(x)

    def prepare_raw(self, x: torch.Tensor) -> Any:
        return self._prepare_activation(x, self._bits)

    def prepare_layernorm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        *,
        eps: float,
    ) -> Any:
        if weight is None:
            raise ValueError("Integer backend requires affine LayerNorm weight")
        return self._prequant.prepare_layernorm_quant(
            x, weight, bias, self._bits, eps=eps
        )

    def prepare_rmsnorm(
        self, x: torch.Tensor, weight: torch.Tensor, *, eps: float
    ) -> Any:
        return self._prequant.prepare_rmsnorm_quant(x, weight, self._bits, eps=eps)

    def prepare_residual_rmsnorm(
        self,
        residual: torch.Tensor,
        delta: torch.Tensor,
        weight: torch.Tensor,
        *,
        eps: float,
    ) -> tuple[torch.Tensor, Any]:
        return self._prequant.prepare_residual_rmsnorm_quant(
            residual, delta, weight, self._bits, eps=eps
        )

    def prepare_silu_mul(self, gate: torch.Tensor, up: torch.Tensor) -> Any:
        return self._prequant.prepare_silu_mul_quant(gate, up, self._bits)

    def prepare_bhsd(
        self, y: torch.Tensor, *, leading_shape: tuple[int, ...] | None = None
    ) -> Any:
        packed = self._prequant.prepare_bhsd_quant(y, self._bits)
        if leading_shape is not None:
            return replace(packed, shape=leading_shape)
        return packed

    def prepare_norm_modulation(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        *,
        eps: float,
    ) -> Any:
        return self._modulation.prepare_norm_modulation(
            x, scale, shift, self._bits, eps=eps
        )


class _BlackwellFpQuantBackend(_QuantBackend):
    """Blackwell / Jetson AGX Thor CUTLASS FP8/MXFP8/NVFP4 backend."""

    supports_non_affine_layernorm: bool = True

    def __init__(self, *, precision: str) -> None:
        from robotics_kernels.blackwell import fp4_linear, fp8_linear, prequant

        self._precision = precision
        self._linear_cls = (
            fp8_linear.Fp8CutlassLinear
            if precision == "fp8"
            else fp4_linear.Fp4CutlassLinear
        )
        self._packed_cls = prequant.PackedFpActivation
        self._multi_packed_cls = prequant.PackedFpActivations
        self._prequant = prequant

    def quantize_linear(
        self, module: nn.Linear, *, role: str, target_name: str
    ) -> nn.Module:
        return self._linear_cls.from_linear(module, role=role, target_name=target_name)

    def call_linear(self, linear: nn.Module, x: Any) -> torch.Tensor:
        if isinstance(x, self._packed_cls):
            return linear.forward_packed(x)
        if isinstance(x, self._multi_packed_cls):
            return linear.forward_packed(x.for_precision(self._precision))
        return linear(x)

    def prepare_raw(self, x: torch.Tensor) -> Any:
        return self._prequant.prepare_fp_activation(x, self._precision)

    def prepare_layernorm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        *,
        eps: float,
    ) -> Any:
        return self._prequant.prepare_layernorm_quant(
            x, weight, bias, self._precision, eps=eps
        )

    def prepare_rmsnorm(
        self, x: torch.Tensor, weight: torch.Tensor, *, eps: float
    ) -> Any:
        return self._prequant.prepare_rmsnorm_quant(x, weight, self._precision, eps=eps)

    def prepare_residual_rmsnorm(
        self,
        residual: torch.Tensor,
        delta: torch.Tensor,
        weight: torch.Tensor,
        *,
        eps: float,
    ) -> tuple[torch.Tensor, Any]:
        return self._prequant.prepare_residual_rmsnorm_quant(
            residual, delta, weight, self._precision, eps=eps
        )

    def prepare_silu_mul(self, gate: torch.Tensor, up: torch.Tensor) -> Any:
        return self._prequant.prepare_silu_mul_quant(gate, up, self._precision)

    def prepare_bhsd(
        self, y: torch.Tensor, *, leading_shape: tuple[int, ...] | None = None
    ) -> Any:
        packed = self._prequant.prepare_bhsd_quant(y, self._precision)
        if leading_shape is not None:
            return packed.with_leading_shape(leading_shape)
        return packed

    def prepare_norm_modulation(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        *,
        eps: float,
    ) -> Any:
        return self._prequant.prepare_norm_modulation(
            x, scale, shift, self._precision, eps=eps
        )


def _resolve_quant_backend(
    config: OptimizationConfig, *, pack_reuse: bool, biasless: bool
) -> _QuantBackend | None:
    if config.precision in ("int8", "int4"):
        return _IntegerQuantBackend(
            bits=8 if config.precision == "int8" else 4,
            tactic=config.tactic,
            pack_reuse=pack_reuse,
            biasless=biasless,
        )
    if config.precision in ("fp8", "fp4"):
        return _BlackwellFpQuantBackend(precision=config.precision)
    return None


def _load_triton_kernels() -> Any | None:
    try:
        from robotics_kernels.common import pir2_fused
    except ImportError:
        return None
    return pir2_fused


# ---------------------------------------------------------------------------
# Structured runtime state & packed linear groups
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PiR2Flags:
    use_proj: bool
    use_cache: bool
    use_rope: bool
    use_mod: bool
    use_graph: bool
    use_rmsnorm_q: bool
    use_mod_q: bool
    use_act_q: bool
    quant_vision: bool
    quant_text: bool
    quant_dit: bool


@dataclass(frozen=True)
class _VlmMeta:
    v_cos: torch.Tensor
    v_sin: torch.Tensor
    pos_embed: torch.Tensor
    base_embeds: torch.Tensor
    l_cos: torch.Tensor
    l_sin: torch.Tensor
    img_slice: tuple[int, int] | None
    visual_idx: torch.Tensor


@dataclass(frozen=True)
class _EmbodimentSlice:
    se1: tuple[torch.Tensor, torch.Tensor]
    se2: tuple[torch.Tensor, torch.Tensor]
    ae1: tuple[torch.Tensor, torch.Tensor]
    ae2: tuple[torch.Tensor, torch.Tensor]
    ae3: tuple[torch.Tensor, torch.Tensor]
    inv_freq: torch.Tensor
    ad1: tuple[torch.Tensor, torch.Tensor]
    ad2: tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class _DerivedVLState:
    vl_proc: torch.Tensor
    im_mask: torch.Tensor
    nm_mask: torch.Tensor
    ks: tuple[torch.Tensor, ...]
    vs: tuple[torch.Tensor, ...]


@dataclass
class _DitGraphEntry:
    graph: Any
    state: torch.Tensor
    emb: torch.Tensor
    buf: torch.Tensor
    buft: torch.Tensor
    noise: torch.Tensor
    im: torch.Tensor
    nm: torch.Tensor
    ks: tuple[torch.Tensor, ...]
    vs: tuple[torch.Tensor, ...]
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    vl_sig: tuple[int, tuple[int, ...], int] | None = None


@dataclass(frozen=True)
class _VisionBlockLinears:
    qkv: nn.Module
    proj: nn.Module
    fc1: nn.Module
    fc2: nn.Module


@dataclass(frozen=True)
class _TextBlockLinears:
    qkv: nn.Module | tuple[nn.Module, nn.Module, nn.Module]
    o_proj: nn.Module
    gate_up: nn.Module | tuple[nn.Module, nn.Module]
    down_proj: nn.Module


@dataclass(frozen=True)
class _VlsaBlockLinears:
    qkv: nn.Module | tuple[nn.Module, nn.Module, nn.Module]
    out_proj: nn.Module
    ff_in: nn.Module
    ff_out: nn.Module


@dataclass(frozen=True)
class _DitBlockLinears:
    qkv: Any
    out_proj: nn.Module
    ff_in: nn.Module
    ff_out: nn.Module
    adaln: nn.Module


# ---------------------------------------------------------------------------
# Pure stateless helpers
# ---------------------------------------------------------------------------


def _pack_linear_module(linears: Sequence[nn.Linear]) -> nn.Linear:
    first = linears[0]
    has_bias = all(m.bias is not None for m in linears)
    if not has_bias and any(m.bias is not None for m in linears):
        raise ValueError("Cannot pack linears with mixed bias presence")
    weight = torch.cat([m.weight.detach() for m in linears], dim=0).contiguous()
    merged = nn.Linear(
        first.in_features,
        weight.shape[0],
        bias=has_bias,
        device=weight.device,
        dtype=weight.dtype,
    )
    merged.weight.data.copy_(weight)
    if has_bias:
        merged.bias.data.copy_(
            torch.cat([m.bias.detach() for m in linears], dim=0).contiguous()
        )
    return merged.eval()


def _apply_rope_ref(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    half = q.shape[-1] // 2
    q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return (q * cos) + (q_rot * sin), (k * cos) + (k_rot * sin)


def _slice_category_linear(mod: Any, emb_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        mod.W[emb_id].detach().transpose(0, 1).contiguous(),
        mod.b[emb_id].detach().contiguous(),
    )


# ---------------------------------------------------------------------------
# Cohesive runtime controller for piR2
# ---------------------------------------------------------------------------


class _PiR2Runtime:
    """Owns packed views, caches, and CUDA Graphs for one optimization scope."""

    def __init__(self, model: Any, config: OptimizationConfig) -> None:
        enabled = config.enabled
        pack_reuse = "integer_pack_reuse" in enabled
        biasless = "integer_biasless" in enabled
        self.model = model
        self.config = config
        self.quant = _resolve_quant_backend(
            config, pack_reuse=pack_reuse, biasless=biasless
        )
        scopes = set(config.scopes) if self.quant is not None else set()
        self.flags = _PiR2Flags(
            use_proj="projection_fusion" in enabled,
            use_cache="condition_cache" in enabled,
            use_rope="rope" in enabled,
            use_mod="modulation" in enabled,
            use_graph="cuda_graph" in enabled,
            use_rmsnorm_q="rmsnorm_quant" in enabled,
            use_mod_q="modulation_quant" in enabled,
            use_act_q="activation_quant_fusion" in enabled,
            quant_vision="vision" in scopes,
            quant_text="text" in scopes,
            quant_dit="dit" in scopes,
        )
        first_param = next(model.parameters())
        self.is_cuda_bf16 = bool(
            first_param.is_cuda and first_param.dtype == torch.bfloat16
        )
        need_triton = self.is_cuda_bf16 and (
            self.flags.use_proj or self.flags.use_rope or self.flags.use_mod
        )
        self.triton = _load_triton_kernels() if need_triton else None

        self._build_linear_views()

        self.meta_cache: OrderedDict[tuple[Any, ...], _VlmMeta] = OrderedDict()
        self.derived_sig: tuple[int, tuple[int, ...], int] | None = None
        self.derived_val: _DerivedVLState | None = None
        self.emb_slices: dict[int, _EmbodimentSlice] = {}
        self.stream_tables: dict[
            tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self.vision_graphs: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = (
            OrderedDict()
        )
        self.lang_graphs: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
        self.derived_graphs: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = (
            OrderedDict()
        )
        self.dit_graphs: OrderedDict[tuple[Any, ...], _DitGraphEntry] = OrderedDict()

        self.report: dict[str, Any] = {
            "model": "pir2",
            "precision": config.precision,
            "scopes": list(scopes),
            "switches": list(config.switches),
            "tactic": config.tactic if config.precision in ("int8", "int4") else None,
            "triton_active": self.triton is not None,
            "quantized_counts": {
                "vision": (
                    len(self.vis_linears) * 4 + (1 + len(self.ds_merger_linears)) * 2
                )
                if self.flags.quant_vision
                else 0,
                "text": len(self.text_linears) * 4 if self.flags.quant_text else 0,
                "dit": (len(self.vlsa_linears) * 4 + len(self.dit_linears) * 5 + 1)
                if self.flags.quant_dit
                else 0,
            },
            "derived_hits": 0,
            "derived_misses": 0,
            "graph_captures": 0,
            "graph_replays": 0,
        }

    def _maybe_quant(
        self, mod: nn.Linear, enabled: bool, role: str, name: str
    ) -> nn.Module:
        if enabled and self.quant is not None:
            return self.quant.quantize_linear(mod, role=role, target_name=name)
        return mod

    def _call_linear(self, linear: nn.Module, x: Any) -> torch.Tensor:
        if self.quant is not None:
            return self.quant.call_linear(linear, x)
        return linear(x)

    def _run_gelu_linear(
        self,
        linear: nn.Module,
        x: torch.Tensor,
        *,
        approximate: str,
        use_act_q: bool,
    ) -> torch.Tensor:
        if use_act_q and self.quant is not None:
            return self.quant.call_gelu_linear(linear, x, approximate=approximate)
        if approximate == "tanh" and self.triton is not None:
            return linear(self.triton.fused_gelu_tanh(x))
        return linear(F.gelu(x, approximate=approximate))

    def _build_linear_views(self) -> None:
        m = self.model
        f = self.flags
        self.vis_linears = [
            _VisionBlockLinears(
                qkv=self._maybe_quant(
                    blk.attn.qkv, f.quant_vision, "attn_qkv", f"vis.{i}.qkv"
                ),
                proj=self._maybe_quant(
                    blk.attn.proj, f.quant_vision, "attn_o", f"vis.{i}.proj"
                ),
                fc1=self._maybe_quant(
                    blk.mlp.linear_fc1, f.quant_vision, "mlp_gate_up", f"vis.{i}.fc1"
                ),
                fc2=self._maybe_quant(
                    blk.mlp.linear_fc2, f.quant_vision, "mlp_down", f"vis.{i}.fc2"
                ),
            )
            for i, blk in enumerate(m.visual.blocks)
        ]
        self.vis_merger_linears = (
            self._maybe_quant(
                m.visual.merger.linear_fc1,
                f.quant_vision,
                "mlp_gate_up",
                "vis.merger.fc1",
            ),
            self._maybe_quant(
                m.visual.merger.linear_fc2,
                f.quant_vision,
                "mlp_down",
                "vis.merger.fc2",
            ),
        )
        self.ds_merger_linears = [
            (
                self._maybe_quant(
                    mg.linear_fc1,
                    f.quant_vision,
                    "mlp_gate_up",
                    f"vis.ds_merger.{k}.fc1",
                ),
                self._maybe_quant(
                    mg.linear_fc2,
                    f.quant_vision,
                    "mlp_down",
                    f"vis.ds_merger.{k}.fc2",
                ),
            )
            for k, mg in enumerate(m.visual.deepstack_merger_list)
        ]
        self.text_linears = [
            self._build_text_block(j, layer)
            for j, layer in enumerate(m.language_model.layers)
        ]
        self.vlsa_linears = [
            self._build_vlsa_block(i, blk) for i, blk in enumerate(m.vl_self_attention)
        ]
        self.dit_linears = [
            self._build_dit_block(idx, blk)
            for idx, blk in enumerate(m.dit.transformer_blocks)
        ]
        self.dit_proj_out_1 = self._maybe_quant(
            m.dit.proj_out_1, f.quant_dit, "dit_fc1", "dit.proj_out_1"
        )

    def _build_text_block(self, j: int, layer: Any) -> _TextBlockLinears:
        attn, mlp = layer.self_attn, layer.mlp
        qt = self.flags.quant_text
        if self.flags.use_proj:
            qkv: nn.Module | tuple[nn.Module, nn.Module, nn.Module] = self._maybe_quant(
                _pack_linear_module((attn.q_proj, attn.k_proj, attn.v_proj)),
                qt,
                "attn_qkv",
                f"lang.{j}.qkv",
            )
            gu: nn.Module | tuple[nn.Module, nn.Module] = self._maybe_quant(
                _pack_linear_module((mlp.gate_proj, mlp.up_proj)),
                qt,
                "mlp_gate_up",
                f"lang.{j}.gate_up",
            )
        else:
            qkv = (
                self._maybe_quant(attn.q_proj, qt, "attn_qkv", f"lang.{j}.q"),
                self._maybe_quant(attn.k_proj, qt, "attn_qkv", f"lang.{j}.k"),
                self._maybe_quant(attn.v_proj, qt, "attn_qkv", f"lang.{j}.v"),
            )
            gu = (
                self._maybe_quant(mlp.gate_proj, qt, "mlp_gate_up", f"lang.{j}.gate"),
                self._maybe_quant(mlp.up_proj, qt, "mlp_gate_up", f"lang.{j}.up"),
            )
        return _TextBlockLinears(
            qkv=qkv,
            o_proj=self._maybe_quant(attn.o_proj, qt, "attn_o", f"lang.{j}.o"),
            gate_up=gu,
            down_proj=self._maybe_quant(
                mlp.down_proj, qt, "mlp_down", f"lang.{j}.down"
            ),
        )

    def _build_vlsa_block(self, i: int, blk: Any) -> _VlsaBlockLinears:
        qd = self.flags.quant_dit
        qkv: nn.Module | tuple[nn.Module, nn.Module, nn.Module] = (
            self._maybe_quant(
                _pack_linear_module((blk.to_q, blk.to_k, blk.to_v)),
                qd,
                "dit_qkv",
                f"vlsa.{i}.qkv",
            )
            if self.flags.use_proj
            else (
                self._maybe_quant(blk.to_q, qd, "dit_qkv", f"vlsa.{i}.q"),
                self._maybe_quant(blk.to_k, qd, "dit_qkv", f"vlsa.{i}.k"),
                self._maybe_quant(blk.to_v, qd, "dit_qkv", f"vlsa.{i}.v"),
            )
        )
        return _VlsaBlockLinears(
            qkv=qkv,
            out_proj=self._maybe_quant(blk.to_out, qd, "dit_o", f"vlsa.{i}.out"),
            ff_in=self._maybe_quant(blk.ff_in, qd, "dit_fc1", f"vlsa.{i}.ff_in"),
            ff_out=self._maybe_quant(blk.ff_out, qd, "dit_fc2", f"vlsa.{i}.ff_out"),
        )

    def _build_dit_block(self, idx: int, blk: Any) -> _DitBlockLinears:
        qd = self.flags.quant_dit
        if blk.is_cross:
            q_mod = self._maybe_quant(blk.to_q, qd, "dit_qkv", f"dit.{idx}.q")
            kv_mod = (
                self._maybe_quant(
                    _pack_linear_module((blk.to_k, blk.to_v)),
                    qd,
                    "dit_qkv",
                    f"dit.{idx}.kv",
                )
                if self.flags.use_proj
                else (
                    self._maybe_quant(blk.to_k, qd, "dit_qkv", f"dit.{idx}.k"),
                    self._maybe_quant(blk.to_v, qd, "dit_qkv", f"dit.{idx}.v"),
                )
            )
            qkv_pair: Any = (q_mod, kv_mod)
        else:
            qkv_pair = (
                self._maybe_quant(
                    _pack_linear_module((blk.to_q, blk.to_k, blk.to_v)),
                    qd,
                    "dit_qkv",
                    f"dit.{idx}.qkv",
                )
                if self.flags.use_proj
                else (
                    self._maybe_quant(blk.to_q, qd, "dit_qkv", f"dit.{idx}.q"),
                    self._maybe_quant(blk.to_k, qd, "dit_qkv", f"dit.{idx}.k"),
                    self._maybe_quant(blk.to_v, qd, "dit_qkv", f"dit.{idx}.v"),
                )
            )
        return _DitBlockLinears(
            qkv=qkv_pair,
            out_proj=self._maybe_quant(blk.to_out, qd, "dit_o", f"dit.{idx}.out"),
            ff_in=self._maybe_quant(blk.ff_in, qd, "dit_fc1", f"dit.{idx}.ff_in"),
            ff_out=self._maybe_quant(blk.ff_out, qd, "dit_fc2", f"dit.{idx}.ff_out"),
            adaln=self._maybe_quant(
                blk.norm1_linear, qd, "dit_fc1", f"dit.{idx}.adaln"
            ),
        )

    # ------------------------------------------------------------------
    # Cached static metadata & embodiment tables
    # ------------------------------------------------------------------

    def _get_emb_slice(self, emb_id: int) -> _EmbodimentSlice:
        cached = self.emb_slices.get(emb_id)
        if cached is not None:
            return cached
        se = self.model.state_encoder
        ae = self.model.action_encoder
        ad = self.model.action_decoder
        half = ae.hidden_size // 2
        dev = se.layer1.W.device
        inv_freq = (
            -torch.arange(half, dtype=torch.float32, device=dev)
            * (math.log(10000.0) / half)
        ).exp()
        sliced = _EmbodimentSlice(
            se1=_slice_category_linear(se.layer1, emb_id),
            se2=_slice_category_linear(se.layer2, emb_id),
            ae1=_slice_category_linear(ae.W1, emb_id),
            ae2=_slice_category_linear(ae.W2, emb_id),
            ae3=_slice_category_linear(ae.W3, emb_id),
            inv_freq=inv_freq,
            ad1=_slice_category_linear(ad.layer1, emb_id),
            ad2=_slice_category_linear(ad.layer2, emb_id),
        )
        self.emb_slices[emb_id] = sliced
        return sliced

    def _get_stream_table(
        self, dev: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (dev, dtype)
        cached = self.stream_tables.get(key)
        if cached is not None:
            return cached
        cfg = self.model.cfg
        t_len = cfg.action_horizon
        s = cfg.slide_steps
        d_ramp = max(t_len - 2 * s, 1)
        p_idx = torch.arange(t_len, device=dev, dtype=dtype)
        ramp = cfg.noise_s * (1.0 - (p_idx - s + 0.5) / d_ramp)
        target_full = torch.where(
            p_idx < s,
            torch.full_like(p_idx, cfg.noise_s),
            torch.where(p_idx >= t_len - s, torch.zeros_like(p_idx), ramp),
        )
        target_per_p = torch.cat(
            [
                torch.full((s,), cfg.noise_s, device=dev, dtype=dtype),
                target_full[: t_len - s],
            ]
        ).unsqueeze(0)
        pos_embs = (
            self.model.position_embedding(
                torch.arange(t_len, dtype=torch.long, device=dev)
            )
            .unsqueeze(0)
            .detach()
            .contiguous()
        )
        table = (target_per_p, pos_embs)
        self.stream_tables[key] = table
        return table

    def _get_vlm_meta(
        self,
        input_ids: torch.Tensor,
        visual_idx: torch.Tensor,
        dev: torch.device,
        dtype: torch.dtype,
    ) -> tuple[tuple[Any, ...], _VlmMeta]:
        key = (
            tuple(input_ids.shape),
            int(visual_idx[0].item()),
            int(visual_idx[-1].item()),
            int(visual_idx.numel()),
            dev,
            dtype,
        )
        if self.flags.use_cache and key in self.meta_cache:
            return key, self.meta_cache[key]
        vis = self.model.visual
        lang = self.model.language_model
        v0 = int(visual_idx[0].item())
        v1 = int(visual_idx[-1].item()) + 1
        is_contig = (v1 - v0) == int(visual_idx.numel())
        meta = _VlmMeta(
            v_cos=vis.rope_cos.to(device=dev, dtype=dtype).contiguous(),
            v_sin=vis.rope_sin.to(device=dev, dtype=dtype).contiguous(),
            pos_embed=vis.pos_embed.detach().to(device=dev, dtype=dtype).contiguous(),
            base_embeds=lang.embed_tokens(input_ids).detach().clone(),
            l_cos=lang.rope_cos[:, : input_ids.shape[1]]
            .to(device=dev, dtype=dtype)
            .contiguous(),
            l_sin=lang.rope_sin[:, : input_ids.shape[1]]
            .to(device=dev, dtype=dtype)
            .contiguous(),
            img_slice=(v0, v1) if is_contig else None,
            visual_idx=visual_idx,
        )
        if self.flags.use_cache:
            self.meta_cache[key] = meta
            while len(self.meta_cache) > 8:
                self.meta_cache.popitem(last=False)
        return key, meta

    # ------------------------------------------------------------------
    # Stage bodies: Vision, Language, Derived-VL, Streaming DiT
    # ------------------------------------------------------------------

    def _run_merger(
        self,
        merger: Any,
        fc1_m: nn.Module,
        fc2_m: nn.Module,
        x: torch.Tensor,
        *,
        do_ln_q: bool,
        do_act_q: bool,
    ) -> torch.Tensor:
        if merger.use_postshuffle_norm:
            x_view = x.view(-1, merger.hidden_size)
            if do_ln_q and self.quant is not None:
                packed = self.quant.prepare_layernorm(
                    x_view,
                    merger.norm.weight,
                    merger.norm.bias,
                    eps=merger.norm.eps,
                )
                h = self._call_linear(fc1_m, packed)
            else:
                h = fc1_m(merger.norm(x_view))
        else:
            h = fc1_m(merger.norm(x).view(-1, merger.hidden_size))
        return self._run_gelu_linear(fc2_m, h, approximate="none", use_act_q=do_act_q)

    def _vision_attention(
        self,
        attn: Any,
        qkv_m: nn.Module,
        proj_m: nn.Module,
        h_norm: Any,
        seq: int,
        num_cams: int,
        meta: _VlmMeta,
        *,
        do_vis_q: bool,
    ) -> torch.Tensor:
        qkv = self._call_linear(qkv_m, h_norm)
        if self.triton is not None and self.flags.use_rope:
            q, k, v = self.triton.fused_vision_qkv_rope_bhsd(
                qkv, meta.v_cos, meta.v_sin, attn.num_heads, attn.head_dim, num_cams
            )
        else:
            q, k, v = (
                qkv.reshape(seq, 3, attn.num_heads, attn.head_dim)
                .permute(1, 0, 2, 3)
                .unbind(0)
            )
            q_f, k_f = _apply_rope_ref(
                q.float(),
                k.float(),
                meta.v_cos.unsqueeze(1).float(),
                meta.v_sin.unsqueeze(1).float(),
            )
            cam_seq = seq // num_cams
            q = (
                q_f.to(v.dtype)
                .view(num_cams, cam_seq, attn.num_heads, attn.head_dim)
                .transpose(1, 2)
            )
            k = (
                k_f.to(v.dtype)
                .view(num_cams, cam_seq, attn.num_heads, attn.head_dim)
                .transpose(1, 2)
            )
            v = v.view(num_cams, cam_seq, attn.num_heads, attn.head_dim).transpose(1, 2)
        ao = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        if do_vis_q and self.quant is not None:
            return self._call_linear(
                proj_m, self.quant.prepare_bhsd(ao, leading_shape=(seq,))
            )
        return proj_m(ao.transpose(1, 2).reshape(seq, -1))

    def _run_vision_body(
        self, pixel_values: torch.Tensor, meta: _VlmMeta
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        vis = self.model.visual
        num_cams = self.model.cfg.vision_num_cameras
        x = vis.patch_embed(pixel_values) + meta.pos_embed
        seq = x.shape[0]
        ds_map = {idx: k for k, idx in enumerate(vis.deepstack_visual_indexes)}
        deepstack: list[torch.Tensor] = []
        n_vb = len(vis.blocks)
        do_vis_q = (
            self.flags.quant_vision and self.quant is not None and self.is_cuda_bf16
        )
        do_ln_q = do_vis_q and self.flags.use_rmsnorm_q
        do_act_q = do_vis_q and self.flags.use_act_q

        first_norm = vis.blocks[0].norm1
        h_norm: Any = (
            self.quant.prepare_layernorm(
                x, first_norm.weight, first_norm.bias, eps=first_norm.eps
            )
            if do_ln_q and self.quant is not None
            else first_norm(x)
        )
        for i, (blk, lin) in enumerate(zip(vis.blocks, self.vis_linears)):
            attn_proj = self._vision_attention(
                blk.attn,
                lin.qkv,
                lin.proj,
                h_norm,
                seq,
                num_cams,
                meta,
                do_vis_q=do_vis_q,
            )
            if do_ln_q and self.quant is not None:
                x = x + attn_proj
                h2 = self.quant.prepare_layernorm(
                    x, blk.norm2.weight, blk.norm2.bias, eps=blk.norm2.eps
                )
                fc1_out = self._call_linear(lin.fc1, h2)
                mlp_out = self._run_gelu_linear(
                    lin.fc2, fc1_out, approximate="tanh", use_act_q=do_act_q
                )
            elif self.triton is not None and self.flags.use_proj:
                x, h2 = self.triton.fused_residual_layernorm(
                    attn_proj, x, blk.norm2.eps, blk.norm2.weight, blk.norm2.bias
                )
                mlp_out = self._run_gelu_linear(
                    lin.fc2, lin.fc1(h2), approximate="tanh", use_act_q=do_act_q
                )
            else:
                x = x + attn_proj
                mlp_out = lin.fc2(F.gelu(lin.fc1(blk.norm2(x)), approximate="tanh"))

            if i in ds_map:
                x = x + mlp_out
                ds_idx = ds_map[i]
                ds_fc1, ds_fc2 = self.ds_merger_linears[ds_idx]
                deepstack.append(
                    self._run_merger(
                        vis.deepstack_merger_list[ds_idx],
                        ds_fc1,
                        ds_fc2,
                        x,
                        do_ln_q=do_ln_q,
                        do_act_q=do_act_q,
                    )
                )
                if i + 1 < n_vb:
                    nb = vis.blocks[i + 1]
                    h_norm = (
                        self.quant.prepare_layernorm(
                            x, nb.norm1.weight, nb.norm1.bias, eps=nb.norm1.eps
                        )
                        if do_ln_q and self.quant is not None
                        else nb.norm1(x)
                    )
            elif i + 1 < n_vb:
                nb = vis.blocks[i + 1]
                if do_ln_q and self.quant is not None:
                    x = x + mlp_out
                    h_norm = self.quant.prepare_layernorm(
                        x, nb.norm1.weight, nb.norm1.bias, eps=nb.norm1.eps
                    )
                elif self.triton is not None and self.flags.use_proj:
                    x, h_norm = self.triton.fused_residual_layernorm(
                        mlp_out, x, nb.norm1.eps, nb.norm1.weight, nb.norm1.bias
                    )
                else:
                    x = x + mlp_out
                    h_norm = nb.norm1(x)
            else:
                x = x + mlp_out

        m_fc1, m_fc2 = self.vis_merger_linears
        merged = self._run_merger(
            vis.merger, m_fc1, m_fc2, x, do_ln_q=do_ln_q, do_act_q=do_act_q
        )
        return merged, tuple(deepstack)

    def _lang_norm(self, h: torch.Tensor, norm: Any, *, do_rms_q: bool) -> Any:
        if do_rms_q and self.flags.use_proj and self.quant is not None:
            return self.quant.prepare_rmsnorm(h, norm.weight, eps=norm.eps)
        if self.triton is not None and self.flags.use_proj:
            return self.triton.fused_rmsnorm(h, norm.weight, norm.eps)
        return norm(h)

    def _lang_attention(
        self,
        attn: Any,
        lin: _TextBlockLinears,
        l_norm: Any,
        bsz: int,
        seq: int,
        meta: _VlmMeta,
        *,
        do_text_q: bool,
    ) -> torch.Tensor:
        if self.flags.use_proj:
            qkv = self._call_linear(lin.qkv, l_norm)
            if self.triton is not None and self.flags.use_rope:
                q, k, v = self.triton.fused_qkv_qknorm_rope_bhsd(
                    qkv,
                    attn.q_norm.weight,
                    attn.k_norm.weight,
                    meta.l_cos,
                    meta.l_sin,
                    attn.num_heads,
                    attn.num_kv_heads,
                    attn.head_dim,
                    attn.q_norm.eps,
                )
            else:
                qw = attn.num_heads * attn.head_dim
                kvw = attn.num_kv_heads * attn.head_dim
                q_raw, k_raw, v_raw = qkv.split((qw, kvw, kvw), dim=-1)
                q = attn.q_norm(
                    q_raw.view(bsz, seq, attn.num_heads, attn.head_dim)
                ).transpose(1, 2)
                k = attn.k_norm(
                    k_raw.view(bsz, seq, attn.num_kv_heads, attn.head_dim)
                ).transpose(1, 2)
                v = v_raw.view(bsz, seq, attn.num_kv_heads, attn.head_dim).transpose(
                    1, 2
                )
                q, k = _apply_rope_ref(
                    q, k, meta.l_cos.unsqueeze(1), meta.l_sin.unsqueeze(1)
                )
            ao = F.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                enable_gqa=(attn.num_heads != attn.num_kv_heads),
            )
            if do_text_q and self.quant is not None:
                return self._call_linear(lin.o_proj, self.quant.prepare_bhsd(ao))
            return lin.o_proj(ao.transpose(1, 2).reshape(bsz, seq, -1))

        q_m, k_m, v_m = lin.qkv
        q = attn.q_norm(
            q_m(l_norm).view(bsz, seq, attn.num_heads, attn.head_dim)
        ).transpose(1, 2)
        k = attn.k_norm(
            k_m(l_norm).view(bsz, seq, attn.num_kv_heads, attn.head_dim)
        ).transpose(1, 2)
        v = v_m(l_norm).view(bsz, seq, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
        q, k = _apply_rope_ref(q, k, meta.l_cos.unsqueeze(1), meta.l_sin.unsqueeze(1))
        ao = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            enable_gqa=(attn.num_heads != attn.num_kv_heads),
        )
        return lin.o_proj(ao.transpose(1, 2).reshape(bsz, seq, -1))

    def _run_lang_body(
        self,
        image_embeds: torch.Tensor,
        deepstack: tuple[torch.Tensor, ...],
        meta: _VlmMeta,
    ) -> torch.Tensor:
        lang = self.model.language_model
        base = meta.base_embeds
        if meta.img_slice is not None:
            v0, v1 = meta.img_slice
            h = base.clone()
            h[:, v0:v1, :] = image_embeds.to(base.dtype).unsqueeze(0)
        else:
            h = base.index_copy(
                1, meta.visual_idx, image_embeds.to(base.dtype).unsqueeze(0)
            )

        bsz, seq, _ = h.shape
        n_ll = len(lang.layers)
        do_text_q = (
            self.flags.quant_text and self.quant is not None and self.is_cuda_bf16
        )
        do_rms_q = do_text_q and self.flags.use_rmsnorm_q
        do_act_q = do_text_q and self.flags.use_act_q

        l_norm = self._lang_norm(h, lang.layers[0].input_layernorm, do_rms_q=do_rms_q)
        for j, (layer, lin) in enumerate(zip(lang.layers, self.text_linears)):
            attn_proj = self._lang_attention(
                layer.self_attn, lin, l_norm, bsz, seq, meta, do_text_q=do_text_q
            )
            if do_rms_q and self.flags.use_proj and self.quant is not None:
                h, mlp_in = self.quant.prepare_residual_rmsnorm(
                    h,
                    attn_proj,
                    layer.post_attention_layernorm.weight,
                    eps=layer.post_attention_layernorm.eps,
                )
                gu = self._call_linear(lin.gate_up, mlp_in)
                if do_act_q:
                    half = gu.shape[-1] // 2
                    packed_act = self.quant.prepare_silu_mul(
                        gu[..., :half], gu[..., half:]
                    )
                    mlp_out = self._call_linear(lin.down_proj, packed_act)
                elif self.triton is not None:
                    mlp_out = lin.down_proj(self.triton.fused_swiglu_merged(gu))
                else:
                    g, u = gu.chunk(2, dim=-1)
                    mlp_out = lin.down_proj(F.silu(g) * u)
            elif self.triton is not None and self.flags.use_proj:
                h, mlp_in = self.triton.fused_residual_rmsnorm(
                    attn_proj,
                    h,
                    layer.post_attention_layernorm.weight,
                    layer.post_attention_layernorm.eps,
                )
                mlp_out = lin.down_proj(
                    self.triton.fused_swiglu_merged(lin.gate_up(mlp_in))
                )
            else:
                h = h + attn_proj
                mlp_in = layer.post_attention_layernorm(h)
                if self.flags.use_proj:
                    g, u = lin.gate_up(mlp_in).chunk(2, dim=-1)
                    mlp_out = lin.down_proj(F.silu(g) * u)
                else:
                    g_m, u_m = lin.gate_up
                    mlp_out = lin.down_proj(F.silu(g_m(mlp_in)) * u_m(mlp_in))

            if j < len(deepstack):
                h = h + mlp_out
                ds_add = deepstack[j].to(h.dtype).unsqueeze(0)
                if meta.img_slice is not None:
                    v0, v1 = meta.img_slice
                    h[:, v0:v1, :].add_(ds_add)
                else:
                    h = h.index_copy(
                        1,
                        meta.visual_idx,
                        h.index_select(1, meta.visual_idx) + ds_add,
                    )
                if j + 1 < n_ll:
                    l_norm = self._lang_norm(
                        h, lang.layers[j + 1].input_layernorm, do_rms_q=do_rms_q
                    )
            elif j + 1 < n_ll:
                nl = lang.layers[j + 1]
                if do_rms_q and self.flags.use_proj and self.quant is not None:
                    h, l_norm = self.quant.prepare_residual_rmsnorm(
                        h,
                        mlp_out,
                        nl.input_layernorm.weight,
                        eps=nl.input_layernorm.eps,
                    )
                elif self.triton is not None and self.flags.use_proj:
                    h, l_norm = self.triton.fused_residual_rmsnorm(
                        mlp_out, h, nl.input_layernorm.weight, nl.input_layernorm.eps
                    )
                else:
                    h = h + mlp_out
                    l_norm = nl.input_layernorm(h)
            else:
                h = h + mlp_out
        return h

    def _run_derived_vl(
        self, vl_raw: torch.Tensor, image_mask: torch.Tensor
    ) -> _DerivedVLState:
        do_dit_q = self.flags.quant_dit and self.quant is not None and self.is_cuda_bf16
        do_ln_q = do_dit_q and self.flags.use_rmsnorm_q
        do_act_q = do_dit_q and self.flags.use_act_q

        x = self.model.vlln(vl_raw)
        bsz, seq, dim = x.shape
        blocks = self.model.vl_self_attention
        if blocks:
            n0 = blocks[0].norm1
            h_norm: Any = (
                self.quant.prepare_layernorm(x, n0.weight, n0.bias, eps=n0.eps)
                if do_ln_q and self.quant is not None and n0.weight is not None
                else n0(x)
            )
            for i, (blk, lin) in enumerate(zip(blocks, self.vlsa_linears)):
                if self.flags.use_proj:
                    qkv = self._call_linear(lin.qkv, h_norm)
                    if self.triton is not None:
                        q, k, v = self.triton.fused_qkv_split_bhsd_any(
                            qkv, blk.heads, blk.head_dim
                        )
                    else:
                        q, k, v = (
                            qkv.view(bsz, seq, 3, blk.heads, blk.head_dim)
                            .permute(2, 0, 3, 1, 4)
                            .unbind(0)
                        )
                else:
                    q_m, k_m, v_m = lin.qkv
                    q = (
                        q_m(h_norm)
                        .view(bsz, seq, blk.heads, blk.head_dim)
                        .transpose(1, 2)
                    )
                    k = (
                        k_m(h_norm)
                        .view(bsz, seq, blk.heads, blk.head_dim)
                        .transpose(1, 2)
                    )
                    v = (
                        v_m(h_norm)
                        .view(bsz, seq, blk.heads, blk.head_dim)
                        .transpose(1, 2)
                    )

                y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                attn_out = (
                    self._call_linear(lin.out_proj, self.quant.prepare_bhsd(y))
                    if do_dit_q and self.quant is not None
                    else lin.out_proj(y.transpose(1, 2).reshape(bsz, seq, dim))
                )
                if do_ln_q and self.quant is not None and blk.norm3.weight is not None:
                    x = x + attn_out
                    h3 = self.quant.prepare_layernorm(
                        x, blk.norm3.weight, blk.norm3.bias, eps=blk.norm3.eps
                    )
                    ff_out = self._run_gelu_linear(
                        lin.ff_out,
                        self._call_linear(lin.ff_in, h3),
                        approximate="tanh",
                        use_act_q=do_act_q,
                    )
                elif self.triton is not None and self.flags.use_proj:
                    x, h3 = self.triton.fused_residual_layernorm(
                        attn_out, x, blk.norm3.eps, blk.norm3.weight, blk.norm3.bias
                    )
                    ff_out = self._run_gelu_linear(
                        lin.ff_out,
                        lin.ff_in(h3),
                        approximate="tanh",
                        use_act_q=do_act_q,
                    )
                else:
                    x = x + attn_out
                    ff_out = lin.ff_out(
                        F.gelu(lin.ff_in(blk.norm3(x)), approximate="tanh")
                    )

                if i + 1 < len(blocks):
                    nb = blocks[i + 1]
                    if (
                        do_ln_q
                        and self.quant is not None
                        and nb.norm1.weight is not None
                    ):
                        x = x + ff_out
                        h_norm = self.quant.prepare_layernorm(
                            x, nb.norm1.weight, nb.norm1.bias, eps=nb.norm1.eps
                        )
                    elif self.triton is not None and self.flags.use_proj:
                        x, h_norm = self.triton.fused_residual_layernorm(
                            ff_out, x, nb.norm1.eps, nb.norm1.weight, nb.norm1.bias
                        )
                    else:
                        x = x + ff_out
                        h_norm = nb.norm1(x)
                else:
                    x = x + ff_out

        vl_proc = x
        heads_dit = self.model.cfg.dit_num_heads
        neg_inf = float("-inf")
        im_mask = (
            torch.where(image_mask, 0.0, neg_inf)
            .to(vl_proc.dtype)[:, None, None, :]
            .expand(bsz, heads_dit, 1, seq)
            .contiguous()
        )
        nm_mask = (
            torch.where(~image_mask, 0.0, neg_inf)
            .to(vl_proc.dtype)[:, None, None, :]
            .expand(bsz, heads_dit, 1, seq)
            .contiguous()
        )
        vl_kv_in: Any = (
            self.quant.prepare_raw(vl_proc)
            if do_dit_q and self.quant is not None
            else vl_proc
        )
        ks: list[torch.Tensor] = []
        vs: list[torch.Tensor] = []
        for blk, lin in zip(self.model.dit.transformer_blocks, self.dit_linears):
            if not blk.is_cross:
                continue
            _q_m, kv_m = lin.qkv
            if self.flags.use_proj:
                kv = self._call_linear(kv_m, vl_kv_in)
                if self.triton is not None:
                    k, v = self.triton.fused_kv_split_bhsd_any(
                        kv, blk.heads, blk.head_dim
                    )
                else:
                    k, v = (
                        kv.view(bsz, seq, 2, blk.heads, blk.head_dim)
                        .permute(2, 0, 3, 1, 4)
                        .unbind(0)
                    )
            else:
                k_m, v_m = kv_m
                k = (
                    self._call_linear(k_m, vl_kv_in)
                    .view(bsz, seq, blk.heads, blk.head_dim)
                    .transpose(1, 2)
                )
                v = (
                    self._call_linear(v_m, vl_kv_in)
                    .view(bsz, seq, blk.heads, blk.head_dim)
                    .transpose(1, 2)
                )
            ks.append(k)
            vs.append(v)
        return _DerivedVLState(
            vl_proc=vl_proc,
            im_mask=im_mask,
            nm_mask=nm_mask,
            ks=tuple(ks),
            vs=tuple(vs),
        )

    def _encode_state_action(
        self,
        state: torch.Tensor,
        embodiment_id: torch.Tensor,
        buf: torch.Tensor,
        t_disc: torch.Tensor,
        emb_slice: _EmbodimentSlice | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if emb_slice is not None and state.shape[0] == 1:
            se1_w, se1_b = emb_slice.se1
            se2_w, se2_b = emb_slice.se2
            state_features = F.linear(
                F.relu(F.linear(state.view(1, 1, -1), se1_w, se1_b)), se2_w, se2_b
            )
            ae1_w, ae1_b = emb_slice.ae1
            ae2_w, ae2_b = emb_slice.ae2
            ae3_w, ae3_b = emb_slice.ae3
            a_emb = F.linear(buf, ae1_w, ae1_b)
            freqs = t_disc.float().unsqueeze(-1) * emb_slice.inv_freq
            tau_emb = torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1).to(
                dtype=a_emb.dtype
            )
            action_features = F.linear(
                F.silu(F.linear(torch.cat([a_emb, tau_emb], dim=-1), ae2_w, ae2_b)),
                ae3_w,
                ae3_b,
            )
            return state_features, action_features
        bsz = state.shape[0]
        return (
            self.model.state_encoder(state.view(bsz, 1, -1), embodiment_id),
            self.model.action_encoder(buf, t_disc, embodiment_id),
        )

    def _run_dit_body(
        self,
        state: torch.Tensor,
        embodiment_id: torch.Tensor,
        buf: torch.Tensor,
        buf_t: torch.Tensor,
        new_noise: torch.Tensor,
        im_mask: torch.Tensor,
        nm_mask: torch.Tensor,
        ks: tuple[torch.Tensor, ...],
        vs: tuple[torch.Tensor, ...],
        emb_slice: _EmbodimentSlice | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.model.cfg
        bsz = state.shape[0]
        t_len = cfg.action_horizon
        s = cfg.slide_steps
        target_per_p, pos_embs = self._get_stream_table(state.device, buf.dtype)

        dt_per_pos = (target_per_p - buf_t).clamp(min=0)
        t_disc = (
            (buf_t / cfg.noise_s * cfg.num_timestep_buckets)
            .long()
            .clamp(0, cfg.num_timestep_buckets - 1)
        )
        state_features, action_features = self._encode_state_action(
            state, embodiment_id, buf, t_disc, emb_slice
        )
        sa_embs = torch.cat((state_features, action_features + pos_embs), dim=1)
        dit_t = torch.cat(
            [torch.zeros((bsz, 1), dtype=t_disc.dtype, device=state.device), t_disc],
            dim=1,
        )

        dit = self.model.dit
        activated = F.silu(dit.timestep_encoder(dit_t))
        do_dit_q = self.flags.quant_dit and self.quant is not None and self.is_cuda_bf16
        do_mod_q = do_dit_q and self.flags.use_mod_q
        do_ln_q = (
            do_dit_q
            and self.flags.use_rmsnorm_q
            and self.quant is not None
            and self.quant.supports_non_affine_layernorm
        )
        do_act_q = do_dit_q and self.flags.use_act_q
        act_in: Any = (
            self.quant.prepare_raw(activated)
            if do_dit_q and self.quant is not None
            else activated
        )

        x = sa_embs.contiguous()
        t_total, dim = x.shape[1], x.shape[2]
        cross_pos = 0
        for idx, (blk, lin) in enumerate(zip(dit.transformer_blocks, self.dit_linears)):
            scale, shift = self._call_linear(lin.adaln, act_in).chunk(2, dim=-1)
            if (
                do_mod_q
                and self.flags.use_proj
                and scale.shape[1] == 1
                and self.quant is not None
            ):
                normed: Any = self.quant.prepare_norm_modulation(
                    x, scale, shift, eps=blk.norm1_norm.eps
                )
            elif self.triton is not None and self.flags.use_mod:
                normed = self.triton.fused_layernorm_modulation(
                    x, scale, shift, blk.norm1_norm.eps
                )
            else:
                normed = blk.norm1_norm(x) * (1.0 + scale) + shift

            if blk.is_cross:
                q_m, _kv_m = lin.qkv
                q = (
                    self._call_linear(q_m, normed)
                    .view(bsz, t_total, blk.heads, blk.head_dim)
                    .transpose(1, 2)
                )
                mask = nm_mask if idx % (2 * dit.attend_text_every_n) == 0 else im_mask
                y = F.scaled_dot_product_attention(
                    q, ks[cross_pos], vs[cross_pos], attn_mask=mask, is_causal=False
                )
                cross_pos += 1
            else:
                if self.flags.use_proj:
                    qkv = self._call_linear(lin.qkv, normed)
                    if self.triton is not None:
                        q, k, v = self.triton.fused_qkv_split_bhsd_any(
                            qkv, blk.heads, blk.head_dim
                        )
                    else:
                        q, k, v = (
                            qkv.view(bsz, t_total, 3, blk.heads, blk.head_dim)
                            .permute(2, 0, 3, 1, 4)
                            .unbind(0)
                        )
                else:
                    q_m, k_m, v_m = lin.qkv
                    q = (
                        q_m(normed)
                        .view(bsz, t_total, blk.heads, blk.head_dim)
                        .transpose(1, 2)
                    )
                    k = (
                        k_m(normed)
                        .view(bsz, t_total, blk.heads, blk.head_dim)
                        .transpose(1, 2)
                    )
                    v = (
                        v_m(normed)
                        .view(bsz, t_total, blk.heads, blk.head_dim)
                        .transpose(1, 2)
                    )
                y = F.scaled_dot_product_attention(q, k, v, is_causal=False)

            attn_out = (
                self._call_linear(lin.out_proj, self.quant.prepare_bhsd(y))
                if do_dit_q and self.quant is not None
                else lin.out_proj(y.transpose(1, 2).reshape(bsz, t_total, dim))
            )
            if do_ln_q and self.quant is not None:
                x = x + attn_out
                h3 = self.quant.prepare_layernorm(x, None, None, eps=blk.norm3.eps)
                ff_out = self._run_gelu_linear(
                    lin.ff_out,
                    self._call_linear(lin.ff_in, h3),
                    approximate="tanh",
                    use_act_q=do_act_q,
                )
            elif self.triton is not None and self.flags.use_proj:
                x, h3 = self.triton.fused_residual_layernorm(attn_out, x, blk.norm3.eps)
                ff_out = self._run_gelu_linear(
                    lin.ff_out,
                    lin.ff_in(h3),
                    approximate="tanh",
                    use_act_q=do_act_q,
                )
            else:
                x = x + attn_out
                ff_out = lin.ff_out(F.gelu(lin.ff_in(blk.norm3(x)), approximate="tanh"))
            x = x + ff_out

        shift_out, scale_out = self._call_linear(self.dit_proj_out_1, act_in).chunk(
            2, dim=-1
        )
        if self.triton is not None and self.flags.use_mod:
            x = self.triton.fused_layernorm_modulation(
                x, scale_out, shift_out, dit.norm_out.eps
            )
        else:
            x = dit.norm_out(x) * (1.0 + scale_out) + shift_out
        model_out = dit.proj_out_2(x)

        if emb_slice is not None and bsz == 1:
            ad1_w, ad1_b = emb_slice.ad1
            ad2_w, ad2_b = emb_slice.ad2
            pred = F.linear(F.relu(F.linear(model_out, ad1_w, ad1_b)), ad2_w, ad2_b)
        else:
            pred = self.model.action_decoder(model_out, embodiment_id)
        velocity = pred[:, -t_len:]
        step = dt_per_pos.to(velocity.dtype)
        next_buf = buf + step.unsqueeze(-1) * velocity
        next_buf_t = buf_t + step
        shifted_buf = torch.cat([next_buf[:, s:], new_noise], dim=1)
        shifted_buf_t = torch.cat(
            [
                next_buf_t[:, s:],
                torch.zeros((bsz, s), device=state.device, dtype=buf_t.dtype),
            ],
            dim=1,
        )
        return next_buf, shifted_buf, shifted_buf_t

    # ------------------------------------------------------------------
    # CUDA Graph helpers & patched model entrypoints
    # ------------------------------------------------------------------

    def _capture_graph(
        self, fn: Callable[[], Any], dev: torch.device
    ) -> tuple[Any, Any]:
        cur = torch.cuda.current_stream(dev)
        cap = torch.cuda.Stream(device=dev)
        cap.wait_stream(cur)
        with torch.cuda.stream(cap):
            for _ in range(3):
                fn()
        cur.wait_stream(cap)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap):
            out = fn()
        cur.wait_stream(cap)
        self.report["graph_captures"] += 1
        return graph, out

    def encode_vlm(
        self,
        _model: Any,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        visual_idx: torch.Tensor,
        *,
        stage_events: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        dev = pixel_values.device
        dtype = pixel_values.dtype
        mkey, meta = self._get_vlm_meta(input_ids, visual_idx, dev, dtype)

        if self.flags.use_graph and dev.type == "cuda":
            vkey = (mkey, tuple(pixel_values.shape), dtype)
            if vkey not in self.vision_graphs:
                s_px = pixel_values.detach().clone()
                vg, vout = self._capture_graph(
                    lambda: self._run_vision_body(s_px, meta), dev
                )
                self.vision_graphs[vkey] = (vg, s_px, vout)
            vg, s_px, (s_img, s_ds) = self.vision_graphs[vkey]

            if vkey not in self.lang_graphs:
                lg, lout = self._capture_graph(
                    lambda: self._run_lang_body(s_img, s_ds, meta), dev
                )
                self.lang_graphs[vkey] = (lg, lout)
            lg, s_vl = self.lang_graphs[vkey]

            if stage_events is not None:
                stage_events["start"].record()
            s_px.copy_(pixel_values)
            vg.replay()
            if stage_events is not None:
                stage_events["vision_end"].record()
            lg.replay()
            if stage_events is not None:
                stage_events["language_end"].record()
            self.report["graph_replays"] += 2
            return s_vl.clone()

        if stage_events is not None:
            stage_events["start"].record()
        img_emb, ds = self._run_vision_body(pixel_values, meta)
        if stage_events is not None:
            stage_events["vision_end"].record()
        vl_raw = self._run_lang_body(img_emb, ds, meta)
        if stage_events is not None:
            stage_events["language_end"].record()
        return vl_raw

    def _get_derived(
        self, vl_raw: torch.Tensor, image_mask: torch.Tensor
    ) -> tuple[tuple[int, tuple[int, ...], int], _DerivedVLState]:
        sig = (vl_raw.data_ptr(), tuple(vl_raw.shape), image_mask.data_ptr())
        if (
            self.flags.use_cache
            and self.derived_sig == sig
            and self.derived_val is not None
        ):
            self.report["derived_hits"] += 1
            return sig, self.derived_val
        self.report["derived_misses"] += 1
        dev = vl_raw.device
        if self.flags.use_graph and dev.type == "cuda":
            dkey = (tuple(vl_raw.shape), vl_raw.dtype)
            if dkey not in self.derived_graphs:
                s_vl = vl_raw.detach().clone()
                s_im = image_mask.detach().clone()
                dg, dout = self._capture_graph(
                    lambda: self._run_derived_vl(s_vl, s_im), dev
                )
                self.derived_graphs[dkey] = (dg, s_vl, s_im, dout)
            dg, s_vl, s_im, dout = self.derived_graphs[dkey]
            s_vl.copy_(vl_raw)
            s_im.copy_(image_mask)
            dg.replay()
            self.report["graph_replays"] += 1
            out = dout
        else:
            out = self._run_derived_vl(vl_raw, image_mask)
        if self.flags.use_cache:
            self.derived_sig = sig
            self.derived_val = out
        return sig, out

    def step_streaming_dit(
        self,
        _model: Any,
        vl_raw: torch.Tensor,
        image_mask: torch.Tensor,
        state: torch.Tensor,
        embodiment_id: torch.Tensor,
        stream_buf: torch.Tensor,
        stream_buf_t: torch.Tensor,
        new_noise: torch.Tensor,
        *,
        stage_events: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sig, derived = self._get_derived(vl_raw, image_mask)
        bsz = state.shape[0]
        emb_id_int = (
            int(embodiment_id[0].item()) if (self.flags.use_proj and bsz == 1) else None
        )
        emb_slice = self._get_emb_slice(emb_id_int) if emb_id_int is not None else None
        dev = state.device

        if self.flags.use_graph and dev.type == "cuda":
            gkey = (tuple(state.shape), tuple(vl_raw.shape), emb_id_int)
            if gkey not in self.dit_graphs:
                s_state = state.detach().clone()
                s_emb = embodiment_id.detach().clone()
                s_buf = stream_buf.detach().clone()
                s_buft = stream_buf_t.detach().clone()
                s_noise = new_noise.detach().clone()
                s_im = derived.im_mask.detach().clone()
                s_nm = derived.nm_mask.detach().clone()
                s_ks = tuple(k.detach().clone() for k in derived.ks)
                s_vs = tuple(v.detach().clone() for v in derived.vs)
                dg, dout = self._capture_graph(
                    lambda: self._run_dit_body(
                        s_state,
                        s_emb,
                        s_buf,
                        s_buft,
                        s_noise,
                        s_im,
                        s_nm,
                        s_ks,
                        s_vs,
                        emb_slice,
                    ),
                    dev,
                )
                self.dit_graphs[gkey] = _DitGraphEntry(
                    graph=dg,
                    state=s_state,
                    emb=s_emb,
                    buf=s_buf,
                    buft=s_buft,
                    noise=s_noise,
                    im=s_im,
                    nm=s_nm,
                    ks=s_ks,
                    vs=s_vs,
                    out=dout,
                )
            entry = self.dit_graphs[gkey]
            if entry.vl_sig != sig:
                entry.im.copy_(derived.im_mask)
                entry.nm.copy_(derived.nm_mask)
                for dst, src in zip(entry.ks, derived.ks):
                    dst.copy_(src)
                for dst, src in zip(entry.vs, derived.vs):
                    dst.copy_(src)
                entry.vl_sig = sig
            entry.state.copy_(state)
            if emb_slice is None:
                entry.emb.copy_(embodiment_id)
            entry.buf.copy_(stream_buf)
            entry.buft.copy_(stream_buf_t)
            entry.noise.copy_(new_noise)
            entry.graph.replay()
            self.report["graph_replays"] += 1
            if stage_events is not None:
                stage_events["end"].record()
            return entry.out

        out = self._run_dit_body(
            state,
            embodiment_id,
            stream_buf,
            stream_buf_t,
            new_noise,
            derived.im_mask,
            derived.nm_mask,
            derived.ks,
            derived.vs,
            emb_slice,
        )
        if stage_events is not None:
            stage_events["end"].record()
        return out

    def clear_caches(self) -> None:
        self.meta_cache.clear()
        self.derived_sig = None
        self.derived_val = None
        self.emb_slices.clear()
        self.stream_tables.clear()
        self.vision_graphs.clear()
        self.lang_graphs.clear()
        self.derived_graphs.clear()
        self.dit_graphs.clear()


@contextmanager
def optimize_pir2(model: Any, config: OptimizationConfig) -> Iterator[dict[str, Any]]:
    """Apply opt-in lossless BF16 and/or quantized optimizations to a PiR2Model."""
    config.validate_for_model("pir2")
    if set(config.enabled) - set(MODEL_SWITCHES["pir2"]):
        raise ValueError("Unsupported piR2 optimization switch")
    if model.training:
        raise ValueError("piR2 optimizations are inference-only")

    runtime = _PiR2Runtime(model, config)
    patches = Patches()
    f = runtime.flags
    if any(
        (
            f.use_proj,
            f.use_cache,
            f.use_rope,
            f.use_mod,
            f.use_graph,
            runtime.quant is not None,
        )
    ):
        patches.bind(model, "encode_vlm", runtime.encode_vlm)
        patches.bind(model, "step_streaming_dit", runtime.step_streaming_dit)

    try:
        yield runtime.report
    finally:
        patches.restore()
        runtime.clear_caches()
