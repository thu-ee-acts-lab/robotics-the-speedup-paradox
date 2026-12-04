"""Zero-blind-spot opt-in inference optimizations for standalone Psi0 models.

Applies the 4 universal fusion rules across all 3 stages (Vision, Language, Action DiT):
- Rule 1 (GEMM-In):
  - Vision: `prepare_layernorm_quant` (24 blocks + 4 PatchMergers) & `forward_gelu`
  - Language: `prepare_rmsnorm_quant`, `prepare_residual_rmsnorm_quant`,
    `prepare_silu_mul_quant` (BF16 lossless: `fused_residual_rmsnorm`, `fused_swiglu`)
  - Action DiT: `prepare_norm_modulation`, `prepare_residual_norm_modulation`
    (4 ops -> 1 kernel on every residual+LayerNorm+AdaLN+Quant boundary) & `forward_gelu`
- Rule 2 (Fan-Out & Layout):
  - Packed Language QKV & Gate+Up, packed Action DiT QKV (with block-5 obs Q trimmed),
    selectable hardware-aware scopes (`vision`, `text`, `dit_obs`, `dit`)
  - Zero-copy Triton attention prep: `fused_qkv_rope_bhsd` (Vision),
    `fused_qkv_rmsnorm_rope_gqa_bhsd` + native `enable_gqa=True` SDPA (Language, zero
    `repeat_interleave`), `fused_joint_qkv_bhsd` (Action DiT, zero `torch.cat`)
- Rule 3 (GEMM-Out):
  - CUTLASS INT8/INT4 EVT epilogue (`bias` / `biasless`) and Blackwell FP8/MXFP8/NVFP4
- Rule 4 (Cross-Step Reuse & Graphs):
  - Precomputed 10-step AdaLN time table (`condition_cache`) + per-stage CUDA Graphs
    (`Vision`, `Language`, `Action DiT`) preserving exact stage CUDA events.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Protocol, Sequence, runtime_checkable

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - CPU-only contract CI without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .config import MODEL_SWITCHES, OptimizationConfig
from .patching import Patches


# ---------------------------------------------------------------------------
# Explicit interfaces & init-time resolved quantization/kernel backends
# ---------------------------------------------------------------------------


@runtime_checkable
class _SwiGluLinearProtocol(Protocol):
    def forward_swiglu(
        self, gate_up: torch.Tensor, split_size: int
    ) -> torch.Tensor: ...


class _Psi0QuantBackend(ABC):
    """Hardware quantization strategy resolved once at context initialization."""

    @abstractmethod
    def quantize_linear(
        self, module: nn.Linear, *, role: str, target_name: str
    ) -> nn.Module: ...

    @abstractmethod
    def call_linear(self, linear: nn.Module, x: Any) -> torch.Tensor: ...

    @abstractmethod
    def prepare_layernorm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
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
    def call_merged_swiglu(
        self, down_proj: nn.Module, gate_up: torch.Tensor
    ) -> torch.Tensor: ...

    @abstractmethod
    def prepare_bhsd(
        self,
        y: torch.Tensor,
        *,
        t_start: int = 0,
        t_len: int | None = None,
        squeeze_batch: bool = False,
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

    @abstractmethod
    def prepare_residual_norm_modulation(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        gate: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        *,
        eps: float,
    ) -> tuple[torch.Tensor, Any]: ...


class _IntegerQuantBackend(_Psi0QuantBackend):
    """Ampere/Ada CUTLASS INT8/INT4 backend resolved once at init."""

    def __init__(
        self, *, bits: int, tactic: int, pack_reuse: bool, biasless: bool
    ) -> None:
        from robotics_kernels.ampere_ada import integer, modulation, prequant

        self._bits = bits
        self._tactic = tactic
        self._pack_reuse = pack_reuse
        self._biasless = biasless
        self._linear_cls = integer.IntegerLinear
        self._packed_cls = integer.PackedActivation
        self._multi_packed_cls = modulation.PackedActivations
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

    def prepare_layernorm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        eps: float,
    ) -> Any:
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

    def call_merged_swiglu(
        self, down_proj: nn.Module, gate_up: torch.Tensor
    ) -> torch.Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        return down_proj.forward_packed(self.prepare_silu_mul(gate, up))

    def prepare_bhsd(
        self,
        y: torch.Tensor,
        *,
        t_start: int = 0,
        t_len: int | None = None,
        squeeze_batch: bool = False,
    ) -> Any:
        return self._prequant.prepare_bhsd_quant(
            y,
            self._bits,
            t_start=t_start,
            t_len=t_len,
            squeeze_batch=squeeze_batch,
        )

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

    def prepare_residual_norm_modulation(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        gate: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        *,
        eps: float,
    ) -> tuple[torch.Tensor, Any]:
        return self._modulation.prepare_residual_norm_modulation(
            x, y.contiguous(), gate, scale, shift, self._bits, eps=eps
        )


class _BlackwellFpQuantBackend(_Psi0QuantBackend):
    """Blackwell / Jetson AGX Thor CUTLASS FP8/MXFP8/NVFP4 backend."""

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

    def prepare_layernorm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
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

    def call_merged_swiglu(
        self, down_proj: nn.Module, gate_up: torch.Tensor
    ) -> torch.Tensor:
        if self._precision == "fp4" and isinstance(down_proj, _SwiGluLinearProtocol):
            return down_proj.forward_swiglu(gate_up, gate_up.shape[-1] // 2)
        gate, up = gate_up.chunk(2, dim=-1)
        return down_proj.forward_packed(self.prepare_silu_mul(gate, up))

    def prepare_bhsd(
        self,
        y: torch.Tensor,
        *,
        t_start: int = 0,
        t_len: int | None = None,
        squeeze_batch: bool = False,
    ) -> Any:
        return self._prequant.prepare_bhsd_quant(
            y,
            self._precision,
            t_start=t_start,
            t_len=t_len,
            squeeze_batch=squeeze_batch,
        )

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

    def prepare_residual_norm_modulation(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        gate: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        *,
        eps: float,
    ) -> tuple[torch.Tensor, Any]:
        return self._prequant.prepare_residual_norm_modulation(
            x, y.contiguous(), gate, scale, shift, self._precision, eps=eps
        )


@dataclass(frozen=True)
class _Psi0Kernels:
    modulate: Callable[..., torch.Tensor] | None = None
    gated_residual: Callable[..., torch.Tensor] | None = None
    fused_qkv_rope_bhsd: Callable[..., Any] | None = None
    fused_qkv_rmsnorm_rope_gqa_bhsd: Callable[..., Any] | None = None
    fused_swiglu: Callable[..., torch.Tensor] | None = None
    fused_residual_rmsnorm: Callable[..., Any] | None = None
    fused_joint_qkv_bhsd: Callable[..., Any] | None = None


def _resolve_quant_backend(
    config: OptimizationConfig, *, pack_reuse: bool, biasless: bool
) -> _Psi0QuantBackend | None:
    if config.precision in ("int8", "int4"):
        return _IntegerQuantBackend(
            bits=8 if config.precision == "int8" else 4,
            tactic=config.tactic,
            pack_reuse=pack_reuse,
            biasless=biasless,
        )
    if config.precision in ("fp8", "fp4"):
        return _BlackwellFpQuantBackend(precision=config.precision)
    if config.precision == "bf16":
        return None
    raise ValueError(f"Unsupported Psi0 quantization precision: {config.precision!r}")


def _load_psi0_kernels() -> _Psi0Kernels:
    try:
        from robotics_kernels.common import fused, psi_fused
    except ImportError:
        return _Psi0Kernels()
    return _Psi0Kernels(
        modulate=fused.modulate,
        gated_residual=fused.gated_residual,
        fused_qkv_rope_bhsd=psi_fused.fused_qkv_rope_bhsd,
        fused_qkv_rmsnorm_rope_gqa_bhsd=psi_fused.fused_qkv_rmsnorm_rope_gqa_bhsd,
        fused_swiglu=psi_fused.fused_swiglu,
        fused_residual_rmsnorm=psi_fused.fused_residual_rmsnorm,
        fused_joint_qkv_bhsd=psi_fused.fused_joint_qkv_bhsd,
    )


def _load_apply_rope() -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    from robotics_bench.models.psi0.modeling_psi0 import apply_rope

    return apply_rope


# ---------------------------------------------------------------------------
# Structured runtime flags, pure helpers & CUDA Graph helper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Psi0Flags:
    use_proj: bool
    use_time_cache: bool
    use_mod: bool
    use_res: bool
    use_rope: bool
    use_graph: bool
    use_rmsnorm_q: bool
    use_mod_q: bool
    use_act_q: bool
    quant_vision: bool
    quant_text: bool
    quant_dit_act: bool
    quant_dit_obs: bool


def _pack_linears(linears: Sequence[nn.Linear]) -> nn.Linear:
    first = linears[0]
    has_bias = first.bias is not None
    weight = torch.cat([m.weight.detach() for m in linears], dim=0)
    merged = nn.Linear(
        first.in_features,
        weight.shape[0],
        bias=has_bias,
        device=weight.device,
        dtype=weight.dtype,
    )
    merged.weight.data.copy_(weight)
    if has_bias:
        merged.bias.data.copy_(torch.cat([m.bias.detach() for m in linears], dim=0))
    return merged.eval()


def _capture_cuda_graph(fn: Callable[[], Any], device: torch.device) -> tuple[Any, Any]:
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        fn()
        fn()
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = fn()
    return graph, static_out


def _build_time_table(
    header: Any,
    steps: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    contiguous: bool,
) -> list[
    tuple[
        float,
        list[tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]],
        tuple[torch.Tensor, ...],
    ]
]:
    sigmas = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    timesteps = sigmas[:-1] * float(header.cfg.train_diffusion_steps)
    prep = []
    for idx in range(steps):
        dt = float((sigmas[idx + 1] - sigmas[idx]).item())
        emb = header.time_ins_embed(timesteps[idx : idx + 1])
        if emb.ndim == 2:
            emb = emb.unsqueeze(1)
        gates = []
        for blk in header.transformer_blocks:
            ag_chunks = blk.norm1_act.linear(blk.norm1_act.silu(emb)).chunk(6, dim=-1)
            ag = tuple(t.contiguous() for t in ag_chunks) if contiguous else ag_chunks
            obs_coded = blk.norm1_obs.silu(emb)
            if blk.context_pre_only:
                obs_coded = obs_coded.to(dtype)
            og_chunks = blk.norm1_obs.linear(obs_coded).chunk(
                2 if blk.context_pre_only else 6, dim=-1
            )
            og = tuple(t.contiguous() for t in og_chunks) if contiguous else og_chunks
            gates.append((ag, og))
        out_chunks = header.action_proj_out.adaLN_modulation(emb).chunk(2, dim=-1)
        out_gates = (
            tuple(t.contiguous() for t in out_chunks) if contiguous else out_chunks
        )
        prep.append((dt, gates, out_gates))
    return prep


# ---------------------------------------------------------------------------
# Cohesive Psi0 optimizer (zero closures inside loops, zero hot-path imports)
# ---------------------------------------------------------------------------


class _Psi0Optimizer:
    """Applies and manages opt-in Psi0 patches, caches, and CUDA Graphs."""

    def __init__(self, model: Any, config: OptimizationConfig) -> None:
        enabled = set(config.enabled)
        pack_reuse = "integer_pack_reuse" in enabled
        biasless = "integer_biasless" in enabled
        self.model = model
        self.config = config
        self.patches = Patches()
        self.quant = _resolve_quant_backend(
            config, pack_reuse=pack_reuse, biasless=biasless
        )
        scopes = set(config.scopes) if self.quant is not None else set()
        self.flags = _Psi0Flags(
            use_proj="projection_fusion" in enabled,
            use_time_cache="condition_cache" in enabled,
            use_mod="modulation" in enabled,
            use_res="gated_residual" in enabled,
            use_rope="rope" in enabled,
            use_graph="cuda_graph" in enabled,
            use_rmsnorm_q="rmsnorm_quant" in enabled,
            use_mod_q="modulation_quant" in enabled,
            use_act_q="activation_quant_fusion" in enabled,
            quant_vision="vision" in scopes,
            quant_text="text" in scopes,
            quant_dit_act="dit" in scopes,
            quant_dit_obs=("dit" in scopes or "dit_obs" in scopes),
        )
        self.kernels = _load_psi0_kernels()
        self.apply_rope = _load_apply_rope()
        self.time_tables: dict[tuple[int, torch.dtype, torch.device], Any] = {}
        self.vision_graphs: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self.language_graphs: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self.action_graphs: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self._orig_vision: Callable[..., Any] | None = None
        self._orig_language: Callable[..., Any] | None = None
        self._orig_action: Callable[..., Any] | None = None

        self.report: dict[str, Any] = {
            "switches": list(config.enabled),
            "precision": config.precision,
            "scopes": list(scopes),
            "tactic": config.tactic if config.precision in ("int8", "int4") else None,
            "quantized_counts": {"vision": 0, "text": 0, "dit_obs": 0, "dit_act": 0},
            "packed_projections": {"text_qkv": 0, "text_gate_up": 0, "dit_qkv": 0},
            "cuda_graphs": {"vision": 0, "language": 0, "action": 0},
        }

    # ------------------------------------------------------------------
    # Shared primitive helpers
    # ------------------------------------------------------------------

    def _call_linear(self, linear: nn.Module, x: Any) -> torch.Tensor:
        if self.quant is not None:
            return self.quant.call_linear(linear, x)
        return linear(x)

    def _modulate(
        self,
        x: torch.Tensor,
        norm: nn.Module,
        scale: torch.Tensor,
        shift: torch.Tensor,
        *,
        quant_mod: bool,
    ) -> Any:
        if quant_mod and self.quant is not None and x.is_cuda:
            return self.quant.prepare_norm_modulation(x, scale, shift, eps=norm.eps)
        y = norm(x)
        if self.flags.use_mod and self.kernels.modulate is not None and y.is_cuda:
            return self.kernels.modulate(y, scale, shift)
        return y * (1 + scale) + shift

    def _residual(
        self, x: torch.Tensor, y: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        if self.flags.use_res and self.kernels.gated_residual is not None and x.is_cuda:
            return self.kernels.gated_residual(x, y, gate)
        return x + gate * y

    def _residual_modulate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        gate: torch.Tensor,
        norm: nn.Module,
        scale: torch.Tensor,
        shift: torch.Tensor,
        *,
        quant_mod: bool,
    ) -> tuple[torch.Tensor, Any]:
        if quant_mod and self.quant is not None and x.is_cuda:
            return self.quant.prepare_residual_norm_modulation(
                x, y, gate, scale, shift, eps=norm.eps
            )
        res = self._residual(x, y, gate)
        return res, self._modulate(res, norm, scale, shift, quant_mod=False)

    # ------------------------------------------------------------------
    # Patch installation (decomposed by stage)
    # ------------------------------------------------------------------

    def install(self) -> None:
        if self.flags.use_proj:
            self._pack_projections()
        if self.quant is not None:
            self._quantize_scopes()
        self._bind_vision()
        self._bind_language()
        self._bind_action_dit()
        if self.flags.use_graph:
            self._bind_cuda_graphs()

    def _pack_projections(self) -> None:
        for layer in self.model.vlm.language_model.layers:
            attn = layer.self_attn
            qkv = _pack_linears((attn.q_proj, attn.k_proj, attn.v_proj))
            widths = (
                attn.q_proj.out_features,
                attn.k_proj.out_features,
                attn.v_proj.out_features,
            )
            self.patches.set(attn, "merged_qkv", qkv)
            self.patches.set(attn, "qkv_widths", widths)
            self.report["packed_projections"]["text_qkv"] += 1

            mlp = layer.mlp
            self.patches.set(
                mlp, "merged_gate_up", _pack_linears((mlp.gate_proj, mlp.up_proj))
            )
            self.report["packed_projections"]["text_gate_up"] += 1

        for block in self.model.action_header.transformer_blocks:
            attn = block.attn
            self.patches.set(
                attn, "merged_act_qkv", _pack_linears((attn.to_q, attn.to_k, attn.to_v))
            )
            if block.context_pre_only:
                self.patches.set(
                    attn,
                    "merged_obs_kv",
                    _pack_linears((attn.add_k_proj, attn.add_v_proj)),
                )
            else:
                self.patches.set(
                    attn,
                    "merged_obs_qkv",
                    _pack_linears((attn.add_q_proj, attn.add_k_proj, attn.add_v_proj)),
                )
            self.report["packed_projections"]["dit_qkv"] += 1

    def _replace_quant(
        self,
        parent: Any,
        attr: str,
        *,
        role: str,
        target_name: str,
        counter: str,
        inc: int = 1,
    ) -> None:
        assert self.quant is not None
        self.patches.set(
            parent,
            attr,
            self.quant.quantize_linear(
                getattr(parent, attr), role=role, target_name=target_name
            ),
        )
        self.report["quantized_counts"][counter] += inc

    def _quantize_scopes(self) -> None:
        f = self.flags
        if f.quant_vision:
            for b_idx, block in enumerate(self.model.vlm.visual.blocks):
                for parent, attr, role in (
                    (block.attn, "qkv", "attn_qkv"),
                    (block.attn, "proj", "attn_o"),
                    (block.mlp, "linear_fc1", "mlp_gate_up"),
                    (block.mlp, "linear_fc2", "mlp_down"),
                ):
                    self._replace_quant(
                        parent,
                        attr,
                        role=role,
                        target_name=f"vlm.visual.blocks.{b_idx}.{attr}",
                        counter="vision",
                    )
            mergers = (
                self.model.vlm.visual.merger,
                *self.model.vlm.visual.deepstack_merger_list,
            )
            for m_idx, merger in enumerate(mergers):
                for attr, role in (
                    ("linear_fc1", "mlp_gate_up"),
                    ("linear_fc2", "mlp_down"),
                ):
                    self._replace_quant(
                        merger,
                        attr,
                        role=role,
                        target_name=f"vlm.visual.merger.{m_idx}.{attr}",
                        counter="vision",
                    )

        if f.quant_text:
            for l_idx, layer in enumerate(self.model.vlm.language_model.layers):
                attn, mlp = layer.self_attn, layer.mlp
                if f.use_proj:
                    self._replace_quant(
                        attn,
                        "merged_qkv",
                        role="attn_qkv",
                        target_name=f"vlm.lang.{l_idx}.qkv",
                        counter="text",
                        inc=3,
                    )
                else:
                    for attr in ("q_proj", "k_proj", "v_proj"):
                        self._replace_quant(
                            attn,
                            attr,
                            role="attn_qkv",
                            target_name=f"vlm.lang.{l_idx}.{attr}",
                            counter="text",
                        )
                self._replace_quant(
                    attn,
                    "o_proj",
                    role="attn_o",
                    target_name=f"vlm.lang.{l_idx}.o_proj",
                    counter="text",
                )
                if f.use_proj:
                    self._replace_quant(
                        mlp,
                        "merged_gate_up",
                        role="mlp_gate_up",
                        target_name=f"vlm.lang.{l_idx}.gate_up",
                        counter="text",
                        inc=2,
                    )
                else:
                    for attr in ("gate_proj", "up_proj"):
                        self._replace_quant(
                            mlp,
                            attr,
                            role="mlp_gate_up",
                            target_name=f"vlm.lang.{l_idx}.{attr}",
                            counter="text",
                        )
                self._replace_quant(
                    mlp,
                    "down_proj",
                    role="mlp_down",
                    target_name=f"vlm.lang.{l_idx}.down_proj",
                    counter="text",
                )

        if f.quant_dit_act or f.quant_dit_obs:
            for b_idx, block in enumerate(self.model.action_header.transformer_blocks):
                attn = block.attn
                if f.quant_dit_act:
                    if f.use_proj:
                        self._replace_quant(
                            attn,
                            "merged_act_qkv",
                            role="dit_qkv",
                            target_name=f"dit.{b_idx}.act_qkv",
                            counter="dit_act",
                            inc=3,
                        )
                    else:
                        for attr in ("to_q", "to_k", "to_v"):
                            self._replace_quant(
                                attn,
                                attr,
                                role="dit_qkv",
                                target_name=f"dit.{b_idx}.{attr}",
                                counter="dit_act",
                            )
                    self._replace_quant(
                        attn,
                        "to_out",
                        role="dit_o",
                        target_name=f"dit.{b_idx}.to_out",
                        counter="dit_act",
                    )
                    for attr, role in (("fc1", "dit_fc1"), ("fc2", "dit_fc2")):
                        self._replace_quant(
                            block.ff_act,
                            attr,
                            role=role,
                            target_name=f"dit.{b_idx}.ff_act.{attr}",
                            counter="dit_act",
                        )
                if f.quant_dit_obs:
                    if f.use_proj:
                        if block.context_pre_only:
                            self._replace_quant(
                                attn,
                                "merged_obs_kv",
                                role="dit_qkv",
                                target_name=f"dit.{b_idx}.obs_kv",
                                counter="dit_obs",
                                inc=2,
                            )
                        else:
                            self._replace_quant(
                                attn,
                                "merged_obs_qkv",
                                role="dit_qkv",
                                target_name=f"dit.{b_idx}.obs_qkv",
                                counter="dit_obs",
                                inc=3,
                            )
                    else:
                        for attr in ("add_q_proj", "add_k_proj", "add_v_proj"):
                            self._replace_quant(
                                attn,
                                attr,
                                role="dit_qkv",
                                target_name=f"dit.{b_idx}.{attr}",
                                counter="dit_obs",
                            )
                    if attn.to_add_out is not None:
                        self._replace_quant(
                            attn,
                            "to_add_out",
                            role="dit_o",
                            target_name=f"dit.{b_idx}.to_add_out",
                            counter="dit_obs",
                        )
                    if block.ff_obs is not None:
                        for attr, role in (("fc1", "dit_fc1"), ("fc2", "dit_fc2")):
                            self._replace_quant(
                                block.ff_obs,
                                attr,
                                role=role,
                                target_name=f"dit.{b_idx}.ff_obs.{attr}",
                                counter="dit_obs",
                            )

    # ------------------------------------------------------------------
    # Stage 1: Vision patched forwards (defined once, zero loop closures)
    # ------------------------------------------------------------------

    def _bind_vision(self) -> None:
        f = self.flags
        if not (f.use_rope or f.quant_vision):
            return
        for block in self.model.vlm.visual.blocks:
            if f.use_rope or (f.quant_vision and f.use_rmsnorm_q):
                self.patches.bind(block.attn, "forward", self._vis_attn_fwd)
            if f.quant_vision and (f.use_act_q or f.use_rmsnorm_q):
                self.patches.bind(block.mlp, "forward", self._vis_mlp_fwd)
            if f.quant_vision and f.use_rmsnorm_q:
                self.patches.bind(block, "forward", self._vis_block_fwd)
        if f.quant_vision and (f.use_rmsnorm_q or f.use_act_q):
            for merger in (
                self.model.vlm.visual.merger,
                *self.model.vlm.visual.deepstack_merger_list,
            ):
                self.patches.bind(merger, "forward", self._merger_fwd)

    def _vis_attn_fwd(
        self,
        attn: Any,
        hidden_states: Any,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        qkv = self._call_linear(attn.qkv, hidden_states)
        cos, sin = position_embeddings
        if (
            self.flags.use_rope
            and self.kernels.fused_qkv_rope_bhsd is not None
            and qkv.is_cuda
        ):
            q, k, v = self.kernels.fused_qkv_rope_bhsd(qkv, cos, sin, attn.num_heads)
        else:
            seq = qkv.shape[0]
            q, k, v = (
                qkv.reshape(seq, 3, attn.num_heads, attn.head_dim)
                .permute(1, 0, 2, 3)
                .unbind(0)
            )
            q, k = self.apply_rope(q, k, cos.unsqueeze(1), sin.unsqueeze(1))
            q = q.transpose(0, 1).unsqueeze(0)
            k = k.transpose(0, 1).unsqueeze(0)
            v = v.transpose(0, 1).unsqueeze(0)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        if self.flags.quant_vision and self.quant is not None and y.is_cuda:
            return attn.proj.forward_packed(
                self.quant.prepare_bhsd(y, squeeze_batch=True)
            )
        y = y.squeeze(0).transpose(0, 1).reshape(qkv.shape[0], attn.dim).contiguous()
        return attn.proj(y)

    def _vis_mlp_fwd(self, mlp: Any, x: Any) -> torch.Tensor:
        h = self._call_linear(mlp.linear_fc1, x)
        if self.flags.use_act_q:
            return mlp.linear_fc2.forward_gelu(h, approximate="tanh")
        return mlp.linear_fc2(mlp.act_fn(h))

    def _vis_block_fwd(
        self,
        blk: Any,
        x: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        if x.is_cuda and self.quant is not None:
            n1 = self.quant.prepare_layernorm(
                x, blk.norm1.weight, blk.norm1.bias, eps=blk.norm1.eps
            )
            x = x + blk.attn(n1, position_embeddings)
            n2 = self.quant.prepare_layernorm(
                x, blk.norm2.weight, blk.norm2.bias, eps=blk.norm2.eps
            )
            return x + blk.mlp(n2)
        x = x + blk.attn(blk.norm1(x), position_embeddings)
        return x + blk.mlp(blk.norm2(x))

    def _merger_fwd(self, merger: Any, x: torch.Tensor) -> torch.Tensor:
        if merger.use_postshuffle_norm:
            x_view = x.view(-1, merger.hidden_size)
            if self.flags.use_rmsnorm_q and self.quant is not None and x_view.is_cuda:
                packed = self.quant.prepare_layernorm(
                    x_view,
                    merger.norm.weight,
                    merger.norm.bias,
                    eps=merger.norm.eps,
                )
                h = self._call_linear(merger.linear_fc1, packed)
            else:
                h = merger.linear_fc1(merger.norm(x_view))
        else:
            h = merger.linear_fc1(merger.norm(x).view(-1, merger.hidden_size))
        if self.flags.use_act_q:
            return merger.linear_fc2.forward_gelu(h, approximate="none")
        return merger.linear_fc2(merger.act_fn(h))

    # ------------------------------------------------------------------
    # Stage 2: Language patched forwards
    # ------------------------------------------------------------------

    def _bind_language(self) -> None:
        f = self.flags
        if not (
            f.use_proj
            or f.use_rope
            or (f.quant_text and (f.use_rmsnorm_q or f.use_act_q))
        ):
            return
        for layer in self.model.vlm.language_model.layers:
            self.patches.bind(layer.self_attn, "forward", self._text_attn_fwd)
            self.patches.bind(layer.mlp, "forward", self._text_mlp_fwd)
            if f.quant_text and f.use_rmsnorm_q:
                self.patches.bind(layer, "forward", self._text_layer_quant_fwd)
            elif f.use_proj:
                self.patches.bind(layer, "forward", self._text_layer_bf16_fwd)

    def _text_attn_fwd(
        self,
        attn: Any,
        hidden_states: Any,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        cos, sin = position_embeddings
        if self.flags.use_proj:
            qkv = self._call_linear(attn.merged_qkv, hidden_states)
            if (
                self.flags.use_rope
                and self.kernels.fused_qkv_rmsnorm_rope_gqa_bhsd is not None
                and qkv.is_cuda
            ):
                q, k, v = self.kernels.fused_qkv_rmsnorm_rope_gqa_bhsd(
                    qkv,
                    attn.q_norm.weight,
                    attn.k_norm.weight,
                    cos,
                    sin,
                    attn.num_heads,
                    attn.num_kv_heads,
                    eps=attn.q_norm.eps,
                )
            else:
                q, k, v = qkv.split(attn.qkv_widths, dim=-1)
                bsz, seq = q.shape[0], q.shape[1]
                q = attn.q_norm(
                    q.reshape(bsz, seq, attn.num_heads, attn.head_dim)
                ).transpose(1, 2)
                k = attn.k_norm(
                    k.reshape(bsz, seq, attn.num_kv_heads, attn.head_dim)
                ).transpose(1, 2)
                v = v.reshape(bsz, seq, attn.num_kv_heads, attn.head_dim).transpose(
                    1, 2
                )
                q, k = self.apply_rope(q, k, cos.unsqueeze(1), sin.unsqueeze(1))
        else:
            q = self._call_linear(attn.q_proj, hidden_states)
            k = self._call_linear(attn.k_proj, hidden_states)
            v = self._call_linear(attn.v_proj, hidden_states)
            bsz, seq = q.shape[0], q.shape[1]
            q = attn.q_norm(
                q.reshape(bsz, seq, attn.num_heads, attn.head_dim)
            ).transpose(1, 2)
            k = attn.k_norm(
                k.reshape(bsz, seq, attn.num_kv_heads, attn.head_dim)
            ).transpose(1, 2)
            v = v.reshape(bsz, seq, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
            q, k = self.apply_rope(q, k, cos.unsqueeze(1), sin.unsqueeze(1))

        if attn.num_kv_groups > 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.flags.quant_text and self.quant is not None and y.is_cuda:
            return attn.o_proj.forward_packed(self.quant.prepare_bhsd(y))
        y = (
            y.transpose(1, 2)
            .reshape(q.shape[0], q.shape[2], attn.num_heads * attn.head_dim)
            .contiguous()
        )
        return attn.o_proj(y)

    def _text_mlp_fwd(self, mlp: Any, x: Any) -> torch.Tensor:
        if self.flags.use_proj:
            gu = self._call_linear(mlp.merged_gate_up, x)
            if (
                self.flags.quant_text
                and self.flags.use_act_q
                and self.quant is not None
                and gu.is_cuda
            ):
                return self.quant.call_merged_swiglu(mlp.down_proj, gu)
            if (
                gu.is_cuda
                and not self.flags.quant_text
                and self.kernels.fused_swiglu is not None
            ):
                return mlp.down_proj(self.kernels.fused_swiglu(gu))
            gate, up = gu.chunk(2, dim=-1)
        else:
            gate = self._call_linear(mlp.gate_proj, x)
            up = self._call_linear(mlp.up_proj, x)
            if (
                self.flags.quant_text
                and self.flags.use_act_q
                and self.quant is not None
                and gate.is_cuda
            ):
                return mlp.down_proj.forward_packed(
                    self.quant.prepare_silu_mul(gate, up)
                )
        return mlp.down_proj(F.silu(gate) * up)

    def _text_layer_quant_fwd(
        self,
        lyr: Any,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        if hidden_states.is_cuda and self.quant is not None:
            normed_attn = self.quant.prepare_rmsnorm(
                hidden_states,
                lyr.input_layernorm.weight,
                eps=lyr.input_layernorm.eps,
            )
            attn_out = lyr.self_attn(normed_attn, position_embeddings)
            hidden_states, normed_mlp = self.quant.prepare_residual_rmsnorm(
                hidden_states,
                attn_out,
                lyr.post_attention_layernorm.weight,
                eps=lyr.post_attention_layernorm.eps,
            )
            return hidden_states + lyr.mlp(normed_mlp)
        hidden_states = hidden_states + lyr.self_attn(
            lyr.input_layernorm(hidden_states), position_embeddings
        )
        return hidden_states + lyr.mlp(lyr.post_attention_layernorm(hidden_states))

    def _text_layer_bf16_fwd(
        self,
        lyr: Any,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        if hidden_states.is_cuda and self.kernels.fused_residual_rmsnorm is not None:
            attn_out = lyr.self_attn(
                lyr.input_layernorm(hidden_states), position_embeddings
            )
            hidden_states, normed_mlp = self.kernels.fused_residual_rmsnorm(
                hidden_states,
                attn_out,
                lyr.post_attention_layernorm.weight,
                eps=lyr.post_attention_layernorm.eps,
            )
            return hidden_states + lyr.mlp(normed_mlp)
        hidden_states = hidden_states + lyr.self_attn(
            lyr.input_layernorm(hidden_states), position_embeddings
        )
        return hidden_states + lyr.mlp(lyr.post_attention_layernorm(hidden_states))

    # ------------------------------------------------------------------
    # Stage 3: Action DiT patched forwards
    # ------------------------------------------------------------------

    def _bind_action_dit(self) -> None:
        f = self.flags
        if not any(
            (
                f.use_proj,
                f.use_time_cache,
                f.use_mod,
                f.use_res,
                f.quant_dit_act,
                f.quant_dit_obs,
            )
        ):
            return
        for block in self.model.action_header.transformer_blocks:
            for ff, is_q in (
                (block.ff_act, f.quant_dit_act),
                (block.ff_obs, f.quant_dit_obs),
            ):
                if ff is not None and is_q:
                    self.patches.bind(ff, "forward", self._dit_ff_fwd)
            self.patches.bind(block.attn, "forward", self._dit_attn_fwd)
        self.patches.bind(self.model.action_header, "sample", self._fast_sample)

    def _dit_ff_fwd(self, mod: Any, x: Any) -> torch.Tensor:
        h = self._call_linear(mod.fc1, x)
        if self.flags.use_act_q:
            return mod.fc2.forward_gelu(h, approximate="tanh")
        return mod.fc2(mod.act(h))

    def _dit_attn_output(
        self,
        attn: Any,
        out: torch.Tensor,
        bsz: int,
        t_act: int,
        t_obs: int,
        *,
        trim_obs_q: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        f = self.flags
        if (
            out.is_cuda
            and self.quant is not None
            and (f.quant_dit_act or f.quant_dit_obs)
        ):
            if trim_obs_q:
                if f.quant_dit_act:
                    return attn.to_out.forward_packed(
                        self.quant.prepare_bhsd(out)
                    ), None
                return attn.to_out(
                    out.transpose(1, 2).reshape(bsz, t_act, attn.dim)
                ), None
            act_out = (
                attn.to_out.forward_packed(
                    self.quant.prepare_bhsd(out, t_start=0, t_len=t_act)
                )
                if f.quant_dit_act
                else attn.to_out(
                    out[:, :, :t_act].transpose(1, 2).reshape(bsz, t_act, attn.dim)
                )
            )
            obs_out = (
                attn.to_add_out.forward_packed(
                    self.quant.prepare_bhsd(out, t_start=t_act, t_len=t_obs)
                )
                if f.quant_dit_obs
                else attn.to_add_out(
                    out[:, :, t_act:].transpose(1, 2).reshape(bsz, t_obs, attn.dim)
                )
            )
            return act_out, obs_out
        if trim_obs_q:
            return attn.to_out(out.transpose(1, 2).reshape(bsz, t_act, attn.dim)), None
        flat = out.transpose(1, 2).reshape(bsz, t_act + t_obs, attn.dim)
        return attn.to_out(flat[:, :t_act]), attn.to_add_out(flat[:, t_act:])

    def _dit_attn_fwd(
        self, attn: Any, hidden_states: Any, encoder_hidden_states: Any
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.flags.use_proj:
            aq = self._call_linear(attn.merged_act_qkv, hidden_states)
            trim_obs_q = bool(attn.context_pre_only)
            obs_proj = attn.merged_obs_kv if trim_obs_q else attn.merged_obs_qkv
            oq = self._call_linear(obs_proj, encoder_hidden_states)
            bsz, t_act, t_obs = aq.shape[0], aq.shape[1], oq.shape[1]
            if (
                aq.is_cuda
                and bsz == 1
                and self.kernels.fused_joint_qkv_bhsd is not None
            ):
                q_all, k_all, v_all = self.kernels.fused_joint_qkv_bhsd(
                    aq, oq, attn.heads, trim_obs_q=trim_obs_q
                )
            else:
                qa, ka, va = [
                    t.reshape(bsz, t_act, attn.heads, attn.head_dim).transpose(1, 2)
                    for t in aq.chunk(3, dim=-1)
                ]
                if trim_obs_q:
                    ko, vo = [
                        t.reshape(bsz, t_obs, attn.heads, attn.head_dim).transpose(1, 2)
                        for t in oq.chunk(2, dim=-1)
                    ]
                    q_all = qa
                else:
                    qo, ko, vo = [
                        t.reshape(bsz, t_obs, attn.heads, attn.head_dim).transpose(1, 2)
                        for t in oq.chunk(3, dim=-1)
                    ]
                    q_all = torch.cat((qa, qo), dim=2)
                k_all = torch.cat((ka, ko), dim=2)
                v_all = torch.cat((va, vo), dim=2)
            out = F.scaled_dot_product_attention(q_all, k_all, v_all, is_causal=False)
            return self._dit_attn_output(
                attn, out, bsz, t_act, t_obs, trim_obs_q=trim_obs_q
            )

        qa = self._call_linear(attn.to_q, hidden_states)
        ka = self._call_linear(attn.to_k, hidden_states)
        va = self._call_linear(attn.to_v, hidden_states)
        bsz, t_act = qa.shape[0], qa.shape[1]
        qa, ka, va = [
            t.reshape(bsz, t_act, attn.heads, attn.head_dim).transpose(1, 2)
            for t in (qa, ka, va)
        ]
        qo = self._call_linear(attn.add_q_proj, encoder_hidden_states)
        ko = self._call_linear(attn.add_k_proj, encoder_hidden_states)
        vo = self._call_linear(attn.add_v_proj, encoder_hidden_states)
        t_obs = qo.shape[1]
        qo, ko, vo = [
            t.reshape(bsz, t_obs, attn.heads, attn.head_dim).transpose(1, 2)
            for t in (qo, ko, vo)
        ]
        out = F.scaled_dot_product_attention(
            torch.cat((qa, qo), dim=2),
            torch.cat((ka, ko), dim=2),
            torch.cat((va, vo), dim=2),
            is_causal=False,
        )
        flat = out.transpose(1, 2).reshape(bsz, t_act + t_obs, attn.dim)
        act_out = attn.to_out(flat[:, :t_act])
        obs_out = None if attn.context_pre_only else attn.to_add_out(flat[:, t_act:])
        return act_out, obs_out

    def _get_time_table(
        self, header: Any, steps: int, dtype: torch.dtype, device: torch.device
    ) -> list[Any]:
        if not self.flags.use_time_cache:
            return _build_time_table(header, steps, dtype, device, contiguous=False)
        key = (steps, dtype, device)
        cached = self.time_tables.get(key)
        if cached is not None:
            return cached
        prep = _build_time_table(header, steps, dtype, device, contiguous=True)
        self.time_tables[key] = prep
        return prep

    def _fast_sample(
        self,
        header: Any,
        vlm_hidden: torch.Tensor,
        states: torch.Tensor,
        noise: torch.Tensor,
        num_steps: int | None = None,
    ) -> torch.Tensor:
        steps = num_steps or header.cfg.num_inference_steps
        condition = header.obs_proj(vlm_hidden, states)
        sample = noise.to(vlm_hidden.dtype)
        prep = self._get_time_table(header, steps, vlm_hidden.dtype, vlm_hidden.device)
        act_mod_q = self.flags.quant_dit_act and self.flags.use_mod_q
        obs_mod_q = self.flags.quant_dit_obs and self.flags.use_mod_q
        blocks = header.transformer_blocks
        n_blocks = len(blocks)

        for dt, gates, out_gates in prep:
            x = header.action_proj_in(sample)
            o = condition
            ag0, og0 = gates[0]
            na = self._modulate(
                x, blocks[0].norm1_act.norm, ag0[1], ag0[0], quant_mod=act_mod_q
            )
            no = self._modulate(
                o,
                blocks[0].norm1_obs.norm,
                og0[0] if blocks[0].context_pre_only else og0[1],
                og0[1] if blocks[0].context_pre_only else og0[0],
                quant_mod=obs_mod_q,
            )
            for idx, (blk, (ag, og)) in enumerate(zip(blocks, gates)):
                ax, ox = blk.attn(na, no)
                x, na2 = self._residual_modulate(
                    x, ax, ag[2], blk.norm2_act, ag[4], ag[3], quant_mod=act_mod_q
                )
                ff_a = blk.ff_act(na2)
                if idx + 1 < n_blocks:
                    ag_next = gates[idx + 1][0]
                    x, na = self._residual_modulate(
                        x,
                        ff_a,
                        ag[5],
                        blocks[idx + 1].norm1_act.norm,
                        ag_next[1],
                        ag_next[0],
                        quant_mod=act_mod_q,
                    )
                else:
                    x = self._residual(x, ff_a, ag[5])

                if not blk.context_pre_only:
                    o, no2 = self._residual_modulate(
                        o, ox, og[2], blk.norm2_obs, og[4], og[3], quant_mod=obs_mod_q
                    )
                    ff_o = blk.ff_obs(no2)
                    if idx + 1 < n_blocks:
                        nxt = blocks[idx + 1]
                        og_next = gates[idx + 1][1]
                        o, no = self._residual_modulate(
                            o,
                            ff_o,
                            og[5],
                            nxt.norm1_obs.norm,
                            og_next[0] if nxt.context_pre_only else og_next[1],
                            og_next[1] if nxt.context_pre_only else og_next[0],
                            quant_mod=obs_mod_q,
                        )
                    else:
                        o = self._residual(o, ff_o, og[5])

            shift_out, scale_out = out_gates
            if header.action_proj_out.final_layer_norm:
                modulated = self._modulate(
                    x,
                    header.action_proj_out.norm_final,
                    scale_out,
                    shift_out,
                    quant_mod=False,
                )
            else:
                modulated = x * scale_out + shift_out
            pred = header.action_proj_out.linear(modulated)
            sample = (sample.float() + dt * pred).to(pred.dtype)
        return sample.float()

    # ------------------------------------------------------------------
    # Stage 4: Per-stage CUDA Graphs
    # ------------------------------------------------------------------

    def _bind_cuda_graphs(self) -> None:
        self._orig_vision = self.model.encode_vision
        self._orig_language = self.model.encode_language
        self._orig_action = self.model.sample_action_head
        self.patches.bind(self.model, "encode_vision", self._graph_vision)
        self.patches.bind(self.model, "encode_language", self._graph_language)
        self.patches.bind(self.model, "sample_action_head", self._graph_action)

    def _graph_vision(self, _model: Any, pixel_values: torch.Tensor) -> Any:
        assert self._orig_vision is not None
        if not pixel_values.is_cuda:
            return self._orig_vision(pixel_values)
        key = (pixel_values.shape, pixel_values.dtype, pixel_values.device)
        if key not in self.vision_graphs:
            static_pix = pixel_values.clone()
            graph, static_out = _capture_cuda_graph(
                lambda: self._orig_vision(static_pix), pixel_values.device
            )
            self.vision_graphs[key] = (graph, static_pix, static_out)
            self.report["cuda_graphs"]["vision"] += 1
        graph, static_pix, static_out = self.vision_graphs[key]
        static_pix.copy_(pixel_values)
        graph.replay()
        return static_out

    def _graph_language(
        self,
        _model: Any,
        input_ids: torch.Tensor,
        visual_idx: torch.Tensor,
        merged_vision: torch.Tensor,
        deep_features: Sequence[torch.Tensor],
    ) -> Any:
        assert self._orig_language is not None
        if not merged_vision.is_cuda:
            return self._orig_language(
                input_ids, visual_idx, merged_vision, deep_features
            )
        key = (
            input_ids.shape,
            merged_vision.shape,
            merged_vision.dtype,
            merged_vision.device,
            len(deep_features),
        )
        if key not in self.language_graphs:
            s_ids = input_ids.clone()
            s_vidx = visual_idx.clone()
            s_merged = merged_vision.clone()
            s_deep = [t.clone() for t in deep_features]
            graph, s_out = _capture_cuda_graph(
                lambda: self._orig_language(s_ids, s_vidx, s_merged, s_deep),
                merged_vision.device,
            )
            self.language_graphs[key] = (graph, s_ids, s_vidx, s_merged, s_deep, s_out)
            self.report["cuda_graphs"]["language"] += 1
        graph, s_ids, s_vidx, s_merged, s_deep, s_out = self.language_graphs[key]
        s_ids.copy_(input_ids)
        s_vidx.copy_(visual_idx)
        s_merged.copy_(merged_vision)
        for dst, src in zip(s_deep, deep_features):
            dst.copy_(src)
        graph.replay()
        return s_out

    def _graph_action(
        self,
        model: Any,
        vlm_hidden: torch.Tensor,
        states: torch.Tensor,
        noise: torch.Tensor,
        num_steps: int | None = None,
    ) -> Any:
        assert self._orig_action is not None
        if not vlm_hidden.is_cuda:
            return self._orig_action(vlm_hidden, states, noise, num_steps=num_steps)
        steps = num_steps or model.cfg.num_inference_steps
        key = (
            vlm_hidden.shape,
            states.shape,
            noise.shape,
            vlm_hidden.dtype,
            vlm_hidden.device,
            steps,
        )
        if key not in self.action_graphs:
            s_vlm = vlm_hidden.clone()
            s_st = states.clone()
            s_noise = noise.clone()
            graph, s_out = _capture_cuda_graph(
                lambda: self._orig_action(s_vlm, s_st, s_noise, num_steps=steps),
                vlm_hidden.device,
            )
            self.action_graphs[key] = (graph, s_vlm, s_st, s_noise, s_out)
            self.report["cuda_graphs"]["action"] += 1
        graph, s_vlm, s_st, s_noise, s_out = self.action_graphs[key]
        s_vlm.copy_(vlm_hidden)
        s_st.copy_(states)
        s_noise.copy_(noise)
        graph.replay()
        return s_out

    def restore(self) -> None:
        self.patches.restore()
        self.time_tables.clear()
        self.vision_graphs.clear()
        self.language_graphs.clear()
        self.action_graphs.clear()


@contextmanager
def optimize_psi0(model: Any, config: OptimizationConfig) -> Iterator[dict[str, Any]]:
    """Apply opt-in lossless and/or quantized optimizations to a Psi0Model."""
    config.validate_for_model("psi0")
    if set(config.enabled) - set(MODEL_SWITCHES["psi0"]):
        raise ValueError("Unsupported Psi0 optimization switch")
    if model.training:
        raise ValueError("Psi0 optimizations are inference-only")

    optimizer = _Psi0Optimizer(model, config)
    try:
        optimizer.install()
        yield optimizer.report
    finally:
        optimizer.restore()
