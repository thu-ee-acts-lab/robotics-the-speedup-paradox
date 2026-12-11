"""CUTLASS E4M3 Linear adapter for Thor and other Blackwell GPUs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from robotics_kernels.blackwell.extension_loader import (
    has_operator,
    load_extension,
    operator_namespace,
)


OP_NAMESPACE = "robotics_cutlass_fp8"
EXTENSION_ENV = "ROBOTICS_CUTLASS_FP8_SO"
DECODE_POLICY_ENV = "ROBOTICS_FP8_DECODE_POLICY"
SWAP_AB_ENV = "ROBOTICS_FP8_SWAP_AB"
PREFILL_MXFP8_ROLES_ENV = "ROBOTICS_FP8_PREFILL_MXFP8_ROLES"
PREFILL_MXFP8_ENABLED_ENV = "ROBOTICS_FP8_PREFILL_MXFP8_ENABLED"
SUPPORTED_PREFILL_MXFP8_ROLES = {
    "attn_qkv",
    "attn_o",
    "mlp_gate_up",
    "mlp_down",
    "dit_qkv",
    "dit_o",
    "dit_fc1",
    "dit_fc2",
    "vision_qkv",
    "vision_o",
    "vision_fc1",
    "vision_fc2",
    "linear",
}
LOW_CLOCK_THRESHOLD_ENV = "ROBOTICS_FP8_LOW_CLOCK_THRESHOLD_HZ"
GPU_DEVFREQ_ENV = "THOR_GPU_DEVFREQ_DIR"
DEFAULT_GPU_DEVFREQ_DIR = Path("/sys/class/devfreq/gpu-gpc-0")
DEFAULT_LOW_CLOCK_THRESHOLD_HZ = 954_000_000
DECODE_POLICY_IDS = {"balanced": 0, "low_clock": 1, "legacy": 2}
DEFAULT_EXTENSION_PATH = (
    Path(__file__).resolve().parents[3]
    / "build"
    / "robotics_cutlass_fp8"
    / "robotics_cutlass_fp8_ext.so"
)
REQUIRED_OPS = (
    "supports_device",
    "set_decode_policy",
    "get_decode_policy",
    "set_swap_ab_enabled",
    "get_swap_ab_enabled",
    "quantize_bf16",
    "quantize_swiglu_bf16",
    "pack_linear_weight",
    "linear_forward",
    "linear_forward_producer",
    "linear_forward_packed",
)
_LOAD_ATTEMPTED = False
_LOAD_ERROR: str | None = None


@dataclass(frozen=True)
class Fp8DecodePolicyStatus:
    policy: str
    policy_id: int
    requested: str
    max_freq_hz: int | None
    threshold_hz: int
    source: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


_DECODE_POLICY_STATUS: Fp8DecodePolicyStatus | None = None
_SWAP_AB_ENABLED: bool | None = None


def resolve_fp8_prefill_mxfp8_roles(value: str | None = None) -> frozenset[str]:
    raw = (
        (os.environ.get(PREFILL_MXFP8_ROLES_ENV, "") if value is None else value)
        .strip()
        .lower()
    )
    if not raw or raw in {"none", "off"}:
        return frozenset()
    if raw in {"attention", "all"}:
        return frozenset(SUPPORTED_PREFILL_MXFP8_ROLES)
    roles = frozenset(item.strip() for item in raw.split(",") if item.strip())
    unknown = sorted(roles - SUPPORTED_PREFILL_MXFP8_ROLES)
    if unknown:
        raise ValueError(
            f"{PREFILL_MXFP8_ROLES_ENV} contains unsupported roles: "
            + ", ".join(unknown)
        )
    return roles


def fp8_prefill_mxfp8_enabled() -> bool:
    return os.environ.get(PREFILL_MXFP8_ENABLED_ENV, "1").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


@dataclass
class Fp8BackendStatus:
    available: bool
    missing_ops: list[str]
    cuda_available: bool
    device_capability: int | None
    device_supported: bool | None
    namespace: str
    extension_path: str
    load_error: str | None
    decode_policy: dict[str, Any] | None
    swap_ab_enabled: bool | None

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


_ops_namespace = partial(operator_namespace, OP_NAMESPACE)
_has_op = partial(has_operator, OP_NAMESPACE)


def resolve_fp8_decode_policy() -> Fp8DecodePolicyStatus:
    """Resolve the CUTLASS decode policy from an override or Thor clock."""

    requested = os.environ.get(DECODE_POLICY_ENV, "auto").strip().lower()
    aliases = {
        "low-clock": "low_clock",
        "lowclock": "low_clock",
        "default": "balanced",
    }
    requested = aliases.get(requested, requested)
    valid = {"auto", *DECODE_POLICY_IDS}
    if requested not in valid:
        choices = ", ".join(sorted(valid))
        raise ValueError(f"{DECODE_POLICY_ENV} must be one of {choices}")

    try:
        threshold_hz = int(
            os.environ.get(
                LOW_CLOCK_THRESHOLD_ENV,
                str(DEFAULT_LOW_CLOCK_THRESHOLD_HZ),
            )
        )
    except ValueError as exc:
        raise ValueError(f"{LOW_CLOCK_THRESHOLD_ENV} must be an integer") from exc
    if threshold_hz <= 0:
        raise ValueError(f"{LOW_CLOCK_THRESHOLD_ENV} must be positive")

    devfreq_dir = Path(
        os.environ.get(GPU_DEVFREQ_ENV, str(DEFAULT_GPU_DEVFREQ_DIR))
    ).expanduser()
    max_freq_hz = None
    try:
        max_freq_hz = int((devfreq_dir / "max_freq").read_text().strip())
    except (OSError, ValueError):
        pass

    if requested == "auto":
        if max_freq_hz is not None and max_freq_hz <= threshold_hz:
            policy = "low_clock"
            source = "auto:max_freq"
        else:
            policy = "balanced"
            source = "auto:max_freq" if max_freq_hz is not None else "auto:fallback"
    else:
        policy = requested
        source = "environment"
    return Fp8DecodePolicyStatus(
        policy=policy,
        policy_id=DECODE_POLICY_IDS[policy],
        requested=requested,
        max_freq_hz=max_freq_hz,
        threshold_hz=threshold_hz,
        source=source,
    )


def configure_fp8_decode_policy() -> Fp8DecodePolicyStatus:
    global _DECODE_POLICY_STATUS
    status = resolve_fp8_decode_policy()
    namespace = _ops_namespace()
    if namespace is None or not _has_op("set_decode_policy"):
        raise RuntimeError("CUTLASS FP8 decode policy operator is unavailable")
    namespace.set_decode_policy(status.policy_id)
    _DECODE_POLICY_STATUS = status
    return status


def resolve_fp8_swap_ab_enabled() -> bool:
    value = os.environ.get(SWAP_AB_ENV, "1").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{SWAP_AB_ENV} must be a boolean value")


def configure_fp8_swap_ab() -> bool:
    global _SWAP_AB_ENABLED
    enabled = resolve_fp8_swap_ab_enabled()
    namespace = _ops_namespace()
    if namespace is None or not _has_op("set_swap_ab_enabled"):
        raise RuntimeError("CUTLASS FP8 Swap-AB operator is unavailable")
    namespace.set_swap_ab_enabled(enabled)
    _SWAP_AB_ENABLED = enabled
    return enabled


def _configure_loaded_extension() -> None:
    configure_fp8_decode_policy()
    configure_fp8_swap_ab()


def load_cutlass_fp8_extension(
    path: str | os.PathLike[str] | None = None,
) -> bool:
    """Load this backend while retaining its independent policy and error state."""
    global _LOAD_ATTEMPTED, _LOAD_ERROR
    loaded, _LOAD_ERROR = load_extension(
        OP_NAMESPACE,
        REQUIRED_OPS,
        lambda: [
            Path(path).expanduser()
            if path
            else Path(
                os.environ.get(EXTENSION_ENV, DEFAULT_EXTENSION_PATH)
            ).expanduser()
        ],
        configure=_configure_loaded_extension,
    )
    _LOAD_ATTEMPTED = True
    return loaded


def maybe_load_cutlass_fp8_extension() -> bool:
    global _LOAD_ERROR
    if all(_has_op(name) for name in REQUIRED_OPS):
        if _DECODE_POLICY_STATUS is None or _SWAP_AB_ENABLED is None:
            try:
                configure_fp8_decode_policy()
                configure_fp8_swap_ab()
            except (ValueError, RuntimeError) as exc:
                _LOAD_ERROR = str(exc)
                return False
        _LOAD_ERROR = None
        return True
    if _LOAD_ATTEMPTED:
        return False
    return load_cutlass_fp8_extension()


def fp8_backend_status(
    device: torch.device | int | None = None,
) -> Fp8BackendStatus:
    loaded = maybe_load_cutlass_fp8_extension()
    missing = [name for name in REQUIRED_OPS if not _has_op(name)]
    cc = None
    supported = None
    if torch.cuda.is_available():
        if device is None:
            index = torch.cuda.current_device()
        elif isinstance(device, int):
            index = device
        else:
            index = (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
        major, minor = torch.cuda.get_device_capability(index)
        cc = major * 10 + minor
        if not missing:
            supported = bool(_ops_namespace().supports_device(cc))
    return Fp8BackendStatus(
        available=(
            loaded and not missing and torch.cuda.is_available() and bool(supported)
        ),
        missing_ops=missing,
        cuda_available=torch.cuda.is_available(),
        device_capability=cc,
        device_supported=supported,
        namespace=OP_NAMESPACE,
        extension_path=os.environ.get(EXTENSION_ENV, str(DEFAULT_EXTENSION_PATH)),
        load_error=_LOAD_ERROR,
        decode_policy=(
            _DECODE_POLICY_STATUS.to_dict()
            if _DECODE_POLICY_STATUS is not None
            else None
        ),
        swap_ab_enabled=_SWAP_AB_ENABLED,
    )


def require_fp8_backend(device: torch.device | int | None = None) -> None:
    status = fp8_backend_status(device)
    if not status.available:
        raise RuntimeError(f"CUTLASS FP8 backend is unavailable: {status.to_dict()}")


class Fp8CutlassLinear(nn.Module):
    """Prequantized E4M3 weight, dynamic E4M3 activation, BF16 output."""

    def __init__(
        self,
        packed_weight: torch.Tensor,
        weight_scale: torch.Tensor,
        metadata: torch.Tensor,
        bias: torch.Tensor | None,
        in_features: int,
        out_features: int,
        role: str,
        target_name: str,
        mxfp8_weight: torch.Tensor | None = None,
        mxfp8_weight_scale: torch.Tensor | None = None,
    ):
        super().__init__()
        self.register_buffer("packed_weight", packed_weight)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("metadata", metadata)
        self.register_buffer(
            "mxfp8_weight",
            mxfp8_weight
            if mxfp8_weight is not None
            else torch.empty(
                0,
                dtype=torch.float8_e4m3fn,
                device=packed_weight.device,
            ),
        )
        self.register_buffer(
            "mxfp8_weight_scale",
            mxfp8_weight_scale
            if mxfp8_weight_scale is not None
            else torch.empty(0, dtype=torch.uint8, device=packed_weight.device),
        )
        self.register_buffer(
            "_weight_descriptor",
            torch.empty(0, dtype=torch.bfloat16, device=packed_weight.device),
            persistent=False,
        )
        if bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", bias.detach().to(torch.bfloat16).contiguous())
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.padded_in_features = int(packed_weight.shape[1])
        self.padded_out_features = int(packed_weight.shape[0])
        self.precision = "fp8"
        self.fp8_role = role
        self.fp8_target_name = target_name
        self.fp8_backend = "cutlass_e4m3"
        self.backend = (
            "cutlass_sm100_fp8_e4m3_mxfp8_bf16"
            if self.mxfp8_weight.numel() > 0
            else "cutlass_sm100_fp8_e4m3_bf16"
        )
        self._mxfp8_prefill_calls = 0
        producer_enabled = os.environ.get("ROBOTICS_FP8_MIXED_INPUT_PRODUCER", "1")
        self._producer_enabled = producer_enabled.strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        self._producer_min_m = int(os.environ.get("ROBOTICS_FP8_PRODUCER_MIN_M", "16"))
        self._producer_max_n = int(
            os.environ.get("ROBOTICS_FP8_PRODUCER_MAX_N", "1280")
        )
        self._producer_max_k = int(
            os.environ.get("ROBOTICS_FP8_PRODUCER_MAX_K", "5120")
        )
        prefill_wide = os.environ.get("ROBOTICS_FP8_PREFILL_WIDE", "0")
        self._prefill_wide_enabled = prefill_wide.strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, role: str = "linear", target_name: str = ""
    ):
        if not linear.weight.is_cuda:
            raise RuntimeError("Fp8CutlassLinear requires CUDA weights")
        require_fp8_backend(linear.weight.device)
        weight = linear.weight.detach().to(torch.bfloat16).contiguous()
        out_features, in_features = weight.shape
        want_mxfp8 = role in resolve_fp8_prefill_mxfp8_roles()
        align = 32 if want_mxfp8 else 16
        padded_out = ((out_features + align - 1) // align) * align
        padded_in = ((in_features + align - 1) // align) * align
        if padded_out != out_features or padded_in != in_features:
            padded_w = torch.zeros(
                (padded_out, padded_in), dtype=weight.dtype, device=weight.device
            )
            padded_w[:out_features, :in_features] = weight
            weight = padded_w
        bias = linear.bias
        if bias is not None and padded_out != out_features:
            padded_b = torch.zeros(
                (padded_out,), dtype=torch.bfloat16, device=weight.device
            )
            padded_b[:out_features] = bias.detach().to(torch.bfloat16)
            bias = padded_b
        packed = _ops_namespace().pack_linear_weight(weight, role, target_name)
        mxfp8_weight = None
        mxfp8_weight_scale = None
        if want_mxfp8:
            from robotics_kernels.blackwell.mxfp8_linear import mxfp8_ops

            mxfp8_weight, mxfp8_weight_scale = mxfp8_ops().pack(weight)
        return cls(
            packed_weight=packed[0],
            weight_scale=packed[1],
            metadata=packed[2],
            bias=bias,
            in_features=in_features,
            out_features=out_features,
            role=role,
            target_name=target_name,
            mxfp8_weight=mxfp8_weight,
            mxfp8_weight_scale=mxfp8_weight_scale,
        )

    @property
    def weight(self):
        return self._weight_descriptor

    def _pad_input(self, input_tensor: torch.Tensor) -> torch.Tensor:
        if self.padded_in_features == self.in_features:
            return input_tensor
        return torch.nn.functional.pad(
            input_tensor, (0, self.padded_in_features - self.in_features)
        )

    def _slice_output(
        self, output: torch.Tensor, leading_shape: tuple[int, ...] | torch.Size
    ) -> torch.Tensor:
        out = output.reshape((*leading_shape, self.padded_out_features))
        if self.padded_out_features != self.out_features:
            return out[..., : self.out_features].contiguous()
        return out

    def pack_input(self, input_tensor: torch.Tensor):
        packed = _ops_namespace().quantize_bf16(self._pad_input(input_tensor))
        return packed[0], packed[1]

    def _should_use_mxfp8(self, input_tensor: torch.Tensor) -> bool:
        rows = input_tensor.numel() // self.in_features
        return (
            rows >= 128
            and self.mxfp8_weight.numel() > 0
            and fp8_prefill_mxfp8_enabled()
        )

    def forward_mxfp8(self, input_tensor: torch.Tensor) -> torch.Tensor:
        from robotics_kernels.blackwell.mxfp8_linear import mxfp8_ops

        self._mxfp8_prefill_calls += 1
        leading_shape = input_tensor.shape[:-1]
        matrix = (
            self._pad_input(input_tensor)
            .reshape(-1, self.padded_in_features)
            .contiguous()
        )
        packed, scales = mxfp8_ops().pack(matrix)
        tactic = 102
        output = mxfp8_ops().linear(
            packed,
            scales,
            self.mxfp8_weight,
            self.mxfp8_weight_scale,
            self.bias,
            tactic,
        )
        return self._slice_output(output, leading_shape)

    def forward_packed(
        self,
        packed_input: Any,
        input_scale: torch.Tensor | None = None,
        leading_shape: tuple[int, ...] | torch.Size | None = None,
    ) -> torch.Tensor:
        if (
            input_scale is None
            and hasattr(packed_input, "data")
            and hasattr(packed_input, "scales")
        ):
            fmt = getattr(packed_input, "format_version", "")
            leading_shape = packed_input.shape
            input_scale = packed_input.scales
            packed_data = packed_input.data
            if fmt == "cutlass-mxfp8-blk32-v1" and self.mxfp8_weight.numel() > 0:
                from robotics_kernels.blackwell.mxfp8_linear import mxfp8_ops

                self._mxfp8_prefill_calls += 1
                output = mxfp8_ops().linear(
                    packed_data,
                    input_scale,
                    self.mxfp8_weight,
                    self.mxfp8_weight_scale,
                    self.bias,
                    102,
                )
                return self._slice_output(output, leading_shape)
            packed_input = packed_data
        if input_scale is None or leading_shape is None:
            raise ValueError(
                "forward_packed requires a PackedFpActivation or (data, scale, leading_shape)"
            )
        rows = packed_input.numel() // self.padded_in_features
        wide_prefill_roles = {
            "attn_qkv",
            "attn_o",
            "mlp_gate_up",
            "vision_attn_qkv",
            "vision_mlp_down",
            "lm_head",
        }
        if (
            self._prefill_wide_enabled
            and rows > 8
            and self.fp8_role in wide_prefill_roles
        ):
            output = _ops_namespace().linear_forward_packed_tactic(
                packed_input,
                input_scale,
                self.packed_weight,
                self.weight_scale,
                self.bias,
                6,
            )
        else:
            output = _ops_namespace().linear_forward_packed(
                packed_input,
                input_scale,
                self.packed_weight,
                self.weight_scale,
                self.bias,
            )
        return self._slice_output(output, leading_shape)

    def forward_gelu(
        self,
        input_tensor: torch.Tensor,
        up: torch.Tensor | None = None,
        *,
        approximate: str = "tanh",
    ) -> torch.Tensor:
        """Fuse GELU (or gated GELU * up) + dynamic FP8 packing + GEMM."""
        from robotics_kernels.blackwell.prequant import prepare_fp_activation

        packed = prepare_fp_activation(input_tensor, "fp8", up=up, gelu=approximate)
        return self.forward_packed(packed)

    def forward_producer(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Convert BF16 A to E4M3 inside the CUTLASS mainloop producer."""

        input_tensor = input_tensor.to(torch.bfloat16).contiguous()
        return _ops_namespace().linear_forward_producer(
            input_tensor,
            self.packed_weight,
            self.weight_scale,
            self.bias,
        )

    def _should_use_producer(self, input_tensor: torch.Tensor) -> bool:
        if not self._producer_enabled:
            return False
        rows = input_tensor.numel() // self.in_features
        return (
            rows >= self._producer_min_m
            and self.out_features <= self._producer_max_n
            and self.in_features <= self._producer_max_k
        )

    def forward_swiglu(
        self,
        gate_up: torch.Tensor,
        intermediate_size: int,
        leading_shape: tuple[int, ...] | torch.Size,
    ) -> torch.Tensor:
        """Fuse SiLU, multiply, and dynamic E4M3 packing for a down GEMM."""
        packed, scale = _ops_namespace().quantize_swiglu_bf16(
            gate_up.to(torch.bfloat16).contiguous(),
            int(intermediate_size),
        )
        return self.forward_packed(packed, scale, leading_shape)

    def forward(self, input_tensor: Any) -> torch.Tensor:
        if getattr(input_tensor, "_robotics_packed_input", False):
            return self.forward_packed(input_tensor.for_precision("fp8"))
        if hasattr(input_tensor, "data") and hasattr(input_tensor, "scales"):
            return self.forward_packed(input_tensor)
        if input_tensor.dtype != torch.bfloat16:
            input_tensor = input_tensor.to(torch.bfloat16)
        if self._should_use_mxfp8(input_tensor):
            return self.forward_mxfp8(input_tensor)
        if self.padded_in_features == self.in_features and self._should_use_producer(
            input_tensor
        ):
            return self._slice_output(
                self.forward_producer(input_tensor), input_tensor.shape[:-1]
            )
        padded_input = self._pad_input(input_tensor)
        if not self._prefill_wide_enabled:
            return self._slice_output(
                _ops_namespace().linear_forward(
                    padded_input,
                    self.packed_weight,
                    self.weight_scale,
                    self.bias,
                ),
                input_tensor.shape[:-1],
            )
        packed, scale = self.pack_input(input_tensor)
        return self.forward_packed(packed, scale, input_tensor.shape[:-1])

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"role={self.fp8_role!r}, target={self.fp8_target_name!r}, "
            f"prefill_mxfp8={self.mxfp8_weight.numel() > 0}"
        )


def reset_fp8_prefill_mxfp8_stats(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, Fp8CutlassLinear):
            module._mxfp8_prefill_calls = 0


def fp8_prefill_mxfp8_stats(model: nn.Module) -> dict[str, Any]:
    modules = [
        module
        for module in model.modules()
        if isinstance(module, Fp8CutlassLinear) and module.mxfp8_weight.numel() > 0
    ]
    roles = sorted({module.fp8_role for module in modules})
    return {
        "modules": len(modules),
        "roles": roles,
        "calls": sum(module._mxfp8_prefill_calls for module in modules),
        "weight_bytes": sum(
            module.mxfp8_weight.numel() * module.mxfp8_weight.element_size()
            + module.mxfp8_weight_scale.numel()
            * module.mxfp8_weight_scale.element_size()
            for module in modules
        ),
        "enabled": fp8_prefill_mxfp8_enabled(),
    }
