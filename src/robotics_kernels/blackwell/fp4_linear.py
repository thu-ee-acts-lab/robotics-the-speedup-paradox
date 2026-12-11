"""CUTLASS-only FP4 Linear adapter contract.

This module deliberately does not use vLLM private FP4 quantization ops. The
runtime backend is expected to be a local CUTLASS extension registered under
`torch.ops.robotics_cutlass_fp4`.
"""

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
from robotics_kernels.common.packed import PackedInput, PackedInputBundle

try:
    from robotics_kernels.blackwell.prequant import prepare_fp_activation
except ImportError:  # triton is optional on CPU-only environments
    prepare_fp_activation = None


OP_NAMESPACE = "robotics_cutlass_fp4"
EXTENSION_ENV = "ROBOTICS_CUTLASS_FP4_SO"
IMPL_ENV = "ROBOTICS_CUTLASS_FP4_IMPL"
DECODE_POLICY_ENV = "ROBOTICS_FP4_DECODE_POLICY"
LOW_CLOCK_THRESHOLD_ENV = "ROBOTICS_FP4_LOW_CLOCK_THRESHOLD_HZ"
MID_CLOCK_THRESHOLD_ENV = "ROBOTICS_FP4_MID_CLOCK_THRESHOLD_HZ"
GPU_DEVFREQ_ENV = "THOR_GPU_DEVFREQ_DIR"
DEFAULT_GPU_DEVFREQ_DIR = Path("/sys/class/devfreq/gpu-gpc-0")
DEFAULT_LOW_CLOCK_THRESHOLD_HZ = 540_000_000
DEFAULT_MID_CLOCK_THRESHOLD_HZ = 1_152_000_000
DECODE_POLICY_IDS = {
    "balanced": 0,
    "low_clock": 1,
    "mid_clock": 2,
    "legacy": 3,
}
DEFAULT_EXTENSION_PATH = (
    Path(__file__).resolve().parents[3]
    / "build"
    / "robotics_cutlass_fp4"
    / "robotics_cutlass_fp4_ext.so"
)
REQUIRED_OPS = (
    "supports_device",
    "set_decode_policy",
    "get_decode_policy",
    "pack_linear_weight",
    "linear_forward",
    "pack_activation_gemm_bf16",
    "linear_forward_packed_gemm_bf16",
    "linear_forward_packed_gemm_bf16_tactic",
    "silu_mul_bf16",
    "linear_forward_swiglu_gemm_bf16",
)
IMPL_OPS = {
    "gemm_bf16": ("pack_linear_weight_gemm_bf16", "linear_forward_gemm_bf16"),
    "gemv_fp4out": ("pack_linear_weight", "linear_forward"),
}
_LOAD_ATTEMPTED = False
_LOAD_ERROR: str | None = None


@dataclass(frozen=True)
class Fp4DecodePolicyStatus:
    policy: str
    policy_id: int
    requested: str
    max_freq_hz: int | None
    low_threshold_hz: int
    mid_threshold_hz: int
    source: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


_DECODE_POLICY_STATUS: Fp4DecodePolicyStatus | None = None


@dataclass
class Fp4BackendStatus:
    available: bool
    missing_ops: list[str]
    cuda_available: bool
    device_capability: int | None
    device_supported: bool | None
    namespace: str
    note: str
    available_impls: list[str]
    preferred_impl: str | None
    extension_path: str | None = None
    load_error: str | None = None
    decode_policy: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "missing_ops": self.missing_ops,
            "cuda_available": self.cuda_available,
            "device_capability": self.device_capability,
            "device_supported": self.device_supported,
            "namespace": self.namespace,
            "note": self.note,
            "available_impls": self.available_impls,
            "preferred_impl": self.preferred_impl,
            "extension_path": self.extension_path,
            "load_error": self.load_error,
            "decode_policy": self.decode_policy,
        }


_ops_namespace = partial(operator_namespace, OP_NAMESPACE)
_has_op = partial(has_operator, OP_NAMESPACE)


def _ops_registered() -> bool:
    return all(_has_op(name) for name in REQUIRED_OPS)


def resolve_fp4_decode_policy() -> Fp4DecodePolicyStatus:
    """Resolve the CUTLASS W4A4 decode tactic family from the Thor clock."""

    requested = os.environ.get(DECODE_POLICY_ENV, "auto").strip().lower()
    aliases = {
        "low-clock": "low_clock",
        "lowclock": "low_clock",
        "mid-clock": "mid_clock",
        "midclock": "mid_clock",
        "default": "balanced",
    }
    requested = aliases.get(requested, requested)
    valid = {"auto", *DECODE_POLICY_IDS}
    if requested not in valid:
        choices = ", ".join(sorted(valid))
        raise ValueError(f"{DECODE_POLICY_ENV} must be one of {choices}")

    def read_threshold(name: str, default: int) -> int:
        try:
            value = int(os.environ.get(name, str(default)))
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer") from exc
        if value <= 0:
            raise ValueError(f"{name} must be positive")
        return value

    low_threshold_hz = read_threshold(
        LOW_CLOCK_THRESHOLD_ENV, DEFAULT_LOW_CLOCK_THRESHOLD_HZ
    )
    mid_threshold_hz = read_threshold(
        MID_CLOCK_THRESHOLD_ENV, DEFAULT_MID_CLOCK_THRESHOLD_HZ
    )
    if low_threshold_hz >= mid_threshold_hz:
        raise ValueError(
            f"{LOW_CLOCK_THRESHOLD_ENV} must be below {MID_CLOCK_THRESHOLD_ENV}"
        )

    devfreq_dir = Path(
        os.environ.get(GPU_DEVFREQ_ENV, str(DEFAULT_GPU_DEVFREQ_DIR))
    ).expanduser()
    max_freq_hz = None
    try:
        max_freq_hz = int((devfreq_dir / "max_freq").read_text().strip())
    except (OSError, ValueError):
        pass

    if requested == "auto":
        source = "auto:max_freq" if max_freq_hz is not None else "auto:fallback"
        if max_freq_hz is not None and max_freq_hz <= low_threshold_hz:
            policy = "low_clock"
        elif max_freq_hz is not None and max_freq_hz <= mid_threshold_hz:
            policy = "mid_clock"
        else:
            policy = "balanced"
    else:
        policy = requested
        source = "environment"
    return Fp4DecodePolicyStatus(
        policy=policy,
        policy_id=DECODE_POLICY_IDS[policy],
        requested=requested,
        max_freq_hz=max_freq_hz,
        low_threshold_hz=low_threshold_hz,
        mid_threshold_hz=mid_threshold_hz,
        source=source,
    )


def configure_fp4_decode_policy() -> Fp4DecodePolicyStatus:
    global _DECODE_POLICY_STATUS
    status = resolve_fp4_decode_policy()
    namespace = _ops_namespace()
    if namespace is None or not _has_op("set_decode_policy"):
        raise RuntimeError("CUTLASS FP4 decode policy operator is unavailable")
    namespace.set_decode_policy(status.policy_id)
    _DECODE_POLICY_STATUS = status
    return status


def _candidate_extension_paths() -> list[Path]:
    paths: list[Path] = []
    env_path = os.environ.get(EXTENSION_ENV)
    if env_path:
        paths.append(Path(env_path).expanduser())
    paths.append(DEFAULT_EXTENSION_PATH)
    return paths


def load_cutlass_fp4_extension(
    path: str | os.PathLike[str] | None = None,
) -> bool:
    """Load this backend while retaining its independent policy and error state."""
    global _LOAD_ATTEMPTED, _LOAD_ERROR
    loaded, _LOAD_ERROR = load_extension(
        OP_NAMESPACE,
        REQUIRED_OPS,
        lambda: (
            [Path(path).expanduser()]
            if path is not None
            else _candidate_extension_paths()
        ),
        configure=configure_fp4_decode_policy,
        check_exists=True,
        missing_description="missing required operators",
    )
    _LOAD_ATTEMPTED = True
    return loaded


def maybe_load_cutlass_fp4_extension() -> bool:
    global _LOAD_ERROR
    if _ops_registered():
        if _DECODE_POLICY_STATUS is None:
            try:
                configure_fp4_decode_policy()
            except (ValueError, RuntimeError) as exc:
                _LOAD_ERROR = str(exc)
                return False
        return True
    if _LOAD_ATTEMPTED:
        return False
    return load_cutlass_fp4_extension()


def cuda_device_capability(device: torch.device | int | None = None) -> int | None:
    if not torch.cuda.is_available():
        return None
    if device is None:
        index = torch.cuda.current_device()
    elif isinstance(device, int):
        index = device
    else:
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
    major, minor = torch.cuda.get_device_capability(index)
    return major * 10 + minor


def fp4_backend_status(device: torch.device | int | None = None) -> Fp4BackendStatus:
    maybe_load_cutlass_fp4_extension()
    missing = [name for name in REQUIRED_OPS if not _has_op(name)]
    available_impls = [
        name for name, ops in IMPL_OPS.items() if all(_has_op(op) for op in ops)
    ]
    cc = cuda_device_capability(device)
    supported = None
    if not missing and cc is not None:
        try:
            supported = bool(_ops_namespace().supports_device(cc))
        except Exception:
            supported = False
    available = not missing and torch.cuda.is_available() and bool(supported)
    preferred_impl = None
    note = (
        "ready"
        if available
        else "missing CUTLASS FP4 extension or unsupported CUDA device"
    )
    if available:
        try:
            preferred_impl = select_fp4_impl()
        except Exception as exc:
            note = f"{note}; implementation selection failed: {exc}"
    return Fp4BackendStatus(
        available=available,
        missing_ops=missing,
        cuda_available=torch.cuda.is_available(),
        device_capability=cc,
        device_supported=supported,
        namespace=OP_NAMESPACE,
        note=note,
        available_impls=available_impls,
        preferred_impl=preferred_impl,
        extension_path=os.environ.get(EXTENSION_ENV) or str(DEFAULT_EXTENSION_PATH),
        load_error=_LOAD_ERROR,
        decode_policy=(
            _DECODE_POLICY_STATUS.to_dict()
            if _DECODE_POLICY_STATUS is not None
            else None
        ),
    )


def require_fp4_backend(device: torch.device | int | None = None) -> None:
    status = fp4_backend_status(device)
    if status.available:
        return
    raise RuntimeError(
        "CUTLASS FP4 Linear backend is unavailable: "
        f"{status.to_dict()}. Build/register a CUTLASS extension providing "
        f"`torch.ops.{OP_NAMESPACE}` FP4 Linear operators."
    )


def select_fp4_impl() -> str:
    requested = os.environ.get(IMPL_ENV, "gemm_bf16").lower()
    aliases = {
        "gemm": "gemm_bf16",
        "bf16": "gemm_bf16",
        "gemv": "gemv_fp4out",
        "fp4out": "gemv_fp4out",
    }
    requested = aliases.get(requested, requested)
    if requested not in IMPL_OPS:
        raise ValueError(
            f"{IMPL_ENV} must be one of {sorted(IMPL_OPS)}; got {requested!r}"
        )
    pack_op, forward_op = IMPL_OPS[requested]
    if _has_op(pack_op) and _has_op(forward_op):
        return requested
    if requested != "gemm_bf16":
        raise RuntimeError(
            f"requested CUTLASS FP4 impl {requested!r} is unavailable; "
            f"missing {pack_op} or {forward_op}"
        )
    return "gemv_fp4out"


def cutlass_silu_mul_bf16(
    gate_up: torch.Tensor, intermediate_size: int, interleaved: bool = False
) -> torch.Tensor:
    require_fp4_backend(gate_up.device)
    return _ops_namespace().silu_mul_bf16(
        gate_up, int(intermediate_size), bool(interleaved)
    )


class Fp4CutlassLinear(nn.Module):
    """CUTLASS NVFP4 W4A4 Linear module with BF16 output."""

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
        impl: str,
        fallback_linear: nn.Linear | None = None,
    ):
        super().__init__()
        self.register_buffer("packed_weight", packed_weight)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("metadata", metadata)
        self.register_buffer(
            "_weight_descriptor",
            torch.empty(0, dtype=torch.bfloat16, device=packed_weight.device),
            persistent=False,
        )
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.padded_out_features = int(metadata[0].item())
        self.padded_in_features = int(metadata[1].item())
        self.precision = "fp4"
        self.fp4_role = role
        self.fp4_target_name = target_name
        self.fp4_backend = "cutlass"
        self.fp4_impl = impl
        self.fp4_activation_mode = "fp4"
        self.backend = "cutlass_sm100_nvfp4_fp4_bf16"
        self.fallback_linear = fallback_linear

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, role: str = "linear", target_name: str = ""
    ):
        if not linear.weight.is_cuda:
            raise RuntimeError("Fp4CutlassLinear requires CUDA weights")
        require_fp4_backend(linear.weight.device)
        impl = select_fp4_impl()
        weight = linear.weight.detach().to(torch.bfloat16).contiguous()
        out_features, in_features = weight.shape
        padded_out = ((out_features + 31) // 32) * 32
        padded_in = ((in_features + 31) // 32) * 32
        if padded_out != out_features or padded_in != in_features:
            padded_w = torch.zeros(
                (padded_out, padded_in), dtype=weight.dtype, device=weight.device
            )
            padded_w[:out_features, :in_features] = weight
            weight = padded_w
        pack_op, _ = IMPL_OPS[impl]
        packed_weight, weight_scale, metadata = getattr(_ops_namespace(), pack_op)(
            weight, role, target_name
        )
        bias = (
            linear.bias.detach().to(torch.bfloat16).clone()
            if linear.bias is not None
            else None
        )
        if bias is not None and padded_out != out_features:
            padded_b = torch.zeros(
                (padded_out,), dtype=torch.bfloat16, device=weight.device
            )
            padded_b[:out_features] = bias
            bias = padded_b
        return cls(
            packed_weight=packed_weight,
            weight_scale=weight_scale,
            metadata=metadata,
            bias=bias,
            in_features=in_features,
            out_features=out_features,
            role=role,
            target_name=target_name,
            impl=impl,
        )

    @property
    def weight(self):
        if self.fallback_linear is not None:
            return self.fallback_linear.weight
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

    def forward(self, input_tensor: Any) -> torch.Tensor:
        if isinstance(input_tensor, PackedInputBundle):
            return self.forward_packed(input_tensor.for_precision("fp4"))
        if isinstance(input_tensor, PackedInput):
            return self.forward_packed(input_tensor)
        leading_shape = input_tensor.shape[:-1]
        _, forward_op = IMPL_OPS[self.fp4_impl]
        padded_input = self._pad_input(input_tensor.to(torch.bfloat16)).contiguous()
        return self._slice_output(
            getattr(_ops_namespace(), forward_op)(
                padded_input,
                self.packed_weight,
                self.weight_scale,
                self.metadata,
                self.bias,
                self.fp4_role,
                self.fp4_target_name,
            ),
            leading_shape,
        )

    def pack_input(
        self, input_tensor: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        packed = _ops_namespace().pack_activation_gemm_bf16(
            self._pad_input(input_tensor.to(torch.bfloat16)).contiguous()
        )
        return packed[0], packed[1]

    def forward_packed(
        self,
        packed_input: Any,
        input_scale: torch.Tensor | None = None,
        leading_shape: tuple[int, ...] | torch.Size | None = None,
    ) -> torch.Tensor:
        if input_scale is None and isinstance(packed_input, PackedInput):
            leading_shape = packed_input.shape
            input_scale = packed_input.scales
            packed_input = packed_input.data
        if input_scale is None or leading_shape is None:
            raise ValueError(
                "forward_packed requires a PackedFpActivation or (data, scale, leading_shape)"
            )
        output = _ops_namespace().linear_forward_packed_gemm_bf16(
            packed_input,
            input_scale,
            self.packed_weight,
            self.weight_scale,
            self.metadata,
            self.bias,
            self.fp4_role,
            self.fp4_target_name,
        )
        return self._slice_output(output, leading_shape)

    def forward_gelu(
        self,
        input_tensor: torch.Tensor,
        up: torch.Tensor | None = None,
        *,
        approximate: str = "tanh",
    ) -> torch.Tensor:
        """Fuse GELU (or gated GELU * up) + NVFP4 block-16 packing + GEMM."""
        packed = prepare_fp_activation(input_tensor, "fp4", up=up, gelu=approximate)
        return self.forward_packed(packed)

    def forward_swiglu(
        self,
        gate_up: torch.Tensor,
        intermediate_size: int,
        interleaved: bool = False,
    ) -> torch.Tensor:
        """Fuse SwiGLU, activation packing, and this FP4 down projection."""
        return _ops_namespace().linear_forward_swiglu_gemm_bf16(
            gate_up,
            int(intermediate_size),
            self.packed_weight,
            self.weight_scale,
            self.metadata,
            self.bias,
            self.fp4_role,
            self.fp4_target_name,
            bool(interleaved),
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"role={self.fp4_role!r}, target={self.fp4_target_name!r}, "
            f"impl={self.fp4_impl!r}"
        )
