"""Shared model-agnostic primitives for inference optimization adapters.

Centralizes linear packing, low-precision Linear construction, PreQuant backend
resolution, packed-input dispatch, and side-stream CUDA Graph capture/replay.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import nn

from robotics_kernels.common.packed import PackedInput, PackedInputBundle


def pack_linears(linears: Sequence[nn.Linear]) -> nn.Linear:
    """Concatenate sibling ``nn.Linear`` layers along ``out_features``."""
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
        bias = torch.cat([m.bias.detach() for m in linears], dim=0).contiguous()
        merged.bias.data.copy_(bias)
    return merged.eval()


def resolve_quant_spec(precision: str) -> int | str | None:
    """Map precision name to integer bit width, Blackwell FP tag, or ``None``."""
    return {
        "int8": 8,
        "int4": 4,
        "fp8": "fp8",
        "fp4": "fp4",
        "bf16": None,
    }[precision]


def quantize_linear(
    module: nn.Linear,
    *,
    precision: str,
    tactic: int = 0,
    pack_reuse: bool = False,
    biasless: bool = False,
    role: str = "linear",
    target_name: str = "",
    bits_override: int | None = None,
) -> nn.Module:
    """Convert one ``nn.Linear`` to the selected Ampere/Ada INT or Blackwell FP Linear."""
    if precision in ("int8", "int4"):
        from robotics_kernels.ampere_ada.integer import (  # lazy import: optional triton/CUDA backend
            IntegerLinear,
        )

        bits = (
            bits_override
            if bits_override is not None
            else (8 if precision == "int8" else 4)
        )
        return IntegerLinear.from_linear(
            module,
            bits=bits,
            tactic=tactic,
            pack_reuse=pack_reuse,
            biasless_epilogue=biasless and module.bias is None,
        )
    if precision == "fp8":
        from robotics_kernels.blackwell.fp8_linear import (  # lazy import: optional Blackwell backend
            Fp8CutlassLinear,
        )

        return Fp8CutlassLinear.from_linear(module, role=role, target_name=target_name)
    if precision == "fp4":
        from robotics_kernels.blackwell.fp4_linear import (  # lazy import: optional Blackwell backend
            Fp4CutlassLinear,
        )

        return Fp4CutlassLinear.from_linear(module, role=role, target_name=target_name)
    raise ValueError(f"Unsupported quantization precision: {precision!r}")


def resolve_prequant(precision: str):
    """Return the Triton Rule-1 PreQuant module matching ``precision``."""
    if precision in ("fp8", "fp4"):
        from robotics_kernels.blackwell import (  # lazy import: optional triton/CUDA backend
            prequant as pq,
        )

        return pq
    from robotics_kernels.ampere_ada import (  # lazy import: optional triton/CUDA backend
        prequant as pq,
    )

    return pq


def call_linear(linear: nn.Module, x: Any) -> torch.Tensor:
    """Dispatch a tensor, ``PackedInput``, or ``PackedInputBundle`` to ``linear``."""
    if isinstance(x, PackedInput):
        return linear.forward_packed(x)
    if isinstance(x, PackedInputBundle):
        return linear.forward_packed(x.select_for(linear))
    return linear(x)


def _clone_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone().contiguous()
    if isinstance(obj, tuple):
        return tuple(_clone_tree(v) for v in obj)
    if isinstance(obj, list):
        return [_clone_tree(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _clone_tree(v) for k, v in obj.items()}
    return obj


def _copy_tree(dst: Any, src: Any) -> None:
    if isinstance(dst, torch.Tensor):
        dst.copy_(src)
    elif isinstance(dst, (list, tuple)):
        for d, s in zip(dst, src):
            _copy_tree(d, s)
    elif isinstance(dst, dict):
        for k, d in dst.items():
            _copy_tree(d, src[k])


def capture_cuda_graph(
    fn: Callable[[], Any],
    device: torch.device | str | int,
    *,
    warmup: int = 2,
) -> tuple[torch.cuda.CUDAGraph, Any]:
    """Warm up ``fn`` on a side stream and capture it into a ``torch.cuda.CUDAGraph``."""
    current = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    current.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = fn()
    current.wait_stream(stream)
    return graph, output


class StageGraphCache:
    """Shape-keyed CUDA Graph cache supporting nested tensor/list/dict inputs."""

    def __init__(self, *, warmup: int = 2):
        self._warmup = warmup
        self._entries: dict[Any, tuple[torch.cuda.CUDAGraph, tuple[Any, ...], Any]] = {}
        self.captures = 0
        self.replays = 0

    def clear(self) -> None:
        self._entries.clear()

    def run(
        self,
        key: Any,
        device: torch.device | str | int,
        fn: Callable[..., Any],
        *inputs: Any,
        clone_output: bool = False,
    ) -> Any:
        entry = self._entries.get(key)
        if entry is None:
            static_inputs = tuple(_clone_tree(x) for x in inputs)
            graph, static_out = capture_cuda_graph(
                lambda: fn(*static_inputs), device, warmup=self._warmup
            )
            entry = (graph, static_inputs, static_out)
            self._entries[key] = entry
            self.captures += 1
        graph, static_inputs, static_out = entry
        for dst, src in zip(static_inputs, inputs):
            _copy_tree(dst, src)
        graph.replay()
        self.replays += 1
        return _clone_tree(static_out) if clone_output else static_out
