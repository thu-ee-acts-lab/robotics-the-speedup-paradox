"""Shared packed-activation interfaces across Ampere/Ada INT and Blackwell FP kernels."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


class PackedInput:
    """Base interface for single-precision packed activation tensors."""

    data: torch.Tensor
    scales: torch.Tensor
    shape: tuple[int, ...]
    logical_k: int
    format_version: str

    def with_leading_shape(self, leading_shape: tuple[int, ...]) -> PackedInput:
        return replace(self, shape=tuple(leading_shape))


class PackedInputBundle:
    """Base interface for multi-format packed activation containers."""

    packs: dict[Any, PackedInput]

    def select_for(self, consumer: Any) -> PackedInput:
        raise NotImplementedError

    @property
    def shape(self) -> tuple[int, ...]:
        first = next(iter(self.packs.values()))
        return (*first.shape, first.logical_k)

    def to(self, *args: Any, **kwargs: Any) -> PackedInputBundle:
        return self

    def with_leading_shape(self, leading_shape: tuple[int, ...]) -> PackedInputBundle:
        raise NotImplementedError
