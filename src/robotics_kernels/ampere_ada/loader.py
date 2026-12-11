"""JIT compilation helper for Ampere/Ada CUTLASS C++/CUDA extensions."""

from __future__ import annotations

import os

from .build import build_inputs


def compile_extension(name: str, source: str) -> None:
    """Compile and register a package-owned CUTLASS CUDA extension."""
    inputs = build_inputs(source)
    from torch.utils.cpp_extension import (
        load,
    )  # lazy import: compile-only extension loader

    os.environ.setdefault("MAX_JOBS", "2")
    load(
        name=name,
        sources=inputs["sources"],
        extra_include_paths=inputs["include_paths"],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "-lineinfo",
        ],
        is_python_module=False,
        verbose=False,
    )
