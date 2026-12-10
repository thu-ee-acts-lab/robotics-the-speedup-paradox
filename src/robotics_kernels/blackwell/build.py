"""Resolve owned Blackwell CUDA sources and explicit CUTLASS include paths."""

from __future__ import annotations

from pathlib import Path


SOURCES = {
    "fp4": ("fp4_cutlass_linear.cu", "robotics_cutlass_fp4"),
    "fp8": ("fp8_cutlass_linear.cu", "robotics_cutlass_fp8"),
    "mxfp8": ("mxfp8_cutlass_linear.cu", "robotics_mxfp8"),
}
BACKEND_GROUPS = {
    "core": ("fp8", "fp4", "mxfp8"),
    "all": tuple(SOURCES.keys()),
}


def build_inputs(backend: str, cutlass_root: Path) -> dict[str, object]:
    """Return owned source path, operator namespace, and CUTLASS include paths."""
    if backend not in SOURCES:
        raise ValueError(f"Unknown Blackwell backend: {backend!r}")
    source_name, namespace = SOURCES[backend]
    package = Path(__file__).resolve().parent
    source = package / "csrc" / source_name
    includes = [
        Path(cutlass_root) / "include",
        Path(cutlass_root) / "tools/util/include",
    ]
    if not source.is_file():
        raise FileNotFoundError(f"Missing Blackwell CUDA source: {source}")
    for path in includes:
        if not path.is_dir():
            raise FileNotFoundError(f"Missing CUTLASS directory: {path}")
    return {
        "namespace": namespace,
        "sources": [str(source)],
        "include_paths": [str(path) for path in includes],
    }
