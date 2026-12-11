"""Resolve owned CUDA sources and their pinned, packaged CUTLASS headers."""

import json
from pathlib import Path


def build_inputs(source: str = "integer_gemm.cu") -> dict[str, object]:
    package = Path(__file__).resolve().parent
    dependency = package / "third_party/cutlass"
    sources = [package / "csrc" / source]
    includes = [dependency / "include", dependency / "tools/util/include"]
    provenance_path = dependency / "PROVENANCE.json"
    paths = [*sources, *includes, provenance_path]
    if any(not p.exists() for p in paths):
        raise FileNotFoundError(
            f"Owned CUDA source ({source}) or packaged CUTLASS headers are missing"
        )
    if any(not p.resolve().is_relative_to(package) for p in paths):
        raise ValueError("CUTLASS build inputs must reside inside the robotics package")
    provenance = json.loads(provenance_path.read_text())
    return {
        "sources": [str(p) for p in sources],
        "include_paths": [str(p) for p in includes],
        "cutlass_revision": provenance["revision"],
    }
