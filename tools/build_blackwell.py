#!/usr/bin/env python3
"""Build an explicitly selected, repository-owned Blackwell extension."""

import argparse
import os
from pathlib import Path

from robotics_kernels.blackwell.build import BACKEND_GROUPS, SOURCES, build_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=[*SOURCES, *BACKEND_GROUPS], required=True)
    parser.add_argument("--cutlass-root", type=Path, required=True)
    parser.add_argument(
        "--arch",
        required=True,
        help="Explicit CUDA target, e.g. 10.0a or 11.0a; requires a compatible toolkit",
    )
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    backends = BACKEND_GROUPS.get(args.backend, (args.backend,))
    os.environ["TORCH_CUDA_ARCH_LIST"] = args.arch
    os.environ.setdefault("MAX_JOBS", "2")
    from torch.utils.cpp_extension import load  # lazy import: compile-only CLI

    for backend in backends:
        inputs = build_inputs(backend, args.cutlass_root)
        namespace = inputs["namespace"]
        output = (
            args.build_dir / namespace
            if args.build_dir and len(backends) > 1
            else (args.build_dir or root / "build" / namespace)
        )
        output.mkdir(parents=True, exist_ok=True)
        library = load(
            name=namespace + "_ext",
            sources=inputs["sources"],
            build_directory=str(output),
            extra_include_paths=inputs["include_paths"],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                "--use_fast_math",
                "--expt-relaxed-constexpr",
                "-lineinfo",
            ],
            is_python_module=False,
            verbose=args.verbose,
        )
        print(library)


if __name__ == "__main__":
    main()
