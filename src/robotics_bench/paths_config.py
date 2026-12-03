"""JSON path configuration helper to avoid shell-wide ROBOTICS_* env pollution."""

from __future__ import annotations

import json
import os
from pathlib import Path


def load_paths_file(path: Path) -> dict[str, Path]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"Paths config file is missing: {resolved}")
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Paths config must be a JSON object: {resolved}")
    result: dict[str, Path] = {}
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Paths config entry {key!r} must map to a nonempty path string"
            )
        result[key.replace("-", "_")] = Path(value)
    return result


def add_paths_file_argument(parser) -> None:
    parser.add_argument(
        "--paths-file",
        type=Path,
        help="Optional JSON file mapping resource names to paths (replaces ROBOTICS_* env vars)",
    )


def resolve_path_args(args, mapping: dict[str, str]) -> dict[str, Path]:
    """Resolve resource paths with priority: CLI flag > --paths-file > legacy env var."""
    file_paths = (
        load_paths_file(args.paths_file) if getattr(args, "paths_file", None) else {}
    )
    unknown = set(file_paths) - set(mapping)
    if unknown:
        raise ValueError(f"Unknown keys in --paths-file: {sorted(unknown)}")
    resolved: dict[str, Path] = {}
    missing: list[str] = []
    for key, env_name in mapping.items():
        cli_value = getattr(args, key, None)
        if cli_value is not None:
            resolved[key] = Path(cli_value)
        elif key in file_paths:
            resolved[key] = file_paths[key]
        else:
            env_value = os.environ.get(env_name, "").strip()
            if env_value:
                resolved[key] = Path(env_value)
            else:
                missing.append(
                    f"--{key.replace('_', '-')} (or --paths-file / ${env_name})"
                )
    if missing:
        raise ValueError("Missing required resource path(s): " + ", ".join(missing))
    return resolved
