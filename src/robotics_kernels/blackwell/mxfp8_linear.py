"""Locally owned CUTLASS MXFP8 pack and GEMM backend."""

from __future__ import annotations

from functools import partial
import os
from pathlib import Path

from robotics_kernels.blackwell.extension_loader import (
    load_extension,
    operator_namespace,
)


OP_NAMESPACE = "robotics_mxfp8"
EXTENSION_ENV = "ROBOTICS_MXFP8_SO"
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
DEFAULT_EXTENSION_PATH = (
    Path(__file__).resolve().parents[3]
    / "build"
    / "robotics_mxfp8"
    / "robotics_mxfp8_ext.so"
)
_LOAD_ERROR: str | None = None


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


_namespace = partial(operator_namespace, OP_NAMESPACE)


def load_mxfp8_extension(
    path: str | os.PathLike[str] | None = None,
) -> bool:
    """Load this backend while retaining its independent policy and error state."""
    global _LOAD_ERROR
    loaded, _LOAD_ERROR = load_extension(
        OP_NAMESPACE,
        ("pack", "linear"),
        lambda: [
            Path(path).expanduser()
            if path
            else Path(
                os.environ.get(EXTENSION_ENV, DEFAULT_EXTENSION_PATH)
            ).expanduser()
        ],
        missing_description="missing MXFP8 operators",
    )
    return loaded


def mxfp8_ops():
    if not load_mxfp8_extension():
        raise RuntimeError(f"MXFP8 extension is unavailable: {_LOAD_ERROR}")
    return _namespace()


def scale_storage_size(rows: int, columns: int) -> int:
    return ((int(rows) + 127) // 128) * ((int(columns) + 127) // 128) * 512
