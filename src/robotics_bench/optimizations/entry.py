"""CPU argument definitions for optimization configurations."""

from .config import (
    OptimizationConfig,
    PRECISIONS,
    PRESETS,
    SCOPES,
    SWITCHES,
    TACTIC_IDS,
    expand_switches,
)

DEFAULT_SCOPES = {
    "pi05": ("text",),
    "cosmos": ("dit",),
    "psi0": ("vision", "text", "dit"),
    "pir2": ("vision", "text", "dit"),
    "dynamicvla": ("text", "expert"),
}


def add_arguments(parser, *, include_runtime=True):
    if include_runtime:
        parser.add_argument(
            "--model-runtime", choices=("owned", "native"), default="owned"
        )
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS),
        help="Optional switch bundle expanded before --enable",
    )
    parser.add_argument(
        "--enable",
        action="append",
        choices=SWITCHES,
        default=[],
        help="Enable one independent optimization (repeatable)",
    )
    parser.add_argument("--precision", choices=PRECISIONS, default="bf16")
    parser.add_argument("--quant-scope", action="append", choices=SCOPES)
    parser.add_argument("--integer-tactic", type=int, choices=TACTIC_IDS, default=0)
    parser.add_argument(
        "--quant-tier",
        type=int,
        choices=range(11),
        help="Cosmos appendix tier: 0=W8A8, 1..10 progressively W4A4",
    )


def configuration(args, model="pi05"):
    switches = expand_switches(args.enable, getattr(args, "preset", None))
    default_scopes = DEFAULT_SCOPES.get(model, ("dit",))
    config = OptimizationConfig(
        switches=switches,
        precision=args.precision,
        scopes=tuple(args.quant_scope or default_scopes),
        tactic=args.integer_tactic,
        quant_tier=getattr(args, "quant_tier", None),
    )
    if getattr(args, "model_runtime", "owned") == "native" and (
        config.enabled or config.precision != "bf16"
    ):
        raise ValueError("Local optimizations require --model-runtime owned")
    return config.validate_for_model(model)


def from_dict(data):
    return OptimizationConfig(
        switches=tuple(data["switches"]),
        precision=data["precision"],
        scopes=tuple(data["scopes"]),
        tactic=data["tactic"],
        quant_tier=data.get("quant_tier"),
    )
