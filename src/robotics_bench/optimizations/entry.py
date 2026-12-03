"""CPU argument definitions and optional policy factory integration."""

from contextlib import contextmanager, ExitStack
from types import FunctionType
from .config import (
    OptimizationConfig,
    PRECISIONS,
    PRESETS,
    SCOPES,
    SWITCHES,
    TACTIC_IDS,
    expand_switches,
)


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
    config = OptimizationConfig(
        switches=switches,
        precision=args.precision,
        scopes=tuple(args.quant_scope or (("text",) if model == "pi05" else ("dit",))),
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


@contextmanager
def owned_pi05_factory(evaluator, config):
    """Retain upstream environment/processor setup and own the executed policy.

    Clone the factory function's globals rather than modifying the installed
    LeRobot module or its registry. Changes to this evaluator are restored.
    """
    from robotics_bench.models.pi05.modeling_pi05 import PI05Policy
    from .pi05 import optimize_pi05

    original = evaluator.make_lerobot_policy
    namespace = dict(original.__globals__)
    original_class = namespace["get_policy_class"]
    namespace["get_policy_class"] = lambda name: (
        PI05Policy if name == "pi05" else original_class(name)
    )
    factory = FunctionType(
        original.__code__,
        namespace,
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    factory.__kwdefaults__ = original.__kwdefaults__
    reports = []
    with ExitStack() as stack:

        def make(*args, **kwargs):
            policy = factory(*args, **kwargs)
            policy.eval()
            reports.append(stack.enter_context(optimize_pi05(policy.model, config)))
            return policy

        evaluator.make_lerobot_policy = make
        try:
            yield reports
        finally:
            evaluator.make_lerobot_policy = original
