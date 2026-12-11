"""PI0.5 / LeRobot policy factory wrapper binding the owned runtime and optimizations."""

from contextlib import ExitStack, contextmanager
from types import FunctionType

from .adapter import optimize_pi05


@contextmanager
def owned_pi05_factory(evaluator, config):
    """Retain upstream environment/processor setup and own the executed policy.

    Clone the factory function's globals rather than modifying the installed
    LeRobot module or its registry. Changes to this evaluator are restored.
    """
    from robotics_bench.models.pi05.modeling_pi05 import (  # lazy import: optional LeRobot/transformers stack
        PI05Policy,
    )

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
