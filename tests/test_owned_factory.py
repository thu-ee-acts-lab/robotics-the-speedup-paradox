"""A freshly loaded policy must enter eval mode before optimization installation."""

from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
import sys


def test_factory_sets_eval_before_optimization(monkeypatch):
    from robotics_bench.optimizations.config import OptimizationConfig
    from robotics_bench.optimizations.pi05 import factory as pi05_factory

    class Policy:
        def __init__(self):
            self.model = SimpleNamespace(training=True)

        def eval(self):
            self.model.training = False
            return self

    owned = ModuleType("robotics_bench.models.pi05.modeling_pi05")
    owned.PI05Policy = Policy

    @contextmanager
    def optimize(model, config):
        assert not model.training, "Optimizer received a training-mode policy"
        yield {"installed": True}

    monkeypatch.setitem(sys.modules, owned.__name__, owned)
    monkeypatch.setattr(pi05_factory, "optimize_pi05", optimize)
    namespace = {"get_policy_class": lambda name: Policy}
    exec('def make_policy():\n    return get_policy_class("pi05")()\n', namespace)
    original = namespace["make_policy"]
    evaluator = SimpleNamespace(make_lerobot_policy=original)
    with pi05_factory.owned_pi05_factory(evaluator, OptimizationConfig()) as reports:
        policy = evaluator.make_lerobot_policy()
        assert not policy.model.training
        assert reports == [{"installed": True}]
    assert evaluator.make_lerobot_policy is original
