"""CPU-only checks for ModelFusionSpec and dynamicvla_fusion_spec discovery."""

import pytest

from robotics_bench.optimizations.config import OptimizationConfig
from robotics_bench.optimizations.dynamicvla import dynamicvla_fusion_spec
from robotics_bench.optimizations.fusion_template import (
    ActQuantBoundary,
    ModelFusionSpec,
    NormQuantBoundary,
)


def test_dynamicvla_fusion_spec_discovers_all_4_rule_boundaries():
    torch = pytest.importorskip("torch")

    class _DummyRMSNorm(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(dim))
            self.variance_epsilon = 1e-6

    class _DummyAttn(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.q_proj = torch.nn.Linear(dim, dim, bias=False)
            self.k_proj = torch.nn.Linear(dim, dim, bias=False)
            self.v_proj = torch.nn.Linear(dim, dim, bias=False)
            self.o_proj = torch.nn.Linear(dim, dim, bias=False)

    class _DummyMLP(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.gate_proj = torch.nn.Linear(dim, dim * 2, bias=False)
            self.up_proj = torch.nn.Linear(dim, dim * 2, bias=False)
            self.down_proj = torch.nn.Linear(dim * 2, dim, bias=False)

    class _DummyLayer(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.input_layernorm = _DummyRMSNorm(dim)
            self.self_attn = _DummyAttn(dim)
            self.post_attention_layernorm = _DummyRMSNorm(dim)
            self.mlp = _DummyMLP(dim)

    class _DummyDynamicVLA(torch.nn.Module):
        def __init__(self, dim=128):
            super().__init__()
            self.text_model = torch.nn.Module()
            self.text_model.layers = torch.nn.ModuleList([_DummyLayer(dim)])
            self.lm_expert = torch.nn.Module()
            self.lm_expert.layers = torch.nn.ModuleList([_DummyLayer(dim)])

    model = _DummyDynamicVLA(dim=128)
    spec = dynamicvla_fusion_spec(model, scopes=("text", "expert"))
    assert isinstance(spec, ModelFusionSpec)
    assert spec.model_name == "dynamicvla"
    assert len(spec.norm_boundaries) == 4
    assert all(isinstance(b, NormQuantBoundary) for b in spec.norm_boundaries)
    assert all(len(b.live_consumers()) >= 2 for b in spec.norm_boundaries)
    assert len(spec.act_boundaries) == 2
    assert all(
        isinstance(b, ActQuantBoundary) and b.act_kind == "silu_mul"
        for b in spec.act_boundaries
    )
    assert len(spec.sibling_groups) == 4
    selected = [
        n
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and spec.candidate_selector(n) in ("text", "expert")
    ]
    assert len(selected) == 14


def test_rmsnorm_quant_switch_is_registered():
    cfg = OptimizationConfig(switches=("rmsnorm_quant",), precision="int8")
    assert "rmsnorm_quant" in cfg.enabled
