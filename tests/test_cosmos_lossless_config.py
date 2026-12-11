"""CPU checks for Cosmos lossless fusion & preprocessing switches."""

import pytest

from robotics_bench.optimizations.config import (
    COSMOS_HOTSPOT_SWITCHES,
    OptimizationConfig,
)
from robotics_bench.optimizations.cosmos.adaln import optimize_cosmos_adaln_batch


def test_cosmos_lossless_switches_registered():
    for name in ("fast_preprocess", "adaln_batch", "qk_norm_rope"):
        assert name in COSMOS_HOTSPOT_SWITCHES
    cfg = OptimizationConfig(
        switches=("fast_preprocess", "adaln_batch", "qk_norm_rope"),
        precision="bf16",
    )
    assert set(cfg.enabled) == {"fast_preprocess", "adaln_batch", "qk_norm_rope"}


def test_adaln_batch_matches_reference_and_restores():
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class _DummyTEmbedder(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.proj = nn.Linear(d, d, bias=False)
            self.lora = nn.Linear(d, 3 * d, bias=False)

        def forward(self, t):
            return self.proj(t), self.lora(t)

    class _DummyBlock(nn.Module):
        def __init__(self, d, r):
            super().__init__()
            self.use_adaln_lora = True
            for name in (
                "adaln_modulation_self_attn",
                "adaln_modulation_cross_attn",
                "adaln_modulation_mlp",
            ):
                setattr(
                    self,
                    name,
                    nn.Sequential(
                        nn.SiLU(),
                        nn.Linear(d, r, bias=False),
                        nn.Linear(r, 3 * d, bias=False),
                    ),
                )

        def forward(self, emb, lora):
            outs = []
            for name in (
                "adaln_modulation_self_attn",
                "adaln_modulation_cross_attn",
                "adaln_modulation_mlp",
            ):
                mod = getattr(self, name)(emb)
                if self.use_adaln_lora:
                    mod = mod + lora
                outs.append(mod)
            return outs

    class _DummyNet(nn.Module):
        def __init__(self, n_blocks=3, d=64, r=16):
            super().__init__()
            self.t_embedder = _DummyTEmbedder(d)
            self.t_embedding_norm = nn.LayerNorm(d)
            self.blocks = nn.ModuleList([_DummyBlock(d, r) for _ in range(n_blocks)])

        def forward(self, t):
            emb, lora = self.t_embedder(t)
            emb = self.t_embedding_norm(emb)
            return [b(emb, lora) for b in self.blocks]

    torch.manual_seed(0)
    net = _DummyNet(n_blocks=3, d=64, r=16).eval()
    t = torch.randn(2, 5, 64)
    with torch.no_grad():
        ref = net(t)
        with optimize_cosmos_adaln_batch(net) as report:
            assert report["enabled"] is True
            assert report["batched_mlps"] == 9
            got = net(t)
            for rb, gb in zip(ref, got):
                for r_t, g_t in zip(rb, gb):
                    assert torch.allclose(r_t, g_t, atol=1e-5, rtol=1e-5)
        assert all(b.use_adaln_lora is True for b in net.blocks)
        restored = net(t)
        for rb, sb in zip(ref, restored):
            for r_t, s_t in zip(rb, sb):
                assert torch.equal(r_t, s_t)
