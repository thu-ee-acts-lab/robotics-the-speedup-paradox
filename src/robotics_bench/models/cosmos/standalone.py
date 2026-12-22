"""Build the owned Cosmos DiT without the external training and checkpoint stack."""

from dataclasses import dataclass
from enum import Enum
import importlib.util
import logging
import sys
from types import ModuleType

import torch
import torch.nn.functional as F


def _install_cosmos_stubs_if_missing():
    """Allow importing owned minimal_v4_dit.py on bare devices without cosmos_policy."""
    if (
        "cosmos_policy" in sys.modules
        or importlib.util.find_spec("cosmos_policy") is not None
    ):
        return

    def _register(name: str, attrs: dict | None = None):
        mod = sys.modules.get(name)
        if mod is None:
            mod = ModuleType(name)
            mod.__path__ = []
            sys.modules[name] = mod
        if attrs:
            for k, v in attrs.items():
                setattr(mod, k, v)
        return mod

    for pkg in (
        "cosmos_policy",
        "cosmos_policy._src",
        "cosmos_policy._src.imaginaire",
        "cosmos_policy._src.imaginaire.utils",
        "cosmos_policy._src.predict2",
        "cosmos_policy._src.predict2.modules",
        "cosmos_policy._src.predict2.networks",
        "cosmos_policy._src.predict2.utils",
    ):
        _register(pkg)

    def _sdpa_attention(q, k, v, backend="torch", **_kwargs):
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return out.transpose(1, 2).reshape(q.shape[0], q.shape[1], -1)

    class _DataType(Enum):
        IMAGE = "image"
        VIDEO = "video"

    @dataclass
    class _SACConfig:
        mode: str = "none"

        def get_context_fn(self):
            return None

    class _DummyOp:
        pass

    class _WeightTrainingStat(torch.nn.Module):
        pass

    _register(
        "cosmos_policy._src.predict2.utils.kv_cache",
        {"AttentionOpWithKVCache": _DummyOp, "KVCacheConfig": _DummyOp},
    )
    _register("cosmos_policy._src.imaginaire.attention", {"attention": _sdpa_attention})
    _register(
        "cosmos_policy._src.imaginaire.utils", {"log": logging.getLogger("cosmos_stub")}
    )
    _register(
        "cosmos_policy._src.imaginaire.utils.context_parallel",
        {"split_inputs_cp": lambda x, *a, **kw: x},
    )
    _register("cosmos_policy._src.predict2.conditioner", {"DataType": _DataType})
    _register(
        "cosmos_policy._src.predict2.modules.neighborhood_attn",
        {"NeighborhoodAttention": _DummyOp},
    )
    _register(
        "cosmos_policy._src.predict2.networks.a2a_cp",
        {"MinimalA2AAttnOp": _DummyOp, "NattenA2AAttnOp": _DummyOp},
    )
    _register(
        "cosmos_policy._src.predict2.networks.model_weights_stats",
        {"WeightTrainingStat": _WeightTrainingStat},
    )
    _register(
        "cosmos_policy._src.predict2.networks.selective_activation_checkpoint",
        {"SACConfig": _SACConfig},
    )


def build_cosmos_net(*, attn_backend: str, device: str, conditioned=False, seed=0):
    _install_cosmos_stubs_if_missing()
    from robotics_bench.models.cosmos import minimal_v4_dit as dit

    if attn_backend == "auto":
        backend = "transformer_engine" if dit._HAS_TRANSFORMER_ENGINE else "torch"
    else:
        backend = attn_backend

    model_class = dit.MiniTrainDIT
    if conditioned:
        from robotics_bench.models.cosmos.minimal_v1_lvg_dit import MinimalV1LVGDiT

        model_class = MinimalV1LVGDiT
    torch.manual_seed(seed)
    net = (
        model_class(
            max_img_h=240,
            max_img_w=240,
            max_frames=128,
            in_channels=16,
            out_channels=16,
            patch_spatial=2,
            patch_temporal=1,
            concat_padding_mask=True,
            model_channels=2048,
            num_blocks=28,
            num_heads=16,
            mlp_ratio=4.0,
            atten_backend=backend,
            crossattn_emb_channels=1024,
            use_adaln_lora=True,
            adaln_lora_dim=256,
            pos_emb_cls="rope3d",
            rope_enable_fps_modulation=False,
        )
        .eval()
        .to(device=device, dtype=torch.bfloat16)
    )
    return dit, backend, net
