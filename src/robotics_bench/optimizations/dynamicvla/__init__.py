"""DynamicVLA optimization adapter."""

from .adapter import dynamicvla_fusion_spec, optimize_dynamicvla

__all__ = ["dynamicvla_fusion_spec", "optimize_dynamicvla", "prepare_bf16"]


def prepare_bf16(model):
    """Use BF16 for the VLM, expert and prefix projections. Keep action I/O in FP32."""
    import torch

    model.vlm_with_expert.to(dtype=torch.bfloat16)
    model.state_proj.to(dtype=torch.bfloat16)
    if hasattr(model, "mults_proj"):
        model.mults_proj.to(dtype=torch.bfloat16)
