"""Prepared random-weight Psi0 model and inputs for forward timing."""

import torch

from .modeling_psi0 import Psi0Config, Psi0Model


def build(model_name, *, steps, device, seed=0):
    """Build standalone Psi0 (Qwen3-VL-2B + 6-block Flow-Matching Action DiT)."""
    cfg = (
        Psi0Config.sonic() if model_name == "psi0_sonic" else Psi0Config.decoupled_wbc()
    )
    cfg.num_inference_steps = steps
    torch.manual_seed(seed)
    model = Psi0Model(cfg).eval().to(device=device, dtype=torch.bfloat16)

    patch_dim = (
        3
        * cfg.vision_temporal_patch_size
        * cfg.vision_patch_size
        * cfg.vision_patch_size
    )
    pixel_values = torch.randn(
        cfg.num_vision_patches, patch_dim, device=device, dtype=torch.bfloat16
    )
    input_ids = torch.randint(
        1, 1000, (1, cfg.text_seq_len), device=device, dtype=torch.long
    )
    visual_idx = torch.arange(
        cfg.text_visual_start,
        cfg.text_visual_start + cfg.num_visual_tokens,
        device=device,
        dtype=torch.long,
    )
    states = torch.randn(1, 1, cfg.odim, device=device, dtype=torch.bfloat16)
    noise = torch.randn(
        1, cfg.action_chunk_size, cfg.action_dim, device=device, dtype=torch.bfloat16
    )

    def call(stage_events=None, *, num_steps=steps):
        with torch.inference_mode():
            return model.predict_action(
                pixel_values,
                input_ids,
                visual_idx,
                states,
                noise,
                num_steps=num_steps,
                stage_events=stage_events,
            )

    meta = {
        "architecture": (
            f"Psi0 ({'78-D SONIC' if model_name == 'psi0_sonic' else '36-D Decoupled-WBC'}: "
            "Qwen3-VL-2B + 6L Dual-Stream Flow DiT)"
        ),
        "steps": steps,
        "action_dim": cfg.action_dim,
        "state_dim": cfg.odim,
        "action_chunk_size": cfg.action_chunk_size,
        "vision_patches": cfg.num_vision_patches,
        "visual_tokens": cfg.num_visual_tokens,
        "text_seq_len": cfg.text_seq_len,
        "block_linears": model.block_linear_counts(),
        "has_stage_events": True,
        "scope": "model_forward",
    }
    return model, call, meta
