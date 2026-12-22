"""Prepared random-weight PiR2 model and inputs for forward timing."""

import torch

from .modeling_pir2 import PiR2Config, PiR2Model


def build(model_name, *, steps, device, seed=0):
    """Build standalone piR2 (GR00T-N1.7-LIBERO: Qwen3-VL 24V+16L + 4L VLSA + 32L DiT)."""
    if steps != 1:
        raise ValueError("piR2 implements one streaming DiT update per call")
    cfg = PiR2Config.libero_spatial()
    torch.manual_seed(seed)
    model = PiR2Model(cfg).eval().to(device=device, dtype=torch.bfloat16)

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
    image_mask = torch.zeros(1, cfg.text_seq_len, device=device, dtype=torch.bool)
    image_mask[0, visual_idx] = True
    state = torch.randn(1, 1, cfg.max_state_dim, device=device, dtype=torch.bfloat16)
    emb_id = torch.tensor([0], device=device, dtype=torch.long)
    buf = torch.randn(
        1, cfg.action_horizon, cfg.max_action_dim, device=device, dtype=torch.bfloat16
    )
    buf_t = torch.zeros(1, cfg.action_horizon, device=device, dtype=torch.bfloat16)
    noise = torch.randn(
        1, cfg.slide_steps, cfg.max_action_dim, device=device, dtype=torch.bfloat16
    )
    cached_vl = None
    if model_name == "pir2_dit_hit":
        with torch.inference_mode():
            cached_vl = model.encode_vlm(pixel_values, input_ids, visual_idx).detach()

    def call(stage_events=None):
        with torch.inference_mode():
            return model.predict_action(
                pixel_values,
                input_ids,
                visual_idx,
                image_mask,
                state,
                emb_id,
                buf,
                buf_t,
                noise,
                cached_vl_raw=cached_vl,
                stage_events=stage_events,
            )

    meta = {
        "architecture": (
            "piR2 GR00T-N1.7-LIBERO "
            + (
                "(1-step Streaming DiT Cache-HIT)"
                if model_name == "pir2_dit_hit"
                else "(Qwen3-VL 24V+16L + 4L VLSA + 32L AlternateVLDiT, 1-step Streaming)"
            )
        ),
        "steps": steps,
        "action_horizon": cfg.action_horizon,
        "vision_patches": cfg.num_vision_patches,
        "visual_tokens": cfg.num_visual_tokens,
        "text_seq_len": cfg.text_seq_len,
        "block_linears": model.block_linear_counts(),
        "has_stage_events": True,
        "scope": "dit_cache_hit" if model_name == "pir2_dit_hit" else "model_forward",
    }
    return model, call, meta
