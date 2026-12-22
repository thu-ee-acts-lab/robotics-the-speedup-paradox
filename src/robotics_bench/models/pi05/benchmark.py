"""Prepared random-weight PI05 model and inputs for forward timing."""

from types import SimpleNamespace

import torch


def build(*, steps, device, seed=0):
    from robotics_bench.models.lerobot_stubs import install_lerobot_stubs_if_missing

    install_lerobot_stubs_if_missing()
    from robotics_bench.models.pi05.modeling_pi05 import PI05Pytorch

    cfg = SimpleNamespace(
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        dtype="bfloat16",
        max_action_dim=32,
        chunk_size=50,
        n_action_steps=5,
        num_inference_steps=steps,
        min_period=4e-3,
        max_period=4.0,
        image_resolution=(224, 224),
        compile_model=False,
        compile_mode="default",
        gradient_checkpointing=False,
    )
    torch.manual_seed(seed)
    model = PI05Pytorch(cfg).eval().to(device=device)

    images = [
        torch.randn(1, 3, 224, 224, device=device, dtype=torch.bfloat16),
        torch.randn(1, 3, 224, 224, device=device, dtype=torch.bfloat16),
        torch.zeros(1, 3, 224, 224, device=device, dtype=torch.bfloat16),
    ]
    img_masks = [
        torch.ones(1, device=device, dtype=torch.bool),
        torch.ones(1, device=device, dtype=torch.bool),
        torch.zeros(1, device=device, dtype=torch.bool),
    ]
    tokens = torch.randint(1, 1000, (1, 200), device=device, dtype=torch.long)
    masks = torch.ones(1, 200, device=device, dtype=torch.bool)
    noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, device=device)

    def call(*, num_steps=steps):
        with torch.inference_mode():
            return model.sample_actions(
                images, img_masks, tokens, masks, noise=noise, num_steps=num_steps
            )

    meta = {
        "architecture": "PI0.5 (PaliGemma-2B + Gemma-300M Expert)",
        "steps": steps,
        "chunk_size": cfg.chunk_size,
        "text_tokens": 200,
        "scope": "model_forward",
    }
    return model, call, meta
