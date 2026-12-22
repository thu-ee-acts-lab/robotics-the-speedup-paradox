"""Random-weight Cosmos action inference with a prepared language embedding."""

from contextlib import nullcontext
import math
from types import SimpleNamespace

import torch

from .synthetic_wan_vae import SyntheticWanTokenizer


def schedule(steps):
    """EDM sigma grid, with the last evaluation producing the clean prediction."""
    if steps < 1:
        raise ValueError("Expected positive denoising steps")
    start, end = 80 ** (1 / 7), 0.002 ** (1 / 7)
    return [(start + (end - start) * i / max(1, steps - 1)) ** 7 for i in range(steps)]


def sample(policy, initial, condition, sigmas):
    """Cosmos 2AB update with an Euler first step and clean last step."""
    x = initial * sigmas[0]
    previous = None
    for i, sigma in enumerate(sigmas):
        clean = policy.denoise(x, sigma, condition)
        if i + 1 == len(sigmas):
            return clean
        ratio = sigmas[i + 1] / sigma
        prediction = clean
        if previous is not None:
            dt = -math.log(ratio)
            previous_dt = math.log(sigmas[i - 1] / sigma)
            coefficient = (dt / (1 - ratio) - 1) / previous_dt
            prediction = clean + coefficient * (clean - previous)
        x = ratio * x + (1 - ratio) * prediction
        previous = clean


def video_input(cameras):
    # Frame 0 is blank. Each later latent has four pixel frames.
    blank = torch.full_like(cameras[:, :, :1], -1)
    frames = torch.cat([blank, cameras, blank, blank, cameras, blank], dim=2)
    return torch.cat([blank, frames.repeat_interleave(4, dim=2)], dim=2)


def read_actions(latents, index, horizon):
    """Average all full repetitions in the action latent as in cosmos_utils."""
    frame = latents[:, :, index].flatten(1)
    width = 7 * horizon
    repeated = frame[:, : frame.shape[1] // width * width]
    return repeated.reshape(len(frame), -1, horizon, 7).mean(dim=1).float()


class CosmosAction:
    def __init__(self, net, *, suite, device, steps):
        self.net = net
        self.steps = steps
        self.horizon = 32 if suite == "robocasa" else 16
        cameras = 3 if suite == "robocasa" else 2
        n = 2 + cameras
        t = 2 * n + 1
        self.config = SimpleNamespace(
            state_t=t,
            min_num_conditional_frames=n,
            max_num_conditional_frames=n,
            use_flowunipc_scheduler=False,
            denoise_replace_gt_frames=True,
        )
        self.boundary = dict(
            suite=suite,
            action_horizon=self.horizon,
            image_keys=("primary_image", "secondary_image", "wrist_image")
            if cameras == 3
            else ("primary_image", "wrist_image"),
            use_proprio=True,
        )
        self.tokenizer = SyntheticWanTokenizer(device=device, dtype=torch.bfloat16)
        self.images = (
            torch.rand(1, 3, cameras, 224, 224, device=device, dtype=torch.bfloat16) * 2
            - 1
        )
        self.proprio = torch.randn(1, 9, device=device, dtype=torch.float32)
        self.text = torch.randn(1, 512, 1024, device=device, dtype=torch.bfloat16)
        self.noise = torch.randn(1, 16, t, 28, 28, device=device, dtype=torch.float32)
        self.mask = torch.zeros(1, 1, t, 28, 28, device=device, dtype=torch.bfloat16)
        self.mask[:, :, :n] = 1
        self.fps = torch.tensor([16.0], device=device, dtype=torch.bfloat16)
        self.pad = torch.zeros(1, 1, 28, 28, device=device, dtype=torch.bfloat16)

    def denoise(self, x, sigma, condition):
        # Clean state and camera slots stay fixed through every denoising call.
        sigma_data = 0.5
        denom = math.hypot(sigma, sigma_data)
        mask = condition.condition_video_input_mask_B_C_T_H_W
        cond = condition.gt_frames
        value = cond * mask / sigma_data + x * (1 - mask) / denom
        timesteps = torch.full(
            (1, self.config.state_t),
            math.log(sigma) / 4,
            device=x.device,
            dtype=torch.bfloat16,
        )
        timesteps[:, : self.config.min_num_conditional_frames] = math.log(0.0001) / 4
        pred = self.net(
            value.bfloat16(),
            timesteps,
            self.text,
            condition_video_input_mask_B_C_T_H_W=mask,
            fps=self.fps,
            padding_mask=self.pad,
        ).float()
        clean = x * (sigma_data / denom) ** 2 + pred * (sigma * sigma_data / denom)
        return cond * mask + clean * (1 - mask)

    @torch.inference_mode()
    def __call__(self):
        context = getattr(self, "_robotics_action_only_context", None)
        with context(**self.boundary) if context else nullcontext():
            latent = self.tokenizer.encode(video_input(self.images)).float()
            state = latent[:, :, 1]
            count = math.ceil(state[0].numel() / self.proprio.shape[1])
            state.copy_(
                self.proprio.repeat(1, count)[:, : state[0].numel()].reshape_as(state)
            )
            condition = SimpleNamespace(
                condition_video_input_mask_B_C_T_H_W=self.mask, gt_frames=latent
            )
            denoised = sample(self, self.noise, condition, schedule(self.steps))
            return read_actions(
                denoised, self.config.min_num_conditional_frames, self.horizon
            ).cpu()


def measure_steps(policy, args):
    """Reuse the encoder and DiT across the step sweep, with a fresh VAE cache per call."""
    from robotics_bench.measurement import timed_call, summarize_ms

    def call():
        actions = policy()
        torch.cuda.synchronize()
        return actions

    rows = []
    for steps in args.sampling_steps:
        policy.steps = steps
        samples = []
        for idx in range(args.warmup + args.repeats):
            torch.cuda.synchronize()
            actions, elapsed = timed_call(call)
            if (
                actions.shape != (1, policy.horizon, 7)
                or not torch.isfinite(actions).all()
            ):
                raise ValueError("Invalid Cosmos action chunk")
            if idx == 0:
                first_ms = elapsed
            if idx >= args.warmup:
                samples.append(elapsed)
        rows.append(
            dict(sampling_steps=steps, first_call_ms=first_ms, **summarize_ms(samples))
        )
    return rows
