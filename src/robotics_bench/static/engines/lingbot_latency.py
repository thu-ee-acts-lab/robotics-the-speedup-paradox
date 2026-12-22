"""In-process LingBot-VA benchmark on the native RoboTwin server implementation."""

from contextlib import contextmanager
from copy import deepcopy
import importlib
from pathlib import Path
import sys
from time import perf_counter_ns

from robotics_bench.measurement import summarize_ms
from robotics_bench.optimizations.patching import Patches


def describe(args):
    args.lingbot_source = args.lingbot_source.expanduser().resolve()
    if not (args.lingbot_source / "wan_va/wan_va_server.py").is_file():
        raise ValueError("Missing wan_va/wan_va_server.py in --lingbot-source")
    if args.video_steps < 1:
        raise ValueError("Expected positive --video-steps")
    return dict(
        scope="eight_keyframe_cache_update_then_action_chunk",
        sampling_axis="action_denoising_steps",
        video_steps=args.video_steps,
        dtype="bfloat16",
        attention="torch_sdpa",
        cpu_offload=args.cpu_offload,
        prompt="cached_synthetic_embeddings",
        output_shape=[16, 2, 16],
        keyframes=[4, 8],
        executed_actions=[16, 32],
        attn_window=72,
    )


@contextmanager
def random_server(args, workload, output):
    """Run the native single-device path with an in-memory VAE and transformer."""
    import torch
    from diffusers import AutoencoderKLWan

    source = args.lingbot_source
    sys.path[:0] = [str(source), str(source / "wan_va")]
    native = importlib.import_module("wan_va.wan_va_server")
    if not Path(native.__file__).resolve().is_relative_to(source / "wan_va"):
        raise RuntimeError("LingBot was imported from a different source")
    config = deepcopy(native.VA_CONFIGS["robotwin"])
    if (
        config.env_type,
        config.frame_chunk_size,
        config.action_per_frame,
        len(config.used_action_channel_ids),
        len(config.obs_cam_keys),
        config.attn_window,
    ) != ("robotwin_tshape", 2, 16, 16, 3, 72):
        raise ValueError("Expected the RoboTwin three-camera, 16/32-action protocol")
    config.local_rank = 0
    config.save_root = str(output)
    config.enable_offload = args.cpu_offload
    config.infer_mode = "server"
    config.num_inference_steps = workload["video_steps"]
    config.video_exec_step = -1
    config.wan22_pretrained_model_name_or_path = ""
    transformer = importlib.import_module("modules.model").WanTransformer3DModel

    def load_transformer(path, torch_dtype, torch_device, **kwargs):
        # Construct directly on the target to avoid a second full model copy.
        with torch.device(torch_device):
            model = transformer(**kwargs)
        return model.to(dtype=torch_dtype).eval().requires_grad_(False)

    def load_vae(path, torch_dtype, torch_device):
        # Wan 2.2: patchified RGB, spatial stride 16 and 48 latent channels.
        model = AutoencoderKLWan(
            base_dim=160,
            decoder_base_dim=256,
            dim_mult=[1, 2, 4, 4],
            num_res_blocks=2,
            in_channels=12,
            out_channels=12,
            z_dim=48,
            patch_size=2,
            is_residual=True,
            temperal_downsample=[False, True, True],
            scale_factor_spatial=16,
            scale_factor_temporal=4,
            latents_mean=[0.0] * 48,
            latents_std=[1.0] * 48,
        )
        return (
            model.to(device=torch_device, dtype=torch_dtype)
            .eval()
            .requires_grad_(False)
        )

    patches = Patches()
    try:
        # Prompt encoding belongs to episode setup. Each reset gets cached embeddings.
        patches.set(native, "load_tokenizer", lambda *a, **kw: None)
        patches.set(native, "load_text_encoder", lambda *a, **kw: None)
        patches.set(native, "load_transformer", load_transformer)
        patches.set(native, "load_vae", load_vae)
        patches.set(native, "save_async", lambda *a, **kw: None)
        patches.set(native, "tqdm", lambda items: items)
        torch.manual_seed(args.seed)
        server = native.VA_Server(config)
        workload.update(
            transformer_parameters=sum(
                p.numel() for p in server.transformer.parameters()
            ),
            vae_parameters=sum(p.numel() for p in server.vae.parameters()),
            camera_keys=list(config.obs_cam_keys),
            height=config.height,
            width=config.width,
            guidance=[config.guidance_scale, config.action_guidance_scale],
        )
        yield server
    finally:
        patches.restore()


def trial(server, images, prompt, negative):
    """Time generation and the observed-history updates at the same cache depths."""
    import torch
    import numpy as np

    server.infer({"reset": True})
    server.prompt_embeds, server.negative_prompt_embeds = prompt, negative
    torch.cuda.synchronize()
    phases = {}
    actions = None
    for index, (start, end) in enumerate(((0, 1), (1, 5), (5, 13))):
        if index:
            tick = perf_counter_ns()
            server.infer(
                {
                    "compute_kv_cache": True,
                    "obs": images[start:end],
                    "state": actions,
                    "imagine": False,
                }
            )
            torch.cuda.synchronize()
            phases[f"cache_{end - start}"] = (perf_counter_ns() - tick) / 1e6
        generation = perf_counter_ns()
        actions = server.infer({"obs": images[end - 1]})["action"]
        torch.cuda.synchronize()
        ready = perf_counter_ns()
        phases[("first_chunk", "second_chunk", "third_chunk")[index]] = (
            ready - generation
        ) / 1e6
        if actions.shape != (16, 2, 16) or not np.isfinite(actions).all():
            raise ValueError("Invalid LingBot RoboTwin action chunk")
    # The last tick starts the eight-keyframe update, before third-chunk generation.
    return (ready - tick) / 1e6, phases


def benchmark(args, workload, output):
    import numpy as np
    import torch

    rows = []
    with random_server(args, workload, output) as server, torch.no_grad():
        cfg = server.job_config
        rng = np.random.default_rng(args.seed)
        images = [
            {
                k: rng.integers(256, size=(cfg.height, cfg.width, 3), dtype=np.uint8)
                for k in cfg.obs_cam_keys
            }
            for _ in range(13)
        ]
        prompt, negative = torch.randn(
            2, 1, 512, 4096, device=server.device, dtype=server.dtype
        )
        for n in args.sampling_steps:
            cfg.action_num_inference_steps = n
            samples, stages = [], []
            for i in range(args.warmup + args.repeats):
                torch.manual_seed(args.seed + i)
                elapsed, phases = trial(server, images, prompt, negative)
                if i == 0:
                    first_ms = elapsed
                if i >= args.warmup:
                    samples.append(elapsed)
                    stages.append(phases)
            rows.append(
                dict(
                    sampling_steps=n,
                    first_call_ms=first_ms,
                    **summarize_ms(samples),
                    phases={
                        name: summarize_ms([part[name] for part in stages])
                        for name in stages[0]
                    },
                )
            )
    return rows
