"""Deep lossless Wan2.1 3D VAE encoder optimizations for action-only Cosmos inference.

Provides three independent opt-in lossless optimizations:
1. `optimize_vae_exact_prefix`: exploits the strict temporal causality of Wan2.1
   3D VAE (`CausalConv3d` + causal `downsample3d`) to cache the constant 5-frame
   leading blank prefix (`[0:1]` + `[1:5]`, validated via `torch.equal` on every
   request) and trim trailing unconditioned frames down to the exact camera span:
   - LIBERO  (`T_raw=33, cond=4`): 33 -> 8 active camera frames (`[5:13]`)
   - RoboCasa (`T_raw=41, cond=5`): 41 -> 12 active camera frames (`[5:17]`)
   Optionally captures the active-frame encoder + `conv1` + normalization into a
   `torch.cuda.CUDAGraph` when `use_cuda_graph=True`.
2. `optimize_vae_channels_last`: keeps 3D convolutions in `channels_last_3d`
   (`NDHWC`) and 2D downsamplers in `channels_last` (`NHWC`) with zero-copy
   `as_strided` transitions across `Resample`, unlocking cuDNN's fastest implicit
   GEMM kernels across all four encoder stages.
"""

from __future__ import annotations

from contextlib import contextmanager

from .cosmos_prefix import _ACTION_BOUNDARIES
from .patching import Patches


class _ReadOnlyCache:
    """Read-only view over cached causal states for the final active encoder chunk."""

    def __init__(self, items):
        self._items = items

    def __getitem__(self, index):
        return self._items[index]

    def __setitem__(self, index, value):
        del index, value


def exact_prefix_plan(input_frames: int, condition_frames: int, factor: int) -> dict:
    """Compute exact 4-frame causal prefix/active/suffix geometry."""
    values = (input_frames, condition_frames, factor)
    if any(type(v) is not int or v < 1 for v in values):
        raise ValueError("Exact prefix dimensions must be positive integers")
    if (input_frames - 1) % factor:
        raise ValueError("Input frame count must match causal temporal compression")
    latent_frames = 1 + (input_frames - 1) // factor
    if condition_frames < 2 or condition_frames > latent_frames:
        raise ValueError("Condition frames must be in [2, latent_frames]")
    prefix_frames = 1 + factor  # frame 0 (blank) + frames 1..factor (proprio blank)
    active_end = 1 + (condition_frames - 1) * factor
    if active_end <= prefix_frames:
        raise ValueError("Active camera span must be non-empty")
    return {
        "input_frames": input_frames,
        "latent_frames": latent_frames,
        "condition_frames": condition_frames,
        "prefix_frames": prefix_frames,
        "active_start": prefix_frames,
        "active_end": active_end,
        "active_frames": active_end - prefix_frames,
        "skipped_suffix_frames": input_frames - active_end,
        "factor": factor,
    }


def _validate_wan_action_model(model):
    import torch

    tokenizer = model.tokenizer
    wrapper = tokenizer.model
    core = wrapper.model
    config = model.config
    boundary = _ACTION_BOUNDARIES.get(
        (config.state_t, config.min_num_conditional_frames)
    )
    if (
        type(core).__module__ != "cosmos_policy.tokenizers.wan2pt1"
        or type(core).__name__ != "WanVAE_"
        or model.net.training
        or core.training
        or wrapper.is_parallel
        or tokenizer.keep_encoder_cache
        or getattr(model.net, "is_context_parallel_enabled", False)
        or boundary is None
        or config.min_num_conditional_frames != config.max_num_conditional_frames
        or config.use_flowunipc_scheduler
        or not config.denoise_replace_gt_frames
    ):
        raise ValueError(
            "Exact VAE prefix requires a supported action-only LIBERO or RoboCasa Wan configuration"
        )
    projection = core.conv1
    if (
        tuple(projection.kernel_size) != (1, 1, 1)
        or tuple(projection.stride) != (1, 1, 1)
        or tuple(projection.padding) != (0, 0, 0)
        or tuple(projection.dilation) != (1, 1, 1)
    ):
        raise ValueError("The final VAE projection must not mix temporal positions")
    std = wrapper.video_std
    if not bool((torch.isfinite(std) & (std != 0)).all()):
        raise ValueError(
            "VAE normalization requires finite nonzero standard deviations"
        )
    return tokenizer, wrapper, core, config, boundary


@contextmanager
def optimize_vae_channels_last(model):
    """Keep Wan2.1 3D VAE weights and activations in channels_last_3d / channels_last."""
    import torch

    tokenizer = model.tokenizer
    core = tokenizer.model.model
    if core.training:
        raise ValueError("VAE channels_last optimization is inference-only")

    saved_weights = []
    patches = Patches()
    report = {
        "conv3d_converted": 0,
        "conv2d_converted": 0,
        "resample_patched": 0,
    }
    try:
        for module in core.modules():
            if isinstance(module, torch.nn.Conv3d):
                was_cl3d = module.weight.is_contiguous(
                    memory_format=torch.channels_last_3d
                )
                saved_weights.append((module, was_cl3d, "3d"))
                if not was_cl3d:
                    module.weight.data = module.weight.data.to(
                        memory_format=torch.channels_last_3d
                    )
                report["conv3d_converted"] += 1
            elif isinstance(module, torch.nn.Conv2d):
                was_cl2d = module.weight.is_contiguous(
                    memory_format=torch.channels_last
                )
                saved_weights.append((module, was_cl2d, "2d"))
                if not was_cl2d:
                    module.weight.data = module.weight.data.to(
                        memory_format=torch.channels_last
                    )
                report["conv2d_converted"] += 1

        for module in core.modules():
            if type(module).__name__ == "Resample" and hasattr(module, "resample"):

                def _resample_forward(mod, x, feat_cache=None, feat_idx=None):
                    b, c, t, h, w = x.size()
                    xt = x.permute(0, 2, 1, 3, 4)
                    if (
                        xt.stride(1) == h * w * c
                        and xt.stride(3) == w * c
                        and xt.stride(4) == c
                        and xt.stride(2) == 1
                    ):
                        y = xt.as_strided((b * t, c, h, w), (h * w * c, 1, w * c, c))
                    else:
                        y = xt.reshape(b * t, c, h, w).contiguous(
                            memory_format=torch.channels_last
                        )
                    y = mod.resample(y)
                    oh, ow = y.size(2), y.size(3)
                    if y.is_contiguous(memory_format=torch.channels_last):
                        y = y.as_strided(
                            (b, c, t, oh, ow),
                            (t * oh * ow * c, 1, oh * ow * c, ow * c, c),
                        )
                    else:
                        y = (
                            y.view(b, t, c, oh, ow)
                            .permute(0, 2, 1, 3, 4)
                            .contiguous(memory_format=torch.channels_last_3d)
                        )
                    if (
                        getattr(mod, "mode", None) == "downsample3d"
                        and feat_cache is not None
                        and feat_idx is not None
                    ):
                        idx = feat_idx[0]
                        if feat_cache[idx] is None:
                            feat_cache[idx] = y.clone()
                            feat_idx[0] += 1
                        else:
                            if not isinstance(feat_cache, _ReadOnlyCache):
                                cache_x = y[:, :, -1:, :, :].clone()
                            y = mod.time_conv(
                                torch.cat([feat_cache[idx][:, :, -1:, :, :], y], dim=2)
                            )
                            if not isinstance(feat_cache, _ReadOnlyCache):
                                feat_cache[idx] = cache_x
                            feat_idx[0] += 1
                    return y

                patches.bind(module, "forward", _resample_forward)
                report["resample_patched"] += 1

        orig_encode = tokenizer.encode

        def _encode_cl3d(module, state):
            if (
                state.ndim == 5
                and state.is_cuda
                and not state.is_contiguous(memory_format=torch.channels_last_3d)
            ):
                state = state.contiguous(memory_format=torch.channels_last_3d)
            return orig_encode(state)

        patches.bind(tokenizer, "encode", _encode_cl3d)
        yield report
    finally:
        patches.restore()
        for module, was_cl, kind in reversed(saved_weights):
            if not was_cl:
                module.weight.data = module.weight.data.contiguous()


@contextmanager
def optimize_vae_exact_prefix(model, *, use_cuda_graph: bool = False):
    """Cache constant blank frames 0..4 and execute only the exact active camera span."""
    import torch

    tokenizer, wrapper, core, config, boundary = _validate_wan_action_model(model)
    admitted_suite, expected_horizon, expected_images = boundary
    plan = exact_prefix_plan(
        tokenizer.get_pixel_num_frames(config.state_t),
        config.min_num_conditional_frames,
        tokenizer.temporal_compression_factor,
    )
    report = {
        "suite": admitted_suite,
        "plan": plan,
        "cuda_graph": bool(use_cuda_graph),
        "requests": 0,
        "encode_calls": 0,
        "prefix_cache_hits": 0,
        "prefix_cache_misses": 0,
        "graph_captures": 0,
        "graph_replays": 0,
        "active_pixel_frames": 0,
        "skipped_pixel_frames": 0,
        "mask_checks": 0,
        "equivalence_boundary": "engine actions only; auxiliary clean-latent suffix is not preserved",
    }

    request = None
    cached_prefix_in = None
    cached_prefix_out = None
    cached_feat_map = None
    readonly_feat_map = None
    graph_state = None
    patches = Patches()
    original_encode = tokenizer.encode
    original_denoise = model.denoise

    def _norm_tensors(mu):
        mean = wrapper.video_mean.reshape(1, -1, 1, 1, 1).to(
            device=mu.device, dtype=mu.dtype
        )
        inv_std = 1.0 / wrapper.video_std.reshape(1, -1, 1, 1, 1).to(
            device=mu.device, dtype=mu.dtype
        )
        return mean, inv_std

    def _run_active_body(active_chunk):
        fidx = [0]
        body = core.encoder(active_chunk, feat_cache=readonly_feat_map, feat_idx=fidx)
        outs = [cached_prefix_out, body]
        cur_lat = cached_prefix_out.shape[2] + body.shape[2]
        if cur_lat < plan["latent_frames"]:
            cl3d = body.is_contiguous(memory_format=torch.channels_last_3d)
            suffix = torch.empty(
                (
                    body.shape[0],
                    body.shape[1],
                    plan["latent_frames"] - cur_lat,
                    body.shape[3],
                    body.shape[4],
                ),
                device=body.device,
                dtype=body.dtype,
                memory_format=(
                    torch.channels_last_3d if cl3d else torch.contiguous_format
                ),
            ).zero_()
            outs.append(suffix)
        out = torch.cat(outs, dim=2)
        mu, _ = core.conv1(out).chunk(2, dim=1)
        mean, inv_std = _norm_tensors(mu)
        return (mu - mean) * inv_std

    @contextmanager
    def action_request(*, suite, action_horizon, image_keys, use_proprio):
        nonlocal request
        if request is not None:
            raise RuntimeError("Exact VAE prefix requires serialized requests")
        if (
            suite != admitted_suite
            or action_horizon != expected_horizon
            or not use_proprio
            or tuple(image_keys) != expected_images
        ):
            raise ValueError(
                f"Exact VAE prefix requires the {admitted_suite} action boundary "
                f"with H={expected_horizon} and cameras={expected_images}"
            )
        request = {"encodes": 0, "mask_checked": False}
        try:
            yield
            if not request["encodes"] or not request["mask_checked"]:
                raise RuntimeError(
                    "Action request did not validate its encoded conditioning mask"
                )
            report["requests"] += 1
        finally:
            request = None

    def encode(module, state):
        nonlocal cached_prefix_in, cached_prefix_out, cached_feat_map
        nonlocal readonly_feat_map, graph_state
        if request is None:
            return original_encode(state)
        if (
            torch.is_grad_enabled()
            or state.ndim != 5
            or state.shape[0] != 1
            or state.shape[1] != 3
            or state.shape[2] != plan["input_frames"]
        ):
            raise ValueError("Unexpected action-only VAE encode workload")

        prefix_slice = state[:, :, : plan["prefix_frames"]]
        prefix_hit = (
            cached_prefix_in is not None
            and cached_prefix_in.shape == prefix_slice.shape
            and cached_prefix_in.dtype == prefix_slice.dtype
            and cached_prefix_in.device == prefix_slice.device
            and bool(torch.equal(prefix_slice, cached_prefix_in))
        )
        if prefix_hit:
            report["prefix_cache_hits"] += 1
        else:
            report["prefix_cache_misses"] += 1
            graph_state = None
            core.clear_cache()
            core._enc_conv_idx = [0]
            p0 = core.encoder(
                state[:, :, :1],
                feat_cache=core._enc_feat_map,
                feat_idx=core._enc_conv_idx,
            )
            core._enc_conv_idx = [0]
            p1 = core.encoder(
                state[:, :, 1 : plan["prefix_frames"]],
                feat_cache=core._enc_feat_map,
                feat_idx=core._enc_conv_idx,
            )
            cached_prefix_in = prefix_slice.clone()
            cached_prefix_out = torch.cat([p0, p1], dim=2)
            cached_feat_map = [
                t.clone() if t is not None else None for t in core._enc_feat_map
            ]
            readonly_feat_map = _ReadOnlyCache(cached_feat_map)
            core.clear_cache()

        active_chunk = state[:, :, plan["active_start"] : plan["active_end"]]
        sig = (
            active_chunk.shape,
            active_chunk.dtype,
            active_chunk.device,
            active_chunk.is_contiguous(memory_format=torch.channels_last_3d),
        )
        if use_cuda_graph and active_chunk.is_cuda and prefix_hit:
            if graph_state is None or graph_state["sig"] != sig:
                static_in = active_chunk.clone()
                _run_active_body(static_in)
                torch.cuda.synchronize(active_chunk.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_out = _run_active_body(static_in)
                graph_state = {
                    "sig": sig,
                    "graph": graph,
                    "static_in": static_in,
                    "static_out": static_out,
                }
                report["graph_captures"] += 1
            graph_state["static_in"].copy_(active_chunk)
            graph_state["graph"].replay()
            report["graph_replays"] += 1
            value = graph_state["static_out"]
        else:
            value = _run_active_body(active_chunk)

        if value.shape[2] != plan["latent_frames"]:
            raise ValueError("Exact VAE encode did not preserve the full latent shape")
        report["encode_calls"] += 1
        report["active_pixel_frames"] += (
            plan["active_frames"]
            if prefix_hit
            else plan["prefix_frames"] + plan["active_frames"]
        )
        report["skipped_pixel_frames"] += (
            plan["prefix_frames"] + plan["skipped_suffix_frames"]
            if prefix_hit
            else plan["skipped_suffix_frames"]
        )
        request["encodes"] += 1
        request["mask_checked"] = False
        return value

    def denoise(module, x, sigma, condition):
        if request is not None:
            mask = condition.condition_video_input_mask_B_C_T_H_W
            if mask.ndim != 5 or mask.shape[2] != plan["latent_frames"]:
                raise ValueError("Unexpected conditioning mask shape")
            valid = (
                torch.isfinite(mask).all()
                & (mask[:, :, plan["condition_frames"] :] == 0).all()
            )
            if not bool(valid):
                raise ValueError(
                    "An omitted VAE suffix is used by the conditioning mask"
                )
            report["mask_checks"] += 1
            request["mask_checked"] = True
        return original_denoise(x, sigma, condition)

    try:
        patches.set(model, "_robotics_action_only_context", action_request)
        patches.bind(tokenizer, "encode", encode)
        patches.bind(model, "denoise", denoise)
        yield report
    finally:
        patches.restore()
