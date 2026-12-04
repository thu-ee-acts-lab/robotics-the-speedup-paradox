"""Independent Cosmos DiT switches with explicit numerical boundaries."""

from contextlib import contextmanager, ExitStack
from .patching import Patches
from .config import ATTENTION_SWITCHES, CONVOLUTION_SWITCHES, MODEL_SWITCHES


def _modulation(x, norm, scale, shift, enabled):
    fp_prec = getattr(norm, "_robotics_quant_fp", None)
    if fp_prec is not None:
        from robotics_kernels.blackwell.prequant import (
            PackedFpActivations,
            prepare_norm_modulation,
        )

        b, t, h, w, d = x.shape
        scale = scale.reshape(b * t, 1, d)
        shift = shift.reshape(b * t, 1, d)
        fuse_norm = getattr(norm, "_robotics_norm_quant", False)
        src = x if fuse_norm else norm(x)
        packed = prepare_norm_modulation(
            src.reshape(b * t, h * w, d),
            scale,
            shift,
            fp_prec,
            eps=norm.eps,
            fuse_norm=fuse_norm,
        )
        return PackedFpActivations({fp_prec: packed}).with_leading_shape(x.shape[:-1])
    formats = getattr(norm, "_robotics_quant_bits", ())
    if formats:
        from robotics_kernels.ampere_ada.modulation import (
            PackedActivations,
            prepare_modulation,
            prepare_norm_modulation,
        )

        b, t, h, w, d = x.shape
        scale = scale.reshape(b * t, 1, d)
        shift = shift.reshape(b * t, 1, d)
        if getattr(norm, "_robotics_norm_quant", False):
            if set(formats) == {4, 8}:
                from robotics_kernels.ampere_ada.prequant import (
                    prepare_dual_modulation_quant,
                )

                return prepare_dual_modulation_quant(
                    x.reshape(b * t, h * w, d), scale, shift, eps=norm.eps
                ).with_leading_shape(x.shape[:-1])
            packs = {
                bits: prepare_norm_modulation(
                    x.reshape(b * t, h * w, d), scale, shift, bits, eps=norm.eps
                )
                for bits in formats
            }
        else:
            y = norm(x)
            if set(formats) == {4, 8}:
                from robotics_kernels.ampere_ada.prequant import (
                    prepare_dual_modulation_quant,
                )

                return prepare_dual_modulation_quant(
                    y.reshape(b * t, h * w, d), scale, shift
                ).with_leading_shape(x.shape[:-1])
            packs = {
                bits: prepare_modulation(y.reshape(b * t, h * w, d), scale, shift, bits)
                for bits in formats
            }
        return PackedActivations(packs).with_leading_shape(x.shape[:-1])
    y = norm(x)
    if not enabled:
        return y * (1 + scale) + shift
    from robotics_kernels.common.fused import modulate

    b, t, h, w, d = x.shape
    return modulate(
        y.reshape(b * t, h * w, d),
        scale.reshape(b * t, 1, d),
        shift.reshape(b * t, 1, d),
    ).reshape_as(x)


def _attention_input(value, leading_shape):
    if getattr(value, "_robotics_packed_input", False):
        return value.with_leading_shape(leading_shape)
    return value.reshape(*leading_shape, value.shape[-1])


def _residual_modulation(
    x, y, gate, norm, scale, shift, residual_enabled, modulation_enabled
):
    fp_prec = getattr(norm, "_robotics_quant_fp", None)
    if fp_prec is not None and getattr(norm, "_robotics_norm_quant", False):
        from robotics_kernels.blackwell.prequant import (
            PackedFpActivations,
            prepare_residual_norm_modulation,
        )

        b, t, h, w, d = x.shape
        result, packed = prepare_residual_norm_modulation(
            x.reshape(b * t, h * w, d),
            y.reshape(b * t, h * w, d).contiguous(),
            gate.reshape(b * t, 1, d),
            scale.reshape(b * t, 1, d),
            shift.reshape(b * t, 1, d),
            fp_prec,
            eps=norm.eps,
        )
        return result.reshape_as(x), PackedFpActivations(
            {fp_prec: packed}
        ).with_leading_shape(x.shape[:-1])
    formats = getattr(norm, "_robotics_quant_bits", ())
    if getattr(norm, "_robotics_norm_quant", False) and len(formats) == 1:
        from robotics_kernels.ampere_ada.modulation import (
            PackedActivations,
            prepare_residual_norm_modulation,
        )

        b, t, h, w, d = x.shape
        result, packed = prepare_residual_norm_modulation(
            x.reshape(b * t, h * w, d),
            y.reshape(b * t, h * w, d).contiguous(),
            gate.reshape(b * t, 1, d),
            scale.reshape(b * t, 1, d),
            shift.reshape(b * t, 1, d),
            formats[0],
            eps=norm.eps,
        )
        return result.reshape_as(x), PackedActivations(
            {formats[0]: packed}
        ).with_leading_shape(x.shape[:-1])
    result = _residual(x, y, gate, residual_enabled)
    return result, _modulation(result, norm, scale, shift, modulation_enabled)


def _bind_qk_norm_rope(net, dit, patches: Patches, report: dict):
    """Replace separate self-attn Q/K RMSNorm + 3D RoPE with 1 fused Triton kernel."""
    from robotics_kernels.common.qk_rope import rmsnorm_rope_qk_bshd

    def _compute_qkv_fused(module, x, context=None, rope_emb=None):
        q = module.q_proj(x)
        ctx = x if context is None else context
        k = module.k_proj(ctx)
        v = module.v_proj(ctx)
        q = q.reshape(*q.shape[:-1], module.n_heads, module.head_dim)
        k = k.reshape(*k.shape[:-1], module.n_heads, module.head_dim)
        v = module.v_norm(v.reshape(*v.shape[:-1], module.n_heads, module.head_dim))
        if rope_emb is not None and q.ndim == 4 and q.shape == k.shape:
            return (
                *rmsnorm_rope_qk_bshd(
                    q,
                    k,
                    module.q_norm.weight,
                    module.k_norm.weight,
                    rope_emb,
                    eps=float(getattr(module.q_norm, "eps", 1e-6)),
                ),
                v,
            )
        q = module.q_norm(q)
        k = module.k_norm(k)
        if rope_emb is not None:
            q = dit.apply_rotary_pos_emb(
                q, rope_emb, tensor_format=module.qkv_format, fused=True
            )
            k = dit.apply_rotary_pos_emb(
                k, rope_emb, tensor_format=module.qkv_format, fused=True
            )
        return q, k, v

    count = 0
    for attn_name, attn_mod in net.named_modules():
        if (
            isinstance(attn_mod, dit.Attention)
            and attn_mod.is_selfattn
            and not attn_mod.use_wan_fp32_strategy
            and getattr(attn_mod, "qkv_format", "bshd") == "bshd"
            and hasattr(attn_mod.q_norm, "weight")
            and hasattr(attn_mod.k_norm, "weight")
        ):
            patches.bind(attn_mod, "compute_qkv", _compute_qkv_fused)
            report["coverage"][attn_name + ".qk_norm_rope"] = "fused_rmsnorm_rope"
            count += 1
    report["qk_norm_rope"] = {"enabled": True, "layers": count}


def _residual(x, y, gate, enabled):
    if not enabled:
        return x + gate * y
    from robotics_kernels.common.fused import gated_residual

    b, t, h, w, d = x.shape
    return gated_residual(
        x.reshape(b * t, h * w, d),
        y.reshape(b * t, h * w, d).contiguous(),
        gate.reshape(b * t, 1, d),
    ).reshape_as(x)


@contextmanager
def optimize_cosmos(model, config):
    from robotics_bench.models.cosmos import minimal_v4_dit as dit

    if set(config.enabled) - set(MODEL_SWITCHES["cosmos"]):
        raise ValueError("Unsupported Cosmos optimization switch")
    patches = Patches()
    stack = ExitStack()
    report = {
        "switches": list(config.enabled),
        "precision": config.precision,
        "coverage": {},
    }
    try:
        import torch

        if (
            "vae_exact_prefix" in config.enabled
            and "vae_condition_prefix" in config.enabled
        ):
            raise ValueError(
                "vae_exact_prefix and vae_condition_prefix are mutually exclusive"
            )
        if (
            "vae_cuda_graph" in config.enabled
            and "vae_exact_prefix" not in config.enabled
        ):
            raise ValueError("vae_cuda_graph requires vae_exact_prefix")
        if "vae_condition_prefix" in config.enabled:
            from .cosmos_prefix import optimize_conditioning_prefix

            report["vae_condition_prefix"] = stack.enter_context(
                optimize_conditioning_prefix(model)
            )
        if "fast_preprocess" in config.enabled:
            from .cosmos_preprocess import optimize_cosmos_preprocess

            report["fast_preprocess"] = stack.enter_context(
                optimize_cosmos_preprocess(
                    model,
                    prefix_only=(
                        "vae_condition_prefix" in config.enabled
                        or "vae_exact_prefix" in config.enabled
                    ),
                )
            )
        if "adaln_batch" in config.enabled:
            from .cosmos_adaln import optimize_cosmos_adaln_batch

            report["adaln_batch"] = stack.enter_context(
                optimize_cosmos_adaln_batch(model.net)
            )
        if "qk_norm_rope" in config.enabled:
            _bind_qk_norm_rope(model.net, dit, patches, report)
        report["cudnn"] = {
            name: getattr(torch.backends.cudnn, name, None)
            for name in (
                "enabled",
                "benchmark",
                "benchmark_limit",
                "deterministic",
                "allow_tf32",
            )
        }
        if "vae_spatial_padding" in config.enabled:
            from .cosmos_vae_memory import optimize_vae_spatial_padding

            # Enter before any CUTLASS weight plan snapshots module.padding.
            report["vae_spatial_padding"] = stack.enter_context(
                optimize_vae_spatial_padding(model.tokenizer.model.model.encoder)
            )
        for switch, backend in ATTENTION_SWITCHES.items():
            if switch in config.enabled:
                from .cosmos_attention import cosmos_attention_backend

                report["attention"] = stack.enter_context(
                    cosmos_attention_backend(model.net, backend)
                )
        if "vae_norm_fusion" in config.enabled:
            from .cosmos_pointwise import optimize_vae_pointwise

            report["vae_pointwise"] = stack.enter_context(
                optimize_vae_pointwise(
                    model.tokenizer.model.model,
                    fuse_silu="vae_silu_fusion" in config.enabled,
                    single_pass="vae_channels_last" in config.enabled,
                )
            )
        if "vae_exact_prefix" in config.enabled:
            from .cosmos_vae_fast import optimize_vae_exact_prefix

            report["vae_exact_prefix"] = stack.enter_context(
                optimize_vae_exact_prefix(
                    model,
                    use_cuda_graph="vae_cuda_graph" in config.enabled,
                )
            )
        if "vae_channels_last" in config.enabled:
            from .cosmos_vae_fast import optimize_vae_channels_last

            report["vae_channels_last"] = stack.enter_context(
                optimize_vae_channels_last(model)
            )
        for switch, tactic in CONVOLUTION_SWITCHES.items():
            if switch in config.enabled:
                from .cosmos_convolution import optimize_convolutions

                report["convolution"] = stack.enter_context(
                    optimize_convolutions(
                        model.tokenizer.model.model,
                        tactic=tactic,
                        policy="c96"
                        if switch.startswith("conv_cutlass_c96")
                        else "all_supported",
                    )
                )
        if "modulation_quant" in config.enabled and (
            config.precision == "bf16" or "modulation" not in config.enabled
        ):
            raise ValueError(
                "modulation_quant requires a low-precision backend and modulation"
            )
        for name, module in model.net.named_modules():
            if isinstance(module, dit.Block):
                patches.set(
                    module,
                    "_robotics_block_ops",
                    (_modulation, _attention_input, _residual, _residual_modulation),
                )
                patches.set(
                    module, "_robotics_modulation", "modulation" in config.enabled
                )
                patches.set(
                    module, "_robotics_residual", "gated_residual" in config.enabled
                )
                report["coverage"][name] = {
                    "modulation": "modulation" in config.enabled,
                    "residual": "gated_residual" in config.enabled,
                }
        if config.precision != "bf16":
            if config.scopes != ("dit",):
                raise ValueError("Cosmos quantization scope must be dit")
            from .quantization import quantize_linears

            def selector(name):
                return (
                    "dit"
                    if name.startswith("blocks.")
                    and (
                        ".self_attn." in name
                        or ".cross_attn." in name
                        or ".mlp." in name
                    )
                    else None
                )

            report["quantization"] = stack.enter_context(
                quantize_linears(
                    model.net,
                    config.precision,
                    scopes=config.scopes,
                    shared_quant="shared_quant" in config.enabled,
                    tactic=config.tactic,
                    selector=selector,
                    grouped="integer_grouped" in config.enabled,
                    pack_reuse="integer_pack_reuse" in config.enabled,
                    group_qkv="integer_qkv" in config.enabled,
                    group_views="integer_group_views" in config.enabled,
                    biasless_epilogue="integer_biasless" in config.enabled,
                    site_bits=_tier_sites(model.net, selector, config.quant_tier),
                )
            )
        if "activation_quant_fusion" in config.enabled:
            if config.precision == "bf16":
                raise ValueError(
                    "activation_quant_fusion requires a low-precision backend"
                )
            for name, module in model.net.named_modules():
                if isinstance(module, dit.GPT2FeedForward) and hasattr(
                    module.layer2, "forward_gelu"
                ):

                    def forward_mlp(module, x):
                        return module.layer2.forward_gelu(
                            module.layer1(x).contiguous(), approximate="none"
                        )

                    patches.bind(module, "forward", forward_mlp)
                    report["coverage"][name + ".activation"] = "fused_gelu_quant"
        if "modulation_quant" in config.enabled:
            if model.net.training:
                raise ValueError(
                    "Modulation quantization is an inference-only optimization"
                )
            is_fp = config.precision in ("fp8", "fp4")
            if is_fp:
                from robotics_kernels.blackwell.fp4_linear import Fp4CutlassLinear
                from robotics_kernels.blackwell.fp8_linear import Fp8CutlassLinear

                fp_cls = (
                    Fp8CutlassLinear if config.precision == "fp8" else Fp4CutlassLinear
                )
            else:
                from robotics_kernels.ampere_ada.integer import (
                    IntegerLinear,
                    IntegerProjectionSlice,
                )
            for name, module in model.net.named_modules():
                if not isinstance(module, dit.Block):
                    continue
                patches.set(
                    module,
                    "_robotics_residual_norm_quant",
                    "residual_norm_modulation_quant" in config.enabled,
                )
                boundaries = (
                    (
                        "layer_norm_self_attn",
                        [
                            module.self_attn.q_proj,
                            module.self_attn.k_proj,
                            module.self_attn.v_proj,
                        ],
                    ),
                    ("layer_norm_cross_attn", [module.cross_attn.q_proj]),
                    ("layer_norm_mlp", [module.mlp.layer1]),
                )
                for norm_name, consumers in boundaries:
                    norm = getattr(module, norm_name)
                    fuse_norm = "norm_modulation_quant" in config.enabled
                    if is_fp:
                        if all(isinstance(m, fp_cls) for m in consumers):
                            if fuse_norm and (
                                type(norm) is not torch.nn.LayerNorm
                                or norm.elementwise_affine
                                or tuple(norm.normalized_shape) != (module.x_dim,)
                                or norm.training
                            ):
                                raise ValueError(
                                    "Norm packing requires an eval non-affine LayerNorm"
                                )
                            patches.set(norm, "_robotics_quant_fp", config.precision)
                            if fuse_norm:
                                patches.set(norm, "_robotics_norm_quant", True)
                            report["coverage"][name + "." + norm_name + ".quant"] = {
                                "formats": [config.precision],
                                "backend": "fused_norm_modulation_pack"
                                if fuse_norm
                                else "fused_modulation_pack",
                            }
                            if (
                                "residual_norm_modulation_quant" in config.enabled
                                and norm_name != "layer_norm_self_attn"
                            ):
                                report["coverage"][name + "." + norm_name + ".quant"][
                                    "backend"
                                ] = "fused_residual_norm_modulation_pack"
                    elif all(
                        isinstance(m, (IntegerLinear, IntegerProjectionSlice))
                        for m in consumers
                    ):
                        formats = tuple(sorted({m.bits for m in consumers}))
                        if fuse_norm and (
                            type(norm) is not torch.nn.LayerNorm
                            or norm.elementwise_affine
                            or tuple(norm.normalized_shape) != (module.x_dim,)
                            or norm.training
                        ):
                            raise ValueError(
                                "Norm packing requires an eval non-affine LayerNorm"
                            )
                        patches.set(norm, "_robotics_quant_bits", formats)
                        if fuse_norm:
                            patches.set(norm, "_robotics_norm_quant", True)
                        report["coverage"][name + "." + norm_name + ".quant"] = {
                            "formats": list(formats),
                            "backend": "fused_norm_modulation_pack"
                            if fuse_norm
                            else "fused_modulation_pack",
                        }
                        if (
                            "residual_norm_modulation_quant" in config.enabled
                            and norm_name != "layer_norm_self_attn"
                            and len(formats) == 1
                        ):
                            report["coverage"][name + "." + norm_name + ".quant"][
                                "backend"
                            ] = "fused_residual_norm_modulation_pack"
        cross_cache = None
        if "cross_kv_cache" in config.enabled:
            from .cosmos_kv_cache import cache_cross_attention

            cross_cache = stack.enter_context(cache_cross_attention(model))
            report["cross_kv_cache"] = cross_cache.report

        def prepare_cross(args, kwargs):
            if cross_cache is not None:
                context = kwargs.get(
                    "crossattn_emb", args[2] if len(args) > 2 else None
                )
                cross_cache.prepare(context)

        if "cuda_graph" in config.enabled:
            import torch
            from torch.utils import _pytree
            from robotics_kernels.common.graph import CudaGraphCall

            original = model.net.forward
            graph = None
            previous_spec = None
            previous_constants = None

            def forward(module, *args, **kwargs):
                nonlocal graph, previous_spec, previous_constants
                prepare_cross(args, kwargs)
                leaves, spec = _pytree.tree_flatten((args, kwargs))
                tensor_indices = [
                    i for i, x in enumerate(leaves) if isinstance(x, torch.Tensor)
                ]
                if any(not leaves[i].is_cuda for i in tensor_indices):
                    raise ValueError("DiT graph requires CUDA tensor inputs")
                constants = tuple(
                    (i, x) for i, x in enumerate(leaves) if i not in tensor_indices
                )
                if cross_cache is not None:
                    constants += (("cross_kv_layout", cross_cache.layout_generation),)
                if (
                    graph is None
                    or previous_spec != spec
                    or constants != previous_constants
                ):

                    def execute(*values):
                        combined = leaves[:]
                        for i, x in zip(tensor_indices, values):
                            combined[i] = x
                        a, k = _pytree.tree_unflatten(combined, spec)
                        return original(*a, **k)

                    graph = CudaGraphCall(
                        execute,
                        retained_tensors=cross_cache.retained_tensors
                        if cross_cache is not None
                        else None,
                    )
                    previous_spec = spec
                    previous_constants = constants
                result = graph(*(leaves[i] for i in tensor_indices))
                report["graph"] = {"captures": graph.captures, "replays": graph.replays}
                return result

            patches.bind(model.net, "forward", forward)
        elif cross_cache is not None:
            original = model.net.forward

            def forward(module, *args, **kwargs):
                prepare_cross(args, kwargs)
                return original(*args, **kwargs)

            patches.bind(model.net, "forward", forward)
        yield report
    finally:
        stack.close()
        patches.restore()


def _tier_sites(model, selector, tier):
    if tier is None:
        return None
    import torch
    from .progressive import cosmos_precision_map

    candidates = [
        (n, m)
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and selector(n) == "dit"
    ]
    if any(m.weight.dtype != torch.bfloat16 for _, m in candidates):
        raise ValueError(
            "Progressive tiers require all candidate Linear weights to start as BF16"
        )
    names = [n for n, _ in candidates]
    return cosmos_precision_map(names, tier)
