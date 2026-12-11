"""Strictly-lossless BF16 and low-precision (INT8/INT4/FP8/FP4) adapter for piR2.

Uses `Patches` to dynamically attach opt-in optimizations and fully restore the
original model on context exit. Supports:
- Lossless BF16 (`projection_fusion`, `condition_cache`, `modulation`, `rope`, `cuda_graph`)
  via portable Triton kernels (`robotics_kernels.common.{fused,attention}`).
- Lossy quantization on Ampere/Ada (`int8`, `int4` via `robotics_kernels.ampere_ada`)
  and Blackwell / Jetson AGX Thor (`fp8`, `fp4` via `robotics_kernels.blackwell`),
  selectable by scope (`vision`, `text`, `dit`).
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from robotics_bench.optimizations.config import MODEL_SWITCHES, OptimizationConfig
from robotics_bench.optimizations.patching import Patches
from robotics_kernels.common.packed import PackedInput, PackedInputBundle


def _pack_linear_module(linears) -> nn.Linear:
    first = linears[0]
    has_bias = all(m.bias is not None for m in linears)
    if not has_bias and any(m.bias is not None for m in linears):
        raise ValueError("Cannot pack linears with mixed bias presence")
    weight = torch.cat([m.weight.detach() for m in linears], dim=0).contiguous()
    merged = nn.Linear(
        first.in_features,
        weight.shape[0],
        bias=has_bias,
        device=weight.device,
        dtype=weight.dtype,
    )
    merged.weight.data.copy_(weight)
    if has_bias:
        merged.bias.data.copy_(
            torch.cat([m.bias.detach() for m in linears], dim=0).contiguous()
        )
    return merged.eval()


def _quantize_linear(
    module: nn.Linear,
    *,
    precision: str,
    tactic: int,
    pack_reuse: bool,
    biasless: bool,
    role: str = "linear",
    target_name: str = "",
):
    if precision in ("int8", "int4"):
        from robotics_kernels.ampere_ada.integer import IntegerLinear

        return IntegerLinear.from_linear(
            module,
            bits=8 if precision == "int8" else 4,
            tactic=tactic,
            pack_reuse=pack_reuse,
            biasless_epilogue=biasless and module.bias is None,
        )
    if precision == "fp8":
        from robotics_kernels.blackwell.fp8_linear import Fp8CutlassLinear

        return Fp8CutlassLinear.from_linear(module, role=role, target_name=target_name)
    if precision == "fp4":
        from robotics_kernels.blackwell.fp4_linear import Fp4CutlassLinear

        return Fp4CutlassLinear.from_linear(module, role=role, target_name=target_name)
    raise ValueError(f"Unsupported piR2 quantization precision: {precision!r}")


def _prequant_module(precision: str):
    if precision in ("fp8", "fp4"):
        from robotics_kernels.blackwell import prequant as pq

        return pq
    from robotics_kernels.ampere_ada import prequant as pq

    return pq


def _call_linear(linear, x):
    if isinstance(x, PackedInput):
        return linear.forward_packed(x)
    if isinstance(x, PackedInputBundle):
        return linear.forward_packed(x.select_for(linear))
    return linear(x)


def _with_leading_shape(packed, shape: tuple[int, ...]):
    return packed.with_leading_shape(shape)


def _prepare_raw_activation(x: torch.Tensor, quant_spec):
    if isinstance(quant_spec, str):
        from robotics_kernels.blackwell.prequant import prepare_fp_activation

        return prepare_fp_activation(x, quant_spec)
    from robotics_kernels.ampere_ada.integer import prepare_activation

    return prepare_activation(x, quant_spec)


def _apply_rope_ref(q, k, cos, sin):
    half = q.shape[-1] // 2
    q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return (q * cos) + (q_rot * sin), (k * cos) + (k_rot * sin)


@contextmanager
def optimize_pir2(model, config: OptimizationConfig):
    """Apply opt-in lossless BF16 and/or quantized optimizations to a PiR2Model."""
    config.validate_for_model("pir2")
    if set(config.enabled) - set(MODEL_SWITCHES["pir2"]):
        raise ValueError("Unsupported piR2 optimization switch")
    if model.training:
        raise ValueError("piR2 optimizations are inference-only")

    enabled = config.enabled
    use_proj = "projection_fusion" in enabled
    use_cache = "condition_cache" in enabled
    use_rope = "rope" in enabled
    use_mod = "modulation" in enabled
    use_graph = "cuda_graph" in enabled
    use_rmsnorm_q = "rmsnorm_quant" in enabled
    use_mod_q = "modulation_quant" in enabled
    use_act_q = "activation_quant_fusion" in enabled
    pack_reuse = "integer_pack_reuse" in enabled
    biasless = "integer_biasless" in enabled

    quant_spec: int | str | None = {
        "int8": 8,
        "int4": 4,
        "fp8": "fp8",
        "fp4": "fp4",
    }.get(config.precision)
    scopes = set(config.scopes) if quant_spec is not None else set()
    quant_vision = "vision" in scopes and quant_spec is not None
    quant_text = "text" in scopes and quant_spec is not None
    quant_dit = "dit" in scopes and quant_spec is not None
    pq = _prequant_module(config.precision) if quant_spec is not None else None

    patches = Patches()
    is_cuda_bf16 = next(model.parameters()).is_cuda and (
        next(model.parameters()).dtype == torch.bfloat16
    )

    fused_kernels = None
    attn_kernels = None
    if is_cuda_bf16 and (use_proj or use_rope or use_mod):
        from robotics_kernels.common import (
            attention as attn_kernels,
            fused as fused_kernels,
        )

    q_kw = (
        dict(
            precision=config.precision,
            tactic=config.tactic,
            pack_reuse=pack_reuse,
            biasless=biasless,
        )
        if quant_spec is not None
        else None
    )

    def _maybe_q(mod: nn.Linear, do_q: bool, role: str, name: str):
        if do_q and q_kw is not None:
            return _quantize_linear(mod, role=role, target_name=name, **q_kw)
        return mod

    # 1. Build packed / quantized linear views without mutating original weights
    vis_linears = []
    for i, blk in enumerate(model.visual.blocks):
        vis_linears.append(
            (
                _maybe_q(blk.attn.qkv, quant_vision, "attn_qkv", f"vis.{i}.qkv"),
                _maybe_q(blk.attn.proj, quant_vision, "attn_o", f"vis.{i}.proj"),
                _maybe_q(
                    blk.mlp.linear_fc1, quant_vision, "mlp_gate_up", f"vis.{i}.fc1"
                ),
                _maybe_q(blk.mlp.linear_fc2, quant_vision, "mlp_down", f"vis.{i}.fc2"),
            )
        )

    vis_merger_linears = (
        _maybe_q(
            model.visual.merger.linear_fc1,
            quant_vision,
            "mlp_gate_up",
            "vis.merger.fc1",
        ),
        _maybe_q(
            model.visual.merger.linear_fc2, quant_vision, "mlp_down", "vis.merger.fc2"
        ),
    )
    ds_merger_linears = [
        (
            _maybe_q(
                m.linear_fc1, quant_vision, "mlp_gate_up", f"vis.ds_merger.{k}.fc1"
            ),
            _maybe_q(m.linear_fc2, quant_vision, "mlp_down", f"vis.ds_merger.{k}.fc2"),
        )
        for k, m in enumerate(model.visual.deepstack_merger_list)
    ]

    text_linears = []
    for j, layer in enumerate(model.language_model.layers):
        attn = layer.self_attn
        mlp = layer.mlp
        if use_proj:
            qkv_mod = _maybe_q(
                _pack_linear_module((attn.q_proj, attn.k_proj, attn.v_proj)),
                quant_text,
                "attn_qkv",
                f"lang.{j}.qkv",
            )
            gu_mod = _maybe_q(
                _pack_linear_module((mlp.gate_proj, mlp.up_proj)),
                quant_text,
                "mlp_gate_up",
                f"lang.{j}.gate_up",
            )
        else:
            qkv_mod = (
                _maybe_q(attn.q_proj, quant_text, "attn_qkv", f"lang.{j}.q"),
                _maybe_q(attn.k_proj, quant_text, "attn_qkv", f"lang.{j}.k"),
                _maybe_q(attn.v_proj, quant_text, "attn_qkv", f"lang.{j}.v"),
            )
            gu_mod = (
                _maybe_q(mlp.gate_proj, quant_text, "mlp_gate_up", f"lang.{j}.gate"),
                _maybe_q(mlp.up_proj, quant_text, "mlp_gate_up", f"lang.{j}.up"),
            )
        o_mod = _maybe_q(attn.o_proj, quant_text, "attn_o", f"lang.{j}.o")
        down_mod = _maybe_q(mlp.down_proj, quant_text, "mlp_down", f"lang.{j}.down")
        text_linears.append((qkv_mod, o_mod, gu_mod, down_mod))

    vlsa_linears = []
    for i, blk in enumerate(model.vl_self_attention):
        qkv_mod = (
            _maybe_q(
                _pack_linear_module((blk.to_q, blk.to_k, blk.to_v)),
                quant_dit,
                "dit_qkv",
                f"vlsa.{i}.qkv",
            )
            if use_proj
            else (
                _maybe_q(blk.to_q, quant_dit, "dit_qkv", f"vlsa.{i}.q"),
                _maybe_q(blk.to_k, quant_dit, "dit_qkv", f"vlsa.{i}.k"),
                _maybe_q(blk.to_v, quant_dit, "dit_qkv", f"vlsa.{i}.v"),
            )
        )
        vlsa_linears.append(
            (
                qkv_mod,
                _maybe_q(blk.to_out, quant_dit, "dit_o", f"vlsa.{i}.out"),
                _maybe_q(blk.ff_in, quant_dit, "dit_fc1", f"vlsa.{i}.ff_in"),
                _maybe_q(blk.ff_out, quant_dit, "dit_fc2", f"vlsa.{i}.ff_out"),
            )
        )

    dit_linears = []
    for idx, blk in enumerate(model.dit.transformer_blocks):
        if blk.is_cross:
            q_mod = _maybe_q(blk.to_q, quant_dit, "dit_qkv", f"dit.{idx}.q")
            kv_mod = (
                _maybe_q(
                    _pack_linear_module((blk.to_k, blk.to_v)),
                    quant_dit,
                    "dit_qkv",
                    f"dit.{idx}.kv",
                )
                if use_proj
                else (
                    _maybe_q(blk.to_k, quant_dit, "dit_qkv", f"dit.{idx}.k"),
                    _maybe_q(blk.to_v, quant_dit, "dit_qkv", f"dit.{idx}.v"),
                )
            )
            qkv_pair = (q_mod, kv_mod)
        else:
            qkv_pair = (
                _maybe_q(
                    _pack_linear_module((blk.to_q, blk.to_k, blk.to_v)),
                    quant_dit,
                    "dit_qkv",
                    f"dit.{idx}.qkv",
                )
                if use_proj
                else (
                    _maybe_q(blk.to_q, quant_dit, "dit_qkv", f"dit.{idx}.q"),
                    _maybe_q(blk.to_k, quant_dit, "dit_qkv", f"dit.{idx}.k"),
                    _maybe_q(blk.to_v, quant_dit, "dit_qkv", f"dit.{idx}.v"),
                )
            )
        dit_linears.append(
            (
                qkv_pair,
                _maybe_q(blk.to_out, quant_dit, "dit_o", f"dit.{idx}.out"),
                _maybe_q(blk.ff_in, quant_dit, "dit_fc1", f"dit.{idx}.ff_in"),
                _maybe_q(blk.ff_out, quant_dit, "dit_fc2", f"dit.{idx}.ff_out"),
                _maybe_q(blk.norm1_linear, quant_dit, "dit_fc1", f"dit.{idx}.adaln"),
            )
        )
    dit_proj_out_1 = _maybe_q(
        model.dit.proj_out_1, quant_dit, "dit_fc1", "dit.proj_out_1"
    )

    # 2. Caches (all scoped to context lifetime)
    meta_cache: OrderedDict = OrderedDict()
    derived_cache: dict = {"sig": None, "value": None}
    emb_slices: dict[int, dict] = {}
    stream_tables: dict = {}
    vision_graphs: OrderedDict = OrderedDict()
    lang_graphs: OrderedDict = OrderedDict()
    derived_graphs: OrderedDict = OrderedDict()
    dit_graphs: OrderedDict = OrderedDict()
    report = {
        "model": "pir2",
        "precision": config.precision,
        "scopes": list(scopes),
        "switches": list(config.switches),
        "tactic": config.tactic if config.precision in ("int8", "int4") else None,
        "triton_active": fused_kernels is not None,
        "quantized_counts": {
            "vision": (len(vis_linears) * 4 + (1 + len(ds_merger_linears)) * 2)
            if quant_vision
            else 0,
            "text": len(text_linears) * 4 if quant_text else 0,
            "dit": (len(vlsa_linears) * 4 + len(dit_linears) * 5 + 1)
            if quant_dit
            else 0,
        },
        "derived_hits": 0,
        "derived_misses": 0,
        "graph_captures": 0,
        "graph_replays": 0,
    }

    def _get_emb_slice(emb_id: int):
        cached = emb_slices.get(emb_id)
        if cached is not None:
            return cached

        def _slice_cat(mod):
            return (
                mod.W[emb_id].detach().transpose(0, 1).contiguous(),
                mod.b[emb_id].detach().contiguous(),
            )

        se = model.state_encoder
        ae = model.action_encoder
        ad = model.action_decoder
        half = ae.hidden_size // 2
        dev = se.layer1.W.device
        inv_freq = (
            -torch.arange(half, dtype=torch.float32, device=dev)
            * (math.log(10000.0) / half)
        ).exp()
        sliced = {
            "se1": _slice_cat(se.layer1),
            "se2": _slice_cat(se.layer2),
            "ae1": _slice_cat(ae.W1),
            "ae2": _slice_cat(ae.W2),
            "ae3": _slice_cat(ae.W3),
            "inv_freq": inv_freq,
            "ad1": _slice_cat(ad.layer1),
            "ad2": _slice_cat(ad.layer2),
        }
        emb_slices[emb_id] = sliced
        return sliced

    def _get_stream_table(dev, dtype):
        key = (dev, dtype)
        if key not in stream_tables:
            cfg = model.cfg
            t_len = cfg.action_horizon
            s = cfg.slide_steps
            d_ramp = max(t_len - 2 * s, 1)
            p_idx = torch.arange(t_len, device=dev, dtype=dtype)
            ramp = cfg.noise_s * (1.0 - (p_idx - s + 0.5) / d_ramp)
            target_full = torch.where(
                p_idx < s,
                torch.full_like(p_idx, cfg.noise_s),
                torch.where(p_idx >= t_len - s, torch.zeros_like(p_idx), ramp),
            )
            target_per_p = torch.cat(
                [
                    torch.full((s,), cfg.noise_s, device=dev, dtype=dtype),
                    target_full[: t_len - s],
                ]
            ).unsqueeze(0)
            pos_embs = (
                model.position_embedding(
                    torch.arange(t_len, dtype=torch.long, device=dev)
                )
                .unsqueeze(0)
                .detach()
                .contiguous()
            )
            stream_tables[key] = (target_per_p, pos_embs)
        return stream_tables[key]

    def _get_vlm_meta(input_ids, visual_idx, dev, dtype):
        key = (
            tuple(input_ids.shape),
            int(visual_idx[0].item()),
            int(visual_idx[-1].item()),
            int(visual_idx.numel()),
            dev,
            dtype,
        )
        if use_cache and key in meta_cache:
            return key, meta_cache[key]
        vis = model.visual
        lang = model.language_model
        v_cos = vis.rope_cos.to(device=dev, dtype=dtype).contiguous()
        v_sin = vis.rope_sin.to(device=dev, dtype=dtype).contiguous()
        pos_embed = vis.pos_embed.detach().to(device=dev, dtype=dtype).contiguous()
        base_embeds = lang.embed_tokens(input_ids).detach().clone()
        l_cos = (
            lang.rope_cos[:, : input_ids.shape[1]]
            .to(device=dev, dtype=dtype)
            .contiguous()
        )
        l_sin = (
            lang.rope_sin[:, : input_ids.shape[1]]
            .to(device=dev, dtype=dtype)
            .contiguous()
        )
        v0 = int(visual_idx[0].item())
        v1 = int(visual_idx[-1].item()) + 1
        is_contig = (v1 - v0) == int(visual_idx.numel())
        meta = {
            "v_cos": v_cos,
            "v_sin": v_sin,
            "pos_embed": pos_embed,
            "base_embeds": base_embeds,
            "l_cos": l_cos,
            "l_sin": l_sin,
            "img_slice": (v0, v1) if is_contig else None,
            "visual_idx": visual_idx,
        }
        if use_cache:
            meta_cache[key] = meta
            while len(meta_cache) > 8:
                meta_cache.popitem(last=False)
        return key, meta

    def _run_merger(merger, fc1_m, fc2_m, x, do_ln_q, do_act_q):
        if merger.use_postshuffle_norm:
            x_view = x.view(-1, merger.hidden_size)
            if do_ln_q:
                h = _call_linear(
                    fc1_m,
                    pq.prepare_layernorm_quant(
                        x_view,
                        merger.norm.weight,
                        merger.norm.bias,
                        quant_spec,
                        eps=merger.norm.eps,
                    ),
                )
            else:
                h = fc1_m(merger.norm(x_view))
        else:
            h = fc1_m(merger.norm(x).view(-1, merger.hidden_size))
        if do_act_q and hasattr(fc2_m, "forward_gelu"):
            return fc2_m.forward_gelu(h, approximate="none")
        return fc2_m(F.gelu(h))

    def _run_vision_body(pixel_values, meta):
        vis = model.visual
        cfg = model.cfg
        x = vis.patch_embed(pixel_values) + meta["pos_embed"]
        seq = x.shape[0]
        num_cams = cfg.vision_num_cameras
        v_cos, v_sin = meta["v_cos"], meta["v_sin"]
        ds_set = set(vis.deepstack_visual_indexes)
        ds_map = {idx: k for k, idx in enumerate(vis.deepstack_visual_indexes)}
        deepstack = []
        n_vb = len(vis.blocks)
        use_tk = fused_kernels is not None
        do_vis_q = quant_vision and pq is not None and is_cuda_bf16
        do_ln_q = do_vis_q and use_rmsnorm_q
        do_act_q = do_vis_q and use_act_q

        if do_ln_q:
            h_norm = pq.prepare_layernorm_quant(
                x,
                vis.blocks[0].norm1.weight,
                vis.blocks[0].norm1.bias,
                quant_spec,
                eps=vis.blocks[0].norm1.eps,
            )
        else:
            h_norm = vis.blocks[0].norm1(x)
        for i, (blk, (qkv_m, proj_m, fc1_m, fc2_m)) in enumerate(
            zip(vis.blocks, vis_linears)
        ):
            attn = blk.attn
            qkv = _call_linear(qkv_m, h_norm)
            if use_tk and use_rope:
                q, k, v = attn_kernels.fused_qkv_rope_bhsd(
                    qkv, v_cos, v_sin, attn.num_heads, num_images=num_cams
                )
            else:
                q, k, v = (
                    qkv.reshape(seq, 3, attn.num_heads, attn.head_dim)
                    .permute(1, 0, 2, 3)
                    .unbind(0)
                )
                q_f, k_f = _apply_rope_ref(
                    q.float(),
                    k.float(),
                    v_cos.unsqueeze(1).float(),
                    v_sin.unsqueeze(1).float(),
                )
                q = (
                    q_f.to(v.dtype)
                    .view(num_cams, seq // num_cams, attn.num_heads, attn.head_dim)
                    .transpose(1, 2)
                )
                k = (
                    k_f.to(v.dtype)
                    .view(num_cams, seq // num_cams, attn.num_heads, attn.head_dim)
                    .transpose(1, 2)
                )
                v = v.view(
                    num_cams, seq // num_cams, attn.num_heads, attn.head_dim
                ).transpose(1, 2)
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            if do_vis_q:
                attn_proj = proj_m.forward_packed(
                    _with_leading_shape(pq.prepare_bhsd_quant(ao, quant_spec), (seq,))
                )
            else:
                attn_proj = proj_m(ao.transpose(1, 2).reshape(seq, -1))
            if do_ln_q:
                x = x + attn_proj
                h2 = pq.prepare_layernorm_quant(
                    x,
                    blk.norm2.weight,
                    blk.norm2.bias,
                    quant_spec,
                    eps=blk.norm2.eps,
                )
                fc1_out = _call_linear(fc1_m, h2)
                if do_act_q and hasattr(fc2_m, "forward_gelu"):
                    mlp_out = fc2_m.forward_gelu(fc1_out, approximate="tanh")
                elif use_tk:
                    mlp_out = fc2_m(fused_kernels.fused_gelu_tanh(fc1_out))
                else:
                    mlp_out = fc2_m(F.gelu(fc1_out, approximate="tanh"))
            elif use_tk and use_proj:
                x, h2 = fused_kernels.fused_residual_layernorm(
                    attn_proj, x, blk.norm2.eps, blk.norm2.weight, blk.norm2.bias
                )
                fc1_out = fc1_m(h2)
                if do_act_q and hasattr(fc2_m, "forward_gelu"):
                    mlp_out = fc2_m.forward_gelu(fc1_out, approximate="tanh")
                else:
                    mlp_out = fc2_m(fused_kernels.fused_gelu_tanh(fc1_out))
            else:
                x = x + attn_proj
                mlp_out = fc2_m(F.gelu(fc1_m(blk.norm2(x)), approximate="tanh"))
            if i in ds_set:
                x = x + mlp_out
                ds_idx = ds_map[i]
                ds_fc1, ds_fc2 = ds_merger_linears[ds_idx]
                deepstack.append(
                    _run_merger(
                        vis.deepstack_merger_list[ds_idx],
                        ds_fc1,
                        ds_fc2,
                        x,
                        do_ln_q,
                        do_act_q,
                    )
                )
                if i + 1 < n_vb:
                    nb = vis.blocks[i + 1]
                    if do_ln_q:
                        h_norm = pq.prepare_layernorm_quant(
                            x,
                            nb.norm1.weight,
                            nb.norm1.bias,
                            quant_spec,
                            eps=nb.norm1.eps,
                        )
                    else:
                        h_norm = nb.norm1(x)
            elif i + 1 < n_vb:
                nb = vis.blocks[i + 1]
                if do_ln_q:
                    x = x + mlp_out
                    h_norm = pq.prepare_layernorm_quant(
                        x,
                        nb.norm1.weight,
                        nb.norm1.bias,
                        quant_spec,
                        eps=nb.norm1.eps,
                    )
                elif use_tk and use_proj:
                    x, h_norm = fused_kernels.fused_residual_layernorm(
                        mlp_out, x, nb.norm1.eps, nb.norm1.weight, nb.norm1.bias
                    )
                else:
                    x = x + mlp_out
                    h_norm = nb.norm1(x)
            else:
                x = x + mlp_out
        m_fc1, m_fc2 = vis_merger_linears
        return _run_merger(vis.merger, m_fc1, m_fc2, x, do_ln_q, do_act_q), tuple(
            deepstack
        )

    def _run_lang_body(image_embeds, deepstack, meta):
        lang = model.language_model
        base = meta["base_embeds"]
        img_slice = meta["img_slice"]
        visual_idx = meta["visual_idx"]
        if img_slice is not None:
            h = base.clone()
            h[:, img_slice[0] : img_slice[1], :] = image_embeds.to(
                base.dtype
            ).unsqueeze(0)
        else:
            h = base.index_copy(1, visual_idx, image_embeds.to(base.dtype).unsqueeze(0))

        bsz, seq, _ = h.shape
        l_cos, l_sin = meta["l_cos"], meta["l_sin"]
        n_ll = len(lang.layers)
        use_tk = fused_kernels is not None
        do_rms_q = quant_text and use_rmsnorm_q and pq is not None and is_cuda_bf16
        do_act_q = quant_text and use_act_q and pq is not None and is_cuda_bf16

        if do_rms_q and use_proj:
            l_norm = pq.prepare_rmsnorm_quant(
                h,
                lang.layers[0].input_layernorm.weight,
                quant_spec,
                eps=lang.layers[0].input_layernorm.eps,
            )
        elif use_tk and use_proj:
            l_norm = fused_kernels.fused_rmsnorm(
                h,
                lang.layers[0].input_layernorm.weight,
                lang.layers[0].input_layernorm.eps,
                round_bf16=True,
            )
        else:
            l_norm = lang.layers[0].input_layernorm(h)

        for j, (layer, (qkv_m, o_m, gu_m, down_m)) in enumerate(
            zip(lang.layers, text_linears)
        ):
            attn = layer.self_attn
            if use_proj:
                qkv = _call_linear(qkv_m, l_norm)
                if use_tk and use_rope:
                    q, k, v = attn_kernels.fused_qkv_rmsnorm_rope_gqa_bhsd(
                        qkv,
                        attn.q_norm.weight,
                        attn.k_norm.weight,
                        l_cos,
                        l_sin,
                        attn.num_heads,
                        attn.num_kv_heads,
                        eps=attn.q_norm.eps,
                        round_bf16=True,
                    )
                else:
                    qw = attn.num_heads * attn.head_dim
                    kvw = attn.num_kv_heads * attn.head_dim
                    q_raw, k_raw, v_raw = qkv.split((qw, kvw, kvw), dim=-1)
                    q = attn.q_norm(
                        q_raw.view(bsz, seq, attn.num_heads, attn.head_dim)
                    ).transpose(1, 2)
                    k = attn.k_norm(
                        k_raw.view(bsz, seq, attn.num_kv_heads, attn.head_dim)
                    ).transpose(1, 2)
                    v = v_raw.view(
                        bsz, seq, attn.num_kv_heads, attn.head_dim
                    ).transpose(1, 2)
                    q, k = _apply_rope_ref(q, k, l_cos.unsqueeze(1), l_sin.unsqueeze(1))
                ao = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    is_causal=True,
                    enable_gqa=(attn.num_heads != attn.num_kv_heads),
                )
                if quant_text and pq is not None and is_cuda_bf16:
                    attn_proj = o_m.forward_packed(
                        pq.prepare_bhsd_quant(ao, quant_spec)
                    )
                else:
                    attn_proj = o_m(ao.transpose(1, 2).reshape(bsz, seq, -1))
            else:
                q_m, k_m, v_m = qkv_m
                q = attn.q_norm(
                    q_m(l_norm).view(bsz, seq, attn.num_heads, attn.head_dim)
                ).transpose(1, 2)
                k = attn.k_norm(
                    k_m(l_norm).view(bsz, seq, attn.num_kv_heads, attn.head_dim)
                ).transpose(1, 2)
                v = (
                    v_m(l_norm)
                    .view(bsz, seq, attn.num_kv_heads, attn.head_dim)
                    .transpose(1, 2)
                )
                q, k = _apply_rope_ref(q, k, l_cos.unsqueeze(1), l_sin.unsqueeze(1))
                ao = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    is_causal=True,
                    enable_gqa=(attn.num_heads != attn.num_kv_heads),
                )
                if quant_text and pq is not None and is_cuda_bf16:
                    attn_proj = o_m.forward_packed(
                        pq.prepare_bhsd_quant(ao, quant_spec)
                    )
                else:
                    attn_proj = o_m(ao.transpose(1, 2).reshape(bsz, seq, -1))

            if do_rms_q and use_proj:
                h, mlp_in = pq.prepare_residual_rmsnorm_quant(
                    h,
                    attn_proj,
                    layer.post_attention_layernorm.weight,
                    quant_spec,
                    eps=layer.post_attention_layernorm.eps,
                )
                gu = _call_linear(gu_m, mlp_in)
                if do_act_q:
                    half = gu.shape[-1] // 2
                    packed_act = pq.prepare_silu_mul_quant(
                        gu[..., :half], gu[..., half:], quant_spec
                    )
                    mlp_out = _call_linear(down_m, packed_act)
                else:
                    mlp_out = down_m(fused_kernels.fused_swiglu(gu, round_bf16=True))
            elif use_tk and use_proj:
                h, mlp_in = fused_kernels.fused_residual_rmsnorm(
                    attn_proj,
                    h,
                    layer.post_attention_layernorm.weight,
                    layer.post_attention_layernorm.eps,
                    round_bf16=True,
                )
                mlp_out = down_m(
                    fused_kernels.fused_swiglu(gu_m(mlp_in), round_bf16=True)
                )
            else:
                h = h + attn_proj
                mlp_in = layer.post_attention_layernorm(h)
                if use_proj:
                    g, u = gu_m(mlp_in).chunk(2, dim=-1)
                    mlp_out = down_m(F.silu(g) * u)
                else:
                    g_m, u_m = gu_m
                    mlp_out = down_m(F.silu(g_m(mlp_in)) * u_m(mlp_in))

            if j < len(deepstack):
                h = h + mlp_out
                if img_slice is not None:
                    h[:, img_slice[0] : img_slice[1], :].add_(
                        deepstack[j].to(h.dtype).unsqueeze(0)
                    )
                else:
                    h = h.index_copy(
                        1,
                        visual_idx,
                        h.index_select(1, visual_idx)
                        + deepstack[j].to(h.dtype).unsqueeze(0),
                    )
                if j + 1 < n_ll:
                    nl = lang.layers[j + 1]
                    if do_rms_q and use_proj:
                        l_norm = pq.prepare_rmsnorm_quant(
                            h,
                            nl.input_layernorm.weight,
                            quant_spec,
                            eps=nl.input_layernorm.eps,
                        )
                    elif use_tk and use_proj:
                        l_norm = fused_kernels.fused_rmsnorm(
                            h,
                            nl.input_layernorm.weight,
                            nl.input_layernorm.eps,
                            round_bf16=True,
                        )
                    else:
                        l_norm = nl.input_layernorm(h)
            elif j + 1 < n_ll:
                nl = lang.layers[j + 1]
                if do_rms_q and use_proj:
                    h, l_norm = pq.prepare_residual_rmsnorm_quant(
                        h,
                        mlp_out,
                        nl.input_layernorm.weight,
                        quant_spec,
                        eps=nl.input_layernorm.eps,
                    )
                elif use_tk and use_proj:
                    h, l_norm = fused_kernels.fused_residual_rmsnorm(
                        mlp_out,
                        h,
                        nl.input_layernorm.weight,
                        nl.input_layernorm.eps,
                        round_bf16=True,
                    )
                else:
                    h = h + mlp_out
                    l_norm = nl.input_layernorm(h)
            else:
                h = h + mlp_out
        return h

    def _run_derived_vl(vl_raw, image_mask):
        use_tk = fused_kernels is not None
        do_dit_q = quant_dit and pq is not None and is_cuda_bf16
        do_ln_q = do_dit_q and use_rmsnorm_q
        do_act_q = do_dit_q and use_act_q
        x = model.vlln(vl_raw)
        bsz, seq, dim = x.shape
        blocks = model.vl_self_attention
        if len(blocks) > 0:
            if do_ln_q and blocks[0].norm1.weight is not None:
                h_norm = pq.prepare_layernorm_quant(
                    x,
                    blocks[0].norm1.weight,
                    blocks[0].norm1.bias,
                    quant_spec,
                    eps=blocks[0].norm1.eps,
                )
            else:
                h_norm = blocks[0].norm1(x)
            for i, (blk, (qkv_m, out_m, ff_in_m, ff_out_m)) in enumerate(
                zip(blocks, vlsa_linears)
            ):
                if use_proj:
                    qkv = _call_linear(qkv_m, h_norm)
                    if use_tk:
                        q, k, v = attn_kernels.fused_qkv_split_bhsd(
                            qkv, blk.heads, blk.head_dim
                        )
                    else:
                        q, k, v = (
                            qkv.view(bsz, seq, 3, blk.heads, blk.head_dim)
                            .permute(2, 0, 3, 1, 4)
                            .unbind(0)
                        )
                else:
                    q_m, k_m, v_m = qkv_m
                    q = (
                        q_m(h_norm)
                        .view(bsz, seq, blk.heads, blk.head_dim)
                        .transpose(1, 2)
                    )
                    k = (
                        k_m(h_norm)
                        .view(bsz, seq, blk.heads, blk.head_dim)
                        .transpose(1, 2)
                    )
                    v = (
                        v_m(h_norm)
                        .view(bsz, seq, blk.heads, blk.head_dim)
                        .transpose(1, 2)
                    )
                y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                if do_dit_q:
                    attn_out = out_m.forward_packed(
                        pq.prepare_bhsd_quant(y, quant_spec)
                    )
                else:
                    attn_out = out_m(y.transpose(1, 2).reshape(bsz, seq, dim))
                if do_ln_q and blk.norm3.weight is not None:
                    x = x + attn_out
                    h3 = pq.prepare_layernorm_quant(
                        x,
                        blk.norm3.weight,
                        blk.norm3.bias,
                        quant_spec,
                        eps=blk.norm3.eps,
                    )
                    ff_in_out = _call_linear(ff_in_m, h3)
                    if do_act_q and hasattr(ff_out_m, "forward_gelu"):
                        ff_out = ff_out_m.forward_gelu(ff_in_out, approximate="tanh")
                    elif use_tk:
                        ff_out = ff_out_m(fused_kernels.fused_gelu_tanh(ff_in_out))
                    else:
                        ff_out = ff_out_m(F.gelu(ff_in_out, approximate="tanh"))
                elif use_tk and use_proj:
                    x, h3 = fused_kernels.fused_residual_layernorm(
                        attn_out, x, blk.norm3.eps, blk.norm3.weight, blk.norm3.bias
                    )
                    ff_in_out = ff_in_m(h3)
                    if do_act_q and hasattr(ff_out_m, "forward_gelu"):
                        ff_out = ff_out_m.forward_gelu(ff_in_out, approximate="tanh")
                    else:
                        ff_out = ff_out_m(fused_kernels.fused_gelu_tanh(ff_in_out))
                else:
                    x = x + attn_out
                    ff_out = ff_out_m(F.gelu(ff_in_m(blk.norm3(x)), approximate="tanh"))
                if i + 1 < len(blocks):
                    nb = blocks[i + 1]
                    if do_ln_q and nb.norm1.weight is not None:
                        x = x + ff_out
                        h_norm = pq.prepare_layernorm_quant(
                            x,
                            nb.norm1.weight,
                            nb.norm1.bias,
                            quant_spec,
                            eps=nb.norm1.eps,
                        )
                    elif use_tk and use_proj:
                        x, h_norm = fused_kernels.fused_residual_layernorm(
                            ff_out, x, nb.norm1.eps, nb.norm1.weight, nb.norm1.bias
                        )
                    else:
                        x = x + ff_out
                        h_norm = nb.norm1(x)
                else:
                    x = x + ff_out
        vl_proc = x
        heads_dit = model.cfg.dit_num_heads
        neg_inf = float("-inf")
        im_mask = (
            torch.where(image_mask, 0.0, neg_inf)
            .to(vl_proc.dtype)[:, None, None, :]
            .expand(bsz, heads_dit, 1, seq)
            .contiguous()
        )
        nm_mask = (
            torch.where(~image_mask, 0.0, neg_inf)
            .to(vl_proc.dtype)[:, None, None, :]
            .expand(bsz, heads_dit, 1, seq)
            .contiguous()
        )
        vl_kv_in = _prepare_raw_activation(vl_proc, quant_spec) if do_dit_q else vl_proc
        ks, vs = [], []
        for idx, (blk, (qkv_pair, _out, _fin, _fout, _adaln)) in enumerate(
            zip(model.dit.transformer_blocks, dit_linears)
        ):
            if not blk.is_cross:
                continue
            _q_m, kv_m = qkv_pair
            if use_proj:
                kv = _call_linear(kv_m, vl_kv_in)
                if use_tk:
                    k, v = attn_kernels.fused_kv_split_bhsd(kv, blk.heads, blk.head_dim)
                else:
                    k, v = (
                        kv.view(bsz, seq, 2, blk.heads, blk.head_dim)
                        .permute(2, 0, 3, 1, 4)
                        .unbind(0)
                    )
            else:
                k_m, v_m = kv_m
                k = (
                    _call_linear(k_m, vl_kv_in)
                    .view(bsz, seq, blk.heads, blk.head_dim)
                    .transpose(1, 2)
                )
                v = (
                    _call_linear(v_m, vl_kv_in)
                    .view(bsz, seq, blk.heads, blk.head_dim)
                    .transpose(1, 2)
                )
            ks.append(k)
            vs.append(v)
        return vl_proc, im_mask, nm_mask, tuple(ks), tuple(vs)

    def _run_dit_body(
        state, embodiment_id, buf, buf_t, new_noise, im_mask, nm_mask, ks, vs, emb_slice
    ):
        use_tk = fused_kernels is not None
        do_mod_q = quant_dit and use_mod_q and is_cuda_bf16
        cfg = model.cfg
        bsz = state.shape[0]
        t_len = cfg.action_horizon
        s = cfg.slide_steps
        target_per_p, pos_embs = _get_stream_table(state.device, buf.dtype)

        dt_per_pos = (target_per_p - buf_t).clamp(min=0)
        t_disc = (
            (buf_t / cfg.noise_s * cfg.num_timestep_buckets)
            .long()
            .clamp(0, cfg.num_timestep_buckets - 1)
        )
        if emb_slice is not None and bsz == 1:
            se1_w, se1_b = emb_slice["se1"]
            se2_w, se2_b = emb_slice["se2"]
            state_features = F.linear(
                F.relu(F.linear(state.view(1, 1, -1), se1_w, se1_b)), se2_w, se2_b
            )
            ae1_w, ae1_b = emb_slice["ae1"]
            ae2_w, ae2_b = emb_slice["ae2"]
            ae3_w, ae3_b = emb_slice["ae3"]
            a_emb = F.linear(buf, ae1_w, ae1_b)
            freqs = t_disc.float().unsqueeze(-1) * emb_slice["inv_freq"]
            tau_emb = torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1).to(
                dtype=a_emb.dtype
            )
            action_features = F.linear(
                F.silu(F.linear(torch.cat([a_emb, tau_emb], dim=-1), ae2_w, ae2_b)),
                ae3_w,
                ae3_b,
            )
        else:
            state_features = model.state_encoder(state.view(bsz, 1, -1), embodiment_id)
            action_features = model.action_encoder(buf, t_disc, embodiment_id)

        action_features = action_features + pos_embs
        sa_embs = torch.cat((state_features, action_features), dim=1)
        dit_t = torch.cat(
            [torch.zeros((bsz, 1), dtype=t_disc.dtype, device=state.device), t_disc],
            dim=1,
        )

        dit = model.dit
        activated = F.silu(dit.timestep_encoder(dit_t))
        do_dit_q = quant_dit and pq is not None and is_cuda_bf16
        do_ln_q = do_dit_q and use_rmsnorm_q and isinstance(quant_spec, str)
        do_act_q = do_dit_q and use_act_q
        act_in = (
            _prepare_raw_activation(activated, quant_spec) if do_dit_q else activated
        )
        x = sa_embs.contiguous()
        t_total = x.shape[1]
        dim = x.shape[2]
        cross_pos = 0
        for idx, (blk, (qkv_pair, out_m, ff_in_m, ff_out_m, adaln_m)) in enumerate(
            zip(dit.transformer_blocks, dit_linears)
        ):
            scale, shift = _call_linear(adaln_m, act_in).chunk(2, dim=-1)
            if do_mod_q and use_proj and scale.shape[1] == 1:
                if isinstance(quant_spec, str):
                    from robotics_kernels.blackwell.prequant import (
                        prepare_norm_modulation,
                    )
                else:
                    from robotics_kernels.ampere_ada.prequant import (
                        prepare_norm_modulation,
                    )
                normed = prepare_norm_modulation(
                    x, scale, shift, quant_spec, eps=blk.norm1_norm.eps
                )
            elif use_tk and use_mod:
                normed = fused_kernels.fused_layernorm_modulation(
                    x, scale, shift, blk.norm1_norm.eps
                )
            else:
                normed = blk.norm1_norm(x) * (1.0 + scale) + shift
            if blk.is_cross:
                q_m, _kv_m = qkv_pair
                q = (
                    _call_linear(q_m, normed)
                    .view(bsz, t_total, blk.heads, blk.head_dim)
                    .transpose(1, 2)
                )
                k = ks[cross_pos]
                v = vs[cross_pos]
                mask = nm_mask if idx % (2 * dit.attend_text_every_n) == 0 else im_mask
                cross_pos += 1
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, is_causal=False
                )
            else:
                if use_proj:
                    qkv = _call_linear(qkv_pair, normed)
                    if use_tk:
                        q, k, v = attn_kernels.fused_qkv_split_bhsd(
                            qkv, blk.heads, blk.head_dim
                        )
                    else:
                        q, k, v = (
                            qkv.view(bsz, t_total, 3, blk.heads, blk.head_dim)
                            .permute(2, 0, 3, 1, 4)
                            .unbind(0)
                        )
                else:
                    q_m, k_m, v_m = qkv_pair
                    q = (
                        q_m(normed)
                        .view(bsz, t_total, blk.heads, blk.head_dim)
                        .transpose(1, 2)
                    )
                    k = (
                        k_m(normed)
                        .view(bsz, t_total, blk.heads, blk.head_dim)
                        .transpose(1, 2)
                    )
                    v = (
                        v_m(normed)
                        .view(bsz, t_total, blk.heads, blk.head_dim)
                        .transpose(1, 2)
                    )
                y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            if do_dit_q:
                attn_out = out_m.forward_packed(pq.prepare_bhsd_quant(y, quant_spec))
            else:
                attn_out = out_m(y.transpose(1, 2).reshape(bsz, t_total, dim))
            if do_ln_q:
                x = x + attn_out
                h3 = pq.prepare_layernorm_quant(
                    x, None, None, quant_spec, eps=blk.norm3.eps
                )
                ff_in_out = _call_linear(ff_in_m, h3)
                if do_act_q and hasattr(ff_out_m, "forward_gelu"):
                    ff_out = ff_out_m.forward_gelu(ff_in_out, approximate="tanh")
                elif use_tk:
                    ff_out = ff_out_m(fused_kernels.fused_gelu_tanh(ff_in_out))
                else:
                    ff_out = ff_out_m(F.gelu(ff_in_out, approximate="tanh"))
            elif use_tk and use_proj:
                x, h3 = fused_kernels.fused_residual_layernorm(
                    attn_out, x, blk.norm3.eps
                )
                ff_in_out = ff_in_m(h3)
                if do_act_q and hasattr(ff_out_m, "forward_gelu"):
                    ff_out = ff_out_m.forward_gelu(ff_in_out, approximate="tanh")
                else:
                    ff_out = ff_out_m(fused_kernels.fused_gelu_tanh(ff_in_out))
            else:
                x = x + attn_out
                ff_out = ff_out_m(F.gelu(ff_in_m(blk.norm3(x)), approximate="tanh"))
            x = x + ff_out

        shift_out, scale_out = _call_linear(dit_proj_out_1, act_in).chunk(2, dim=-1)
        if use_tk and use_mod:
            x = fused_kernels.fused_layernorm_modulation(
                x, scale_out, shift_out, dit.norm_out.eps
            )
        else:
            x = dit.norm_out(x) * (1.0 + scale_out) + shift_out
        model_out = dit.proj_out_2(x)

        if emb_slice is not None and bsz == 1:
            ad1_w, ad1_b = emb_slice["ad1"]
            ad2_w, ad2_b = emb_slice["ad2"]
            pred = F.linear(F.relu(F.linear(model_out, ad1_w, ad1_b)), ad2_w, ad2_b)
        else:
            pred = model.action_decoder(model_out, embodiment_id)
        velocity = pred[:, -t_len:]
        step = dt_per_pos.to(velocity.dtype)
        next_buf = buf + step.unsqueeze(-1) * velocity
        next_buf_t = buf_t + step
        shifted_buf = torch.cat([next_buf[:, s:], new_noise], dim=1)
        shifted_buf_t = torch.cat(
            [
                next_buf_t[:, s:],
                torch.zeros((bsz, s), device=state.device, dtype=buf_t.dtype),
            ],
            dim=1,
        )
        return next_buf, shifted_buf, shifted_buf_t

    def _capture_graph(fn, dev):
        cur = torch.cuda.current_stream(dev)
        cap = torch.cuda.Stream(device=dev)
        cap.wait_stream(cur)
        with torch.cuda.stream(cap):
            for _ in range(3):
                fn()
        cur.wait_stream(cap)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=cap):
            out = fn()
        cur.wait_stream(cap)
        report["graph_captures"] += 1
        return g, out

    def _fast_encode_vlm(
        _self, pixel_values, input_ids, visual_idx, *, stage_events=None
    ):
        dev = pixel_values.device
        dtype = pixel_values.dtype
        mkey, meta = _get_vlm_meta(input_ids, visual_idx, dev, dtype)

        if use_graph and dev.type == "cuda":
            vkey = (mkey, tuple(pixel_values.shape), dtype)
            if vkey not in vision_graphs:
                s_px = pixel_values.detach().clone()
                vg, vout = _capture_graph(lambda: _run_vision_body(s_px, meta), dev)
                vision_graphs[vkey] = (vg, s_px, vout)
            vg, s_px, (s_img, s_ds) = vision_graphs[vkey]

            if vkey not in lang_graphs:
                lg, lout = _capture_graph(
                    lambda: _run_lang_body(s_img, s_ds, meta), dev
                )
                lang_graphs[vkey] = (lg, lout)
            lg, s_vl = lang_graphs[vkey]

            if stage_events is not None:
                stage_events["start"].record()
            s_px.copy_(pixel_values)
            vg.replay()
            if stage_events is not None:
                stage_events["vision_end"].record()
            lg.replay()
            if stage_events is not None:
                stage_events["language_end"].record()
            report["graph_replays"] += 2
            return s_vl.clone()

        if stage_events is not None:
            stage_events["start"].record()
        img_emb, ds = _run_vision_body(pixel_values, meta)
        if stage_events is not None:
            stage_events["vision_end"].record()
        vl_raw = _run_lang_body(img_emb, ds, meta)
        if stage_events is not None:
            stage_events["language_end"].record()
        return vl_raw

    def _get_derived(vl_raw, image_mask):
        sig = (
            vl_raw.data_ptr(),
            tuple(vl_raw.shape),
            image_mask.data_ptr(),
        )
        if (
            use_cache
            and derived_cache["sig"] == sig
            and derived_cache["value"] is not None
        ):
            report["derived_hits"] += 1
            return sig, derived_cache["value"]
        report["derived_misses"] += 1
        dev = vl_raw.device
        if use_graph and dev.type == "cuda":
            dkey = (tuple(vl_raw.shape), vl_raw.dtype)
            if dkey not in derived_graphs:
                s_vl = vl_raw.detach().clone()
                s_im = image_mask.detach().clone()
                dg, dout = _capture_graph(lambda: _run_derived_vl(s_vl, s_im), dev)
                derived_graphs[dkey] = (dg, s_vl, s_im, dout)
            dg, s_vl, s_im, dout = derived_graphs[dkey]
            s_vl.copy_(vl_raw)
            s_im.copy_(image_mask)
            dg.replay()
            report["graph_replays"] += 1
            out = dout
        else:
            out = _run_derived_vl(vl_raw, image_mask)
        if use_cache:
            derived_cache["sig"] = sig
            derived_cache["value"] = out
        return sig, out

    def _fast_step_streaming_dit(
        _self,
        vl_raw,
        image_mask,
        state,
        embodiment_id,
        stream_buf,
        stream_buf_t,
        new_noise,
        *,
        stage_events=None,
    ):
        sig, (_vl_proc, im_mask, nm_mask, ks, vs) = _get_derived(vl_raw, image_mask)
        bsz = state.shape[0]
        emb_id_int = int(embodiment_id[0].item()) if (use_proj and bsz == 1) else None
        emb_slice = _get_emb_slice(emb_id_int) if emb_id_int is not None else None
        dev = state.device

        if use_graph and dev.type == "cuda":
            gkey = (tuple(state.shape), tuple(vl_raw.shape), emb_id_int)
            if gkey not in dit_graphs:
                s_state = state.detach().clone()
                s_emb = embodiment_id.detach().clone()
                s_buf = stream_buf.detach().clone()
                s_buft = stream_buf_t.detach().clone()
                s_noise = new_noise.detach().clone()
                s_im = im_mask.detach().clone()
                s_nm = nm_mask.detach().clone()
                s_ks = tuple(k.detach().clone() for k in ks)
                s_vs = tuple(v.detach().clone() for v in vs)
                dg, dout = _capture_graph(
                    lambda: _run_dit_body(
                        s_state,
                        s_emb,
                        s_buf,
                        s_buft,
                        s_noise,
                        s_im,
                        s_nm,
                        s_ks,
                        s_vs,
                        emb_slice,
                    ),
                    dev,
                )
                dit_graphs[gkey] = {
                    "graph": dg,
                    "state": s_state,
                    "emb": s_emb,
                    "buf": s_buf,
                    "buft": s_buft,
                    "noise": s_noise,
                    "im": s_im,
                    "nm": s_nm,
                    "ks": s_ks,
                    "vs": s_vs,
                    "out": dout,
                    "vl_sig": None,
                }
            entry = dit_graphs[gkey]
            if entry["vl_sig"] != sig:
                entry["im"].copy_(im_mask)
                entry["nm"].copy_(nm_mask)
                for dst, src in zip(entry["ks"], ks):
                    dst.copy_(src)
                for dst, src in zip(entry["vs"], vs):
                    dst.copy_(src)
                entry["vl_sig"] = sig
            entry["state"].copy_(state)
            if emb_slice is None:
                entry["emb"].copy_(embodiment_id)
            entry["buf"].copy_(stream_buf)
            entry["buft"].copy_(stream_buf_t)
            entry["noise"].copy_(new_noise)
            entry["graph"].replay()
            report["graph_replays"] += 1
            if stage_events is not None:
                stage_events["end"].record()
            return entry["out"]

        out = _run_dit_body(
            state,
            embodiment_id,
            stream_buf,
            stream_buf_t,
            new_noise,
            im_mask,
            nm_mask,
            ks,
            vs,
            emb_slice,
        )
        if stage_events is not None:
            stage_events["end"].record()
        return out

    if any((use_proj, use_cache, use_rope, use_mod, use_graph, quant_spec is not None)):
        patches.bind(model, "encode_vlm", _fast_encode_vlm)
        patches.bind(model, "step_streaming_dit", _fast_step_streaming_dit)

    try:
        yield report
    finally:
        patches.restore()
        meta_cache.clear()
        derived_cache["sig"] = None
        derived_cache["value"] = None
        emb_slices.clear()
        stream_tables.clear()
        vision_graphs.clear()
        lang_graphs.clear()
        derived_graphs.clear()
        dit_graphs.clear()
