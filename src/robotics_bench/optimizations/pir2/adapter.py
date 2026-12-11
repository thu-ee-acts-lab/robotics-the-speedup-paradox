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

from ..config import MODEL_SWITCHES, OptimizationConfig
from ..helpers import (
    StageGraphCache,
    call_linear as _call_linear,
    capture_cuda_graph,
    pack_linears as _pack_linear_module,
    quantize_linear as _quantize_linear,
    resolve_prequant as _prequant_module,
    resolve_quant_spec,
)
from ..patching import Patches

try:
    from robotics_kernels.ampere_ada.integer import (
        prepare_activation as _prepare_int_activation,
    )
    from robotics_kernels.ampere_ada.prequant import (
        prepare_norm_modulation as _prepare_int_norm_modulation,
    )
    from robotics_kernels.blackwell.prequant import (
        prepare_fp_activation as _prepare_fp_activation,
        prepare_norm_modulation as _prepare_fp_norm_modulation,
    )
    from robotics_kernels.common import (
        attention as _attn_kernels_mod,
        fused as _fused_kernels_mod,
    )
except ImportError:  # triton is optional on CPU-only environments
    _attn_kernels_mod = None
    _fused_kernels_mod = None
    _prepare_fp_activation = None
    _prepare_fp_norm_modulation = None
    _prepare_int_activation = None
    _prepare_int_norm_modulation = None


def _prepare_raw_activation(x: torch.Tensor, quant_spec):
    if isinstance(quant_spec, str):
        return _prepare_fp_activation(x, quant_spec)
    return _prepare_int_activation(x, quant_spec)


def _apply_rope_ref(q, k, cos, sin):
    half = q.shape[-1] // 2
    q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return (q * cos) + (q_rot * sin), (k * cos) + (k_rot * sin)


class _PiR2Runtime:
    """Stateful execution runtime holding packed views, caches, and graphs for piR2."""

    def __init__(self, model, config: OptimizationConfig):
        self.model = model
        self.config = config
        enabled = config.enabled
        self.use_proj = "projection_fusion" in enabled
        self.use_cache = "condition_cache" in enabled
        self.use_rope = "rope" in enabled
        self.use_mod = "modulation" in enabled
        self.use_graph = "cuda_graph" in enabled
        self.use_rmsnorm_q = "rmsnorm_quant" in enabled
        self.use_mod_q = "modulation_quant" in enabled
        self.use_act_q = "activation_quant_fusion" in enabled
        self.pack_reuse = "integer_pack_reuse" in enabled
        self.biasless = "integer_biasless" in enabled

        self.quant_spec = resolve_quant_spec(config.precision)
        scopes = set(config.scopes) if self.quant_spec is not None else set()
        self.quant_vision = "vision" in scopes and self.quant_spec is not None
        self.quant_text = "text" in scopes and self.quant_spec is not None
        self.quant_dit = "dit" in scopes and self.quant_spec is not None
        self.pq = (
            _prequant_module(config.precision) if self.quant_spec is not None else None
        )
        self.is_cuda_bf16 = next(model.parameters()).is_cuda and (
            next(model.parameters()).dtype == torch.bfloat16
        )

        use_triton = self.is_cuda_bf16 and (
            self.use_proj or self.use_rope or self.use_mod
        )
        self.fused_kernels = _fused_kernels_mod if use_triton else None
        self.attn_kernels = _attn_kernels_mod if use_triton else None
        self.q_kw = (
            dict(
                precision=config.precision,
                tactic=config.tactic,
                pack_reuse=self.pack_reuse,
                biasless=self.biasless,
            )
            if self.quant_spec is not None
            else None
        )

        self._build_linears()

        self.meta_cache: OrderedDict = OrderedDict()
        self.derived_cache: dict = {"sig": None, "value": None}
        self.emb_slices: dict[int, dict] = {}
        self.stream_tables: dict = {}
        self.vision_graphs: OrderedDict = OrderedDict()
        self.lang_graphs: OrderedDict = OrderedDict()
        self.derived_graphs = StageGraphCache(warmup=3)
        self.dit_graphs: OrderedDict = OrderedDict()

        self.report = {
            "model": "pir2",
            "precision": config.precision,
            "scopes": list(scopes),
            "switches": list(config.switches),
            "tactic": config.tactic if config.precision in ("int8", "int4") else None,
            "triton_active": self.fused_kernels is not None,
            "quantized_counts": {
                "vision": (
                    len(self.vis_linears) * 4 + (1 + len(self.ds_merger_linears)) * 2
                )
                if self.quant_vision
                else 0,
                "text": len(self.text_linears) * 4 if self.quant_text else 0,
                "dit": (len(self.vlsa_linears) * 4 + len(self.dit_linears) * 5 + 1)
                if self.quant_dit
                else 0,
            },
            "derived_hits": 0,
            "derived_misses": 0,
            "graph_captures": 0,
            "graph_replays": 0,
        }

    def _maybe_q(self, mod: nn.Linear, do_q: bool, role: str, name: str):
        if do_q and self.q_kw is not None:
            return _quantize_linear(mod, role=role, target_name=name, **self.q_kw)
        return mod

    def _build_linears(self) -> None:
        model = self.model
        self.vis_linears = [
            (
                self._maybe_q(
                    blk.attn.qkv, self.quant_vision, "attn_qkv", f"vis.{i}.qkv"
                ),
                self._maybe_q(
                    blk.attn.proj, self.quant_vision, "attn_o", f"vis.{i}.proj"
                ),
                self._maybe_q(
                    blk.mlp.linear_fc1, self.quant_vision, "mlp_gate_up", f"vis.{i}.fc1"
                ),
                self._maybe_q(
                    blk.mlp.linear_fc2, self.quant_vision, "mlp_down", f"vis.{i}.fc2"
                ),
            )
            for i, blk in enumerate(model.visual.blocks)
        ]
        self.vis_merger_linears = (
            self._maybe_q(
                model.visual.merger.linear_fc1,
                self.quant_vision,
                "mlp_gate_up",
                "vis.merger.fc1",
            ),
            self._maybe_q(
                model.visual.merger.linear_fc2,
                self.quant_vision,
                "mlp_down",
                "vis.merger.fc2",
            ),
        )
        self.ds_merger_linears = [
            (
                self._maybe_q(
                    m.linear_fc1,
                    self.quant_vision,
                    "mlp_gate_up",
                    f"vis.ds_merger.{k}.fc1",
                ),
                self._maybe_q(
                    m.linear_fc2,
                    self.quant_vision,
                    "mlp_down",
                    f"vis.ds_merger.{k}.fc2",
                ),
            )
            for k, m in enumerate(model.visual.deepstack_merger_list)
        ]

        self.text_linears = []
        for j, layer in enumerate(model.language_model.layers):
            attn, mlp = layer.self_attn, layer.mlp
            if self.use_proj:
                qkv_mod = self._maybe_q(
                    _pack_linear_module((attn.q_proj, attn.k_proj, attn.v_proj)),
                    self.quant_text,
                    "attn_qkv",
                    f"lang.{j}.qkv",
                )
                gu_mod = self._maybe_q(
                    _pack_linear_module((mlp.gate_proj, mlp.up_proj)),
                    self.quant_text,
                    "mlp_gate_up",
                    f"lang.{j}.gate_up",
                )
            else:
                qkv_mod = (
                    self._maybe_q(
                        attn.q_proj, self.quant_text, "attn_qkv", f"lang.{j}.q"
                    ),
                    self._maybe_q(
                        attn.k_proj, self.quant_text, "attn_qkv", f"lang.{j}.k"
                    ),
                    self._maybe_q(
                        attn.v_proj, self.quant_text, "attn_qkv", f"lang.{j}.v"
                    ),
                )
                gu_mod = (
                    self._maybe_q(
                        mlp.gate_proj, self.quant_text, "mlp_gate_up", f"lang.{j}.gate"
                    ),
                    self._maybe_q(
                        mlp.up_proj, self.quant_text, "mlp_gate_up", f"lang.{j}.up"
                    ),
                )
            o_mod = self._maybe_q(attn.o_proj, self.quant_text, "attn_o", f"lang.{j}.o")
            down_mod = self._maybe_q(
                mlp.down_proj, self.quant_text, "mlp_down", f"lang.{j}.down"
            )
            self.text_linears.append((qkv_mod, o_mod, gu_mod, down_mod))

        self.vlsa_linears = []
        for i, blk in enumerate(model.vl_self_attention):
            qkv_mod = (
                self._maybe_q(
                    _pack_linear_module((blk.to_q, blk.to_k, blk.to_v)),
                    self.quant_dit,
                    "dit_qkv",
                    f"vlsa.{i}.qkv",
                )
                if self.use_proj
                else (
                    self._maybe_q(blk.to_q, self.quant_dit, "dit_qkv", f"vlsa.{i}.q"),
                    self._maybe_q(blk.to_k, self.quant_dit, "dit_qkv", f"vlsa.{i}.k"),
                    self._maybe_q(blk.to_v, self.quant_dit, "dit_qkv", f"vlsa.{i}.v"),
                )
            )
            self.vlsa_linears.append(
                (
                    qkv_mod,
                    self._maybe_q(blk.to_out, self.quant_dit, "dit_o", f"vlsa.{i}.out"),
                    self._maybe_q(
                        blk.ff_in, self.quant_dit, "dit_fc1", f"vlsa.{i}.ff_in"
                    ),
                    self._maybe_q(
                        blk.ff_out, self.quant_dit, "dit_fc2", f"vlsa.{i}.ff_out"
                    ),
                )
            )

        self.dit_linears = []
        for idx, blk in enumerate(model.dit.transformer_blocks):
            if blk.is_cross:
                q_mod = self._maybe_q(
                    blk.to_q, self.quant_dit, "dit_qkv", f"dit.{idx}.q"
                )
                kv_mod = (
                    self._maybe_q(
                        _pack_linear_module((blk.to_k, blk.to_v)),
                        self.quant_dit,
                        "dit_qkv",
                        f"dit.{idx}.kv",
                    )
                    if self.use_proj
                    else (
                        self._maybe_q(
                            blk.to_k, self.quant_dit, "dit_qkv", f"dit.{idx}.k"
                        ),
                        self._maybe_q(
                            blk.to_v, self.quant_dit, "dit_qkv", f"dit.{idx}.v"
                        ),
                    )
                )
                qkv_pair = (q_mod, kv_mod)
            else:
                qkv_pair = (
                    self._maybe_q(
                        _pack_linear_module((blk.to_q, blk.to_k, blk.to_v)),
                        self.quant_dit,
                        "dit_qkv",
                        f"dit.{idx}.qkv",
                    )
                    if self.use_proj
                    else (
                        self._maybe_q(
                            blk.to_q, self.quant_dit, "dit_qkv", f"dit.{idx}.q"
                        ),
                        self._maybe_q(
                            blk.to_k, self.quant_dit, "dit_qkv", f"dit.{idx}.k"
                        ),
                        self._maybe_q(
                            blk.to_v, self.quant_dit, "dit_qkv", f"dit.{idx}.v"
                        ),
                    )
                )
            self.dit_linears.append(
                (
                    qkv_pair,
                    self._maybe_q(
                        blk.to_out, self.quant_dit, "dit_o", f"dit.{idx}.out"
                    ),
                    self._maybe_q(
                        blk.ff_in, self.quant_dit, "dit_fc1", f"dit.{idx}.ff_in"
                    ),
                    self._maybe_q(
                        blk.ff_out, self.quant_dit, "dit_fc2", f"dit.{idx}.ff_out"
                    ),
                    self._maybe_q(
                        blk.norm1_linear, self.quant_dit, "dit_fc1", f"dit.{idx}.adaln"
                    ),
                )
            )
        self.dit_proj_out_1 = self._maybe_q(
            model.dit.proj_out_1, self.quant_dit, "dit_fc1", "dit.proj_out_1"
        )

    def _get_emb_slice(self, emb_id: int):
        cached = self.emb_slices.get(emb_id)
        if cached is not None:
            return cached

        def _slice_cat(mod):
            return (
                mod.W[emb_id].detach().transpose(0, 1).contiguous(),
                mod.b[emb_id].detach().contiguous(),
            )

        se = self.model.state_encoder
        ae = self.model.action_encoder
        ad = self.model.action_decoder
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
        self.emb_slices[emb_id] = sliced
        return sliced

    def _get_stream_table(self, dev, dtype):
        key = (dev, dtype)
        if key not in self.stream_tables:
            cfg = self.model.cfg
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
                self.model.position_embedding(
                    torch.arange(t_len, dtype=torch.long, device=dev)
                )
                .unsqueeze(0)
                .detach()
                .contiguous()
            )
            self.stream_tables[key] = (target_per_p, pos_embs)
        return self.stream_tables[key]

    def _get_vlm_meta(self, input_ids, visual_idx, dev, dtype):
        key = (
            tuple(input_ids.shape),
            int(visual_idx[0].item()),
            int(visual_idx[-1].item()),
            int(visual_idx.numel()),
            dev,
            dtype,
        )
        if self.use_cache and key in self.meta_cache:
            return key, self.meta_cache[key]
        vis = self.model.visual
        lang = self.model.language_model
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
        if self.use_cache:
            self.meta_cache[key] = meta
            while len(self.meta_cache) > 8:
                self.meta_cache.popitem(last=False)
        return key, meta

    def _run_merger(self, merger, fc1_m, fc2_m, x, do_ln_q, do_act_q):
        if merger.use_postshuffle_norm:
            x_view = x.view(-1, merger.hidden_size)
            if do_ln_q:
                h = _call_linear(
                    fc1_m,
                    self.pq.prepare_layernorm_quant(
                        x_view,
                        merger.norm.weight,
                        merger.norm.bias,
                        self.quant_spec,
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

    def _run_vision_body(self, pixel_values, meta):
        vis = self.model.visual
        cfg = self.model.cfg
        x = vis.patch_embed(pixel_values) + meta["pos_embed"]
        seq = x.shape[0]
        num_cams = cfg.vision_num_cameras
        v_cos, v_sin = meta["v_cos"], meta["v_sin"]
        ds_set = set(vis.deepstack_visual_indexes)
        ds_map = {idx: k for k, idx in enumerate(vis.deepstack_visual_indexes)}
        deepstack = []
        n_vb = len(vis.blocks)
        use_tk = self.fused_kernels is not None
        do_vis_q = self.quant_vision and self.pq is not None and self.is_cuda_bf16
        do_ln_q = do_vis_q and self.use_rmsnorm_q
        do_act_q = do_vis_q and self.use_act_q

        if do_ln_q:
            h_norm = self.pq.prepare_layernorm_quant(
                x,
                vis.blocks[0].norm1.weight,
                vis.blocks[0].norm1.bias,
                self.quant_spec,
                eps=vis.blocks[0].norm1.eps,
            )
        else:
            h_norm = vis.blocks[0].norm1(x)
        for i, (blk, (qkv_m, proj_m, fc1_m, fc2_m)) in enumerate(
            zip(vis.blocks, self.vis_linears)
        ):
            attn = blk.attn
            qkv = _call_linear(qkv_m, h_norm)
            if use_tk and self.use_rope:
                q, k, v = self.attn_kernels.fused_qkv_rope_bhsd(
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
                    self.pq.prepare_bhsd_quant(ao, self.quant_spec).with_leading_shape(
                        (seq,)
                    )
                )
            else:
                attn_proj = proj_m(ao.transpose(1, 2).reshape(seq, -1))
            if do_ln_q:
                x = x + attn_proj
                h2 = self.pq.prepare_layernorm_quant(
                    x,
                    blk.norm2.weight,
                    blk.norm2.bias,
                    self.quant_spec,
                    eps=blk.norm2.eps,
                )
                fc1_out = _call_linear(fc1_m, h2)
                if do_act_q and hasattr(fc2_m, "forward_gelu"):
                    mlp_out = fc2_m.forward_gelu(fc1_out, approximate="tanh")
                elif use_tk:
                    mlp_out = fc2_m(self.fused_kernels.fused_gelu_tanh(fc1_out))
                else:
                    mlp_out = fc2_m(F.gelu(fc1_out, approximate="tanh"))
            elif use_tk and self.use_proj:
                x, h2 = self.fused_kernels.fused_residual_layernorm(
                    attn_proj, x, blk.norm2.eps, blk.norm2.weight, blk.norm2.bias
                )
                fc1_out = fc1_m(h2)
                if do_act_q and hasattr(fc2_m, "forward_gelu"):
                    mlp_out = fc2_m.forward_gelu(fc1_out, approximate="tanh")
                else:
                    mlp_out = fc2_m(self.fused_kernels.fused_gelu_tanh(fc1_out))
            else:
                x = x + attn_proj
                mlp_out = fc2_m(F.gelu(fc1_m(blk.norm2(x)), approximate="tanh"))
            if i in ds_set:
                x = x + mlp_out
                ds_idx = ds_map[i]
                ds_fc1, ds_fc2 = self.ds_merger_linears[ds_idx]
                deepstack.append(
                    self._run_merger(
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
                        h_norm = self.pq.prepare_layernorm_quant(
                            x,
                            nb.norm1.weight,
                            nb.norm1.bias,
                            self.quant_spec,
                            eps=nb.norm1.eps,
                        )
                    else:
                        h_norm = nb.norm1(x)
            elif i + 1 < n_vb:
                nb = vis.blocks[i + 1]
                if do_ln_q:
                    x = x + mlp_out
                    h_norm = self.pq.prepare_layernorm_quant(
                        x,
                        nb.norm1.weight,
                        nb.norm1.bias,
                        self.quant_spec,
                        eps=nb.norm1.eps,
                    )
                elif use_tk and self.use_proj:
                    x, h_norm = self.fused_kernels.fused_residual_layernorm(
                        mlp_out, x, nb.norm1.eps, nb.norm1.weight, nb.norm1.bias
                    )
                else:
                    x = x + mlp_out
                    h_norm = nb.norm1(x)
            else:
                x = x + mlp_out
        m_fc1, m_fc2 = self.vis_merger_linears
        return self._run_merger(vis.merger, m_fc1, m_fc2, x, do_ln_q, do_act_q), tuple(
            deepstack
        )

    def _run_lang_body(self, image_embeds, deepstack, meta):
        lang = self.model.language_model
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
        use_tk = self.fused_kernels is not None
        do_rms_q = (
            self.quant_text
            and self.use_rmsnorm_q
            and self.pq is not None
            and self.is_cuda_bf16
        )
        do_act_q = (
            self.quant_text
            and self.use_act_q
            and self.pq is not None
            and self.is_cuda_bf16
        )

        if do_rms_q and self.use_proj:
            l_norm = self.pq.prepare_rmsnorm_quant(
                h,
                lang.layers[0].input_layernorm.weight,
                self.quant_spec,
                eps=lang.layers[0].input_layernorm.eps,
            )
        elif use_tk and self.use_proj:
            l_norm = self.fused_kernels.fused_rmsnorm(
                h,
                lang.layers[0].input_layernorm.weight,
                lang.layers[0].input_layernorm.eps,
                round_bf16=True,
            )
        else:
            l_norm = lang.layers[0].input_layernorm(h)

        for j, (layer, (qkv_m, o_m, gu_m, down_m)) in enumerate(
            zip(lang.layers, self.text_linears)
        ):
            attn = layer.self_attn
            if self.use_proj:
                qkv = _call_linear(qkv_m, l_norm)
                if use_tk and self.use_rope:
                    q, k, v = self.attn_kernels.fused_qkv_rmsnorm_rope_gqa_bhsd(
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
            if self.quant_text and self.pq is not None and self.is_cuda_bf16:
                attn_proj = o_m.forward_packed(
                    self.pq.prepare_bhsd_quant(ao, self.quant_spec)
                )
            else:
                attn_proj = o_m(ao.transpose(1, 2).reshape(bsz, seq, -1))

            if do_rms_q and self.use_proj:
                h, mlp_in = self.pq.prepare_residual_rmsnorm_quant(
                    h,
                    attn_proj,
                    layer.post_attention_layernorm.weight,
                    self.quant_spec,
                    eps=layer.post_attention_layernorm.eps,
                )
                gu = _call_linear(gu_m, mlp_in)
                if do_act_q:
                    half = gu.shape[-1] // 2
                    packed_act = self.pq.prepare_silu_mul_quant(
                        gu[..., :half], gu[..., half:], self.quant_spec
                    )
                    mlp_out = _call_linear(down_m, packed_act)
                else:
                    mlp_out = down_m(
                        self.fused_kernels.fused_swiglu(gu, round_bf16=True)
                    )
            elif use_tk and self.use_proj:
                h, mlp_in = self.fused_kernels.fused_residual_rmsnorm(
                    attn_proj,
                    h,
                    layer.post_attention_layernorm.weight,
                    layer.post_attention_layernorm.eps,
                    round_bf16=True,
                )
                mlp_out = down_m(
                    self.fused_kernels.fused_swiglu(gu_m(mlp_in), round_bf16=True)
                )
            else:
                h = h + attn_proj
                mlp_in = layer.post_attention_layernorm(h)
                if self.use_proj:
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
                    if do_rms_q and self.use_proj:
                        l_norm = self.pq.prepare_rmsnorm_quant(
                            h,
                            nl.input_layernorm.weight,
                            self.quant_spec,
                            eps=nl.input_layernorm.eps,
                        )
                    elif use_tk and self.use_proj:
                        l_norm = self.fused_kernels.fused_rmsnorm(
                            h,
                            nl.input_layernorm.weight,
                            nl.input_layernorm.eps,
                            round_bf16=True,
                        )
                    else:
                        l_norm = nl.input_layernorm(h)
            elif j + 1 < n_ll:
                nl = lang.layers[j + 1]
                if do_rms_q and self.use_proj:
                    h, l_norm = self.pq.prepare_residual_rmsnorm_quant(
                        h,
                        mlp_out,
                        nl.input_layernorm.weight,
                        self.quant_spec,
                        eps=nl.input_layernorm.eps,
                    )
                elif use_tk and self.use_proj:
                    h, l_norm = self.fused_kernels.fused_residual_rmsnorm(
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

    def _run_derived_vl(self, vl_raw, image_mask):
        use_tk = self.fused_kernels is not None
        do_dit_q = self.quant_dit and self.pq is not None and self.is_cuda_bf16
        do_ln_q = do_dit_q and self.use_rmsnorm_q
        do_act_q = do_dit_q and self.use_act_q
        x = self.model.vlln(vl_raw)
        bsz, seq, dim = x.shape
        blocks = self.model.vl_self_attention
        if len(blocks) > 0:
            if do_ln_q and blocks[0].norm1.weight is not None:
                h_norm = self.pq.prepare_layernorm_quant(
                    x,
                    blocks[0].norm1.weight,
                    blocks[0].norm1.bias,
                    self.quant_spec,
                    eps=blocks[0].norm1.eps,
                )
            else:
                h_norm = blocks[0].norm1(x)
            for i, (blk, (qkv_m, out_m, ff_in_m, ff_out_m)) in enumerate(
                zip(blocks, self.vlsa_linears)
            ):
                if self.use_proj:
                    qkv = _call_linear(qkv_m, h_norm)
                    if use_tk:
                        q, k, v = self.attn_kernels.fused_qkv_split_bhsd(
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
                        self.pq.prepare_bhsd_quant(y, self.quant_spec)
                    )
                else:
                    attn_out = out_m(y.transpose(1, 2).reshape(bsz, seq, dim))
                if do_ln_q and blk.norm3.weight is not None:
                    x = x + attn_out
                    h3 = self.pq.prepare_layernorm_quant(
                        x,
                        blk.norm3.weight,
                        blk.norm3.bias,
                        self.quant_spec,
                        eps=blk.norm3.eps,
                    )
                    ff_in_out = _call_linear(ff_in_m, h3)
                    if do_act_q and hasattr(ff_out_m, "forward_gelu"):
                        ff_out = ff_out_m.forward_gelu(ff_in_out, approximate="tanh")
                    elif use_tk:
                        ff_out = ff_out_m(self.fused_kernels.fused_gelu_tanh(ff_in_out))
                    else:
                        ff_out = ff_out_m(F.gelu(ff_in_out, approximate="tanh"))
                elif use_tk and self.use_proj:
                    x, h3 = self.fused_kernels.fused_residual_layernorm(
                        attn_out, x, blk.norm3.eps, blk.norm3.weight, blk.norm3.bias
                    )
                    ff_in_out = ff_in_m(h3)
                    if do_act_q and hasattr(ff_out_m, "forward_gelu"):
                        ff_out = ff_out_m.forward_gelu(ff_in_out, approximate="tanh")
                    else:
                        ff_out = ff_out_m(self.fused_kernels.fused_gelu_tanh(ff_in_out))
                else:
                    x = x + attn_out
                    ff_out = ff_out_m(F.gelu(ff_in_m(blk.norm3(x)), approximate="tanh"))
                if i + 1 < len(blocks):
                    nb = blocks[i + 1]
                    if do_ln_q and nb.norm1.weight is not None:
                        x = x + ff_out
                        h_norm = self.pq.prepare_layernorm_quant(
                            x,
                            nb.norm1.weight,
                            nb.norm1.bias,
                            self.quant_spec,
                            eps=nb.norm1.eps,
                        )
                    elif use_tk and self.use_proj:
                        x, h_norm = self.fused_kernels.fused_residual_layernorm(
                            ff_out, x, nb.norm1.eps, nb.norm1.weight, nb.norm1.bias
                        )
                    else:
                        x = x + ff_out
                        h_norm = nb.norm1(x)
                else:
                    x = x + ff_out
        vl_proc = x
        heads_dit = self.model.cfg.dit_num_heads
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
        vl_kv_in = (
            _prepare_raw_activation(vl_proc, self.quant_spec) if do_dit_q else vl_proc
        )
        ks, vs = [], []
        for blk, (qkv_pair, _out, _fin, _fout, _adaln) in zip(
            self.model.dit.transformer_blocks, self.dit_linears
        ):
            if not blk.is_cross:
                continue
            _q_m, kv_m = qkv_pair
            if self.use_proj:
                kv = _call_linear(kv_m, vl_kv_in)
                if use_tk:
                    k, v = self.attn_kernels.fused_kv_split_bhsd(
                        kv, blk.heads, blk.head_dim
                    )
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
        self,
        state,
        embodiment_id,
        buf,
        buf_t,
        new_noise,
        im_mask,
        nm_mask,
        ks,
        vs,
        emb_slice,
    ):
        use_tk = self.fused_kernels is not None
        do_mod_q = self.quant_dit and self.use_mod_q and self.is_cuda_bf16
        cfg = self.model.cfg
        bsz = state.shape[0]
        t_len = cfg.action_horizon
        s = cfg.slide_steps
        target_per_p, pos_embs = self._get_stream_table(state.device, buf.dtype)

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
            state_features = self.model.state_encoder(
                state.view(bsz, 1, -1), embodiment_id
            )
            action_features = self.model.action_encoder(buf, t_disc, embodiment_id)

        action_features = action_features + pos_embs
        sa_embs = torch.cat((state_features, action_features), dim=1)
        dit_t = torch.cat(
            [torch.zeros((bsz, 1), dtype=t_disc.dtype, device=state.device), t_disc],
            dim=1,
        )

        dit = self.model.dit
        activated = F.silu(dit.timestep_encoder(dit_t))
        do_dit_q = self.quant_dit and self.pq is not None and self.is_cuda_bf16
        do_ln_q = do_dit_q and self.use_rmsnorm_q and isinstance(self.quant_spec, str)
        do_act_q = do_dit_q and self.use_act_q
        act_in = (
            _prepare_raw_activation(activated, self.quant_spec)
            if do_dit_q
            else activated
        )
        mod_q_fn = (
            _prepare_fp_norm_modulation
            if isinstance(self.quant_spec, str)
            else _prepare_int_norm_modulation
        )
        x = sa_embs.contiguous()
        t_total = x.shape[1]
        dim = x.shape[2]
        cross_pos = 0
        for idx, (blk, (qkv_pair, out_m, ff_in_m, ff_out_m, adaln_m)) in enumerate(
            zip(dit.transformer_blocks, self.dit_linears)
        ):
            scale, shift = _call_linear(adaln_m, act_in).chunk(2, dim=-1)
            if do_mod_q and self.use_proj and scale.shape[1] == 1:
                normed = mod_q_fn(
                    x, scale, shift, self.quant_spec, eps=blk.norm1_norm.eps
                )
            elif use_tk and self.use_mod:
                normed = self.fused_kernels.fused_layernorm_modulation(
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
                if self.use_proj:
                    qkv = _call_linear(qkv_pair, normed)
                    if use_tk:
                        q, k, v = self.attn_kernels.fused_qkv_split_bhsd(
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
                attn_out = out_m.forward_packed(
                    self.pq.prepare_bhsd_quant(y, self.quant_spec)
                )
            else:
                attn_out = out_m(y.transpose(1, 2).reshape(bsz, t_total, dim))
            if do_ln_q:
                x = x + attn_out
                h3 = self.pq.prepare_layernorm_quant(
                    x, None, None, self.quant_spec, eps=blk.norm3.eps
                )
                ff_in_out = _call_linear(ff_in_m, h3)
                if do_act_q and hasattr(ff_out_m, "forward_gelu"):
                    ff_out = ff_out_m.forward_gelu(ff_in_out, approximate="tanh")
                elif use_tk:
                    ff_out = ff_out_m(self.fused_kernels.fused_gelu_tanh(ff_in_out))
                else:
                    ff_out = ff_out_m(F.gelu(ff_in_out, approximate="tanh"))
            elif use_tk and self.use_proj:
                x, h3 = self.fused_kernels.fused_residual_layernorm(
                    attn_out, x, blk.norm3.eps
                )
                ff_in_out = ff_in_m(h3)
                if do_act_q and hasattr(ff_out_m, "forward_gelu"):
                    ff_out = ff_out_m.forward_gelu(ff_in_out, approximate="tanh")
                else:
                    ff_out = ff_out_m(self.fused_kernels.fused_gelu_tanh(ff_in_out))
            else:
                x = x + attn_out
                ff_out = ff_out_m(F.gelu(ff_in_m(blk.norm3(x)), approximate="tanh"))
            x = x + ff_out

        shift_out, scale_out = _call_linear(self.dit_proj_out_1, act_in).chunk(
            2, dim=-1
        )
        if use_tk and self.use_mod:
            x = self.fused_kernels.fused_layernorm_modulation(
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
            pred = self.model.action_decoder(model_out, embodiment_id)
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

    def _capture_graph(self, fn, dev):
        g, out = capture_cuda_graph(fn, dev, warmup=3)
        self.report["graph_captures"] += 1
        return g, out

    def encode_vlm(self, pixel_values, input_ids, visual_idx, *, stage_events=None):
        dev = pixel_values.device
        dtype = pixel_values.dtype
        mkey, meta = self._get_vlm_meta(input_ids, visual_idx, dev, dtype)

        if self.use_graph and dev.type == "cuda":
            vkey = (mkey, tuple(pixel_values.shape), dtype)
            if vkey not in self.vision_graphs:
                s_px = pixel_values.detach().clone()
                vg, vout = self._capture_graph(
                    lambda: self._run_vision_body(s_px, meta), dev
                )
                self.vision_graphs[vkey] = (vg, s_px, vout)
            vg, s_px, (s_img, s_ds) = self.vision_graphs[vkey]

            if vkey not in self.lang_graphs:
                lg, lout = self._capture_graph(
                    lambda: self._run_lang_body(s_img, s_ds, meta), dev
                )
                self.lang_graphs[vkey] = (lg, lout)
            lg, s_vl = self.lang_graphs[vkey]

            if stage_events is not None:
                stage_events["start"].record()
            s_px.copy_(pixel_values)
            vg.replay()
            if stage_events is not None:
                stage_events["vision_end"].record()
            lg.replay()
            if stage_events is not None:
                stage_events["language_end"].record()
            self.report["graph_replays"] += 2
            return s_vl.clone()

        if stage_events is not None:
            stage_events["start"].record()
        img_emb, ds = self._run_vision_body(pixel_values, meta)
        if stage_events is not None:
            stage_events["vision_end"].record()
        vl_raw = self._run_lang_body(img_emb, ds, meta)
        if stage_events is not None:
            stage_events["language_end"].record()
        return vl_raw

    def _get_derived(self, vl_raw, image_mask):
        sig = (vl_raw.data_ptr(), tuple(vl_raw.shape), image_mask.data_ptr())
        if (
            self.use_cache
            and self.derived_cache["sig"] == sig
            and self.derived_cache["value"] is not None
        ):
            self.report["derived_hits"] += 1
            return sig, self.derived_cache["value"]
        self.report["derived_misses"] += 1
        dev = vl_raw.device
        if self.use_graph and dev.type == "cuda":
            dkey = (tuple(vl_raw.shape), vl_raw.dtype)
            prev_cap = self.derived_graphs.captures
            out = self.derived_graphs.run(
                dkey, dev, self._run_derived_vl, vl_raw, image_mask
            )
            self.report["graph_captures"] += self.derived_graphs.captures - prev_cap
            self.report["graph_replays"] += 1
        else:
            out = self._run_derived_vl(vl_raw, image_mask)
        if self.use_cache:
            self.derived_cache["sig"] = sig
            self.derived_cache["value"] = out
        return sig, out

    def step_streaming_dit(
        self,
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
        sig, (_vl_proc, im_mask, nm_mask, ks, vs) = self._get_derived(
            vl_raw, image_mask
        )
        bsz = state.shape[0]
        emb_id_int = (
            int(embodiment_id[0].item()) if (self.use_proj and bsz == 1) else None
        )
        emb_slice = self._get_emb_slice(emb_id_int) if emb_id_int is not None else None
        dev = state.device

        if self.use_graph and dev.type == "cuda":
            gkey = (tuple(state.shape), tuple(vl_raw.shape), emb_id_int)
            if gkey not in self.dit_graphs:
                s_state = state.detach().clone()
                s_emb = embodiment_id.detach().clone()
                s_buf = stream_buf.detach().clone()
                s_buft = stream_buf_t.detach().clone()
                s_noise = new_noise.detach().clone()
                s_im = im_mask.detach().clone()
                s_nm = nm_mask.detach().clone()
                s_ks = tuple(k.detach().clone() for k in ks)
                s_vs = tuple(v.detach().clone() for v in vs)
                dg, dout = self._capture_graph(
                    lambda: self._run_dit_body(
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
                self.dit_graphs[gkey] = {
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
            entry = self.dit_graphs[gkey]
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
            self.report["graph_replays"] += 1
            if stage_events is not None:
                stage_events["end"].record()
            return entry["out"]

        out = self._run_dit_body(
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

    def clear_caches(self) -> None:
        self.meta_cache.clear()
        self.derived_cache["sig"] = None
        self.derived_cache["value"] = None
        self.emb_slices.clear()
        self.stream_tables.clear()
        self.vision_graphs.clear()
        self.lang_graphs.clear()
        self.derived_graphs.clear()
        self.dit_graphs.clear()


@contextmanager
def optimize_pir2(model, config: OptimizationConfig):
    """Apply opt-in lossless BF16 and/or quantized optimizations to a PiR2Model."""
    config.validate_for_model("pir2")
    if set(config.enabled) - set(MODEL_SWITCHES["pir2"]):
        raise ValueError("Unsupported piR2 optimization switch")
    if model.training:
        raise ValueError("piR2 optimizations are inference-only")

    patches = Patches()
    runtime = _PiR2Runtime(model, config)
    if any(
        (
            runtime.use_proj,
            runtime.use_cache,
            runtime.use_rope,
            runtime.use_mod,
            runtime.use_graph,
            runtime.quant_spec is not None,
        )
    ):
        patches.set(model, "encode_vlm", runtime.encode_vlm)
        patches.set(model, "step_streaming_dit", runtime.step_streaming_dit)

    try:
        yield runtime.report
    finally:
        patches.restore()
        runtime.clear_caches()
