"""Zero-blind-spot opt-in inference optimizations for standalone Psi0 models.

Applies the 4 universal fusion rules across all 3 stages (Vision, Language, Action DiT):
- Rule 1 (GEMM-In):
  - Vision: `prepare_layernorm_quant` (24 blocks + 4 PatchMergers) & `forward_gelu`
  - Language: `prepare_rmsnorm_quant`, `prepare_residual_rmsnorm_quant`, `prepare_silu_mul_quant`
    (BF16 lossless: `fused_residual_rmsnorm`, `fused_swiglu`)
  - Action DiT: `prepare_norm_modulation`, `prepare_residual_norm_modulation`
    (4 ops -> 1 kernel on every residual+LayerNorm+AdaLN+Quant boundary) & `forward_gelu`
- Rule 2 (Fan-Out & Layout):
  - Packed Language QKV & Gate+Up, packed Action DiT QKV (with block-5 obs Q trimmed),
    selectable hardware-aware scopes (`vision`, `text`, `dit_obs`, `dit`)
  - Zero-copy Triton attention prep: `fused_qkv_rope_bhsd` (Vision),
    `fused_qkv_rmsnorm_rope_gqa_bhsd` + native `enable_gqa=True` SDPA (Language, zero
    `repeat_interleave`), `fused_joint_qkv_bhsd` (Action DiT, zero `torch.cat`)
- Rule 3 (GEMM-Out):
  - CUTLASS INT8/INT4 EVT epilogue (`bias` / `biasless`)
- Rule 4 (Cross-Step Reuse & Graphs):
  - Precomputed 10-step AdaLN time table (`condition_cache`) + per-stage CUDA Graphs
    (`Vision`, `Language`, `Action DiT`) preserving exact stage CUDA events.
"""

from __future__ import annotations

from contextlib import contextmanager

from .config import MODEL_SWITCHES
from .patching import Patches


def _pack_linears(linears):
    import torch

    first = linears[0]
    has_bias = first.bias is not None
    weight = torch.cat([m.weight.detach() for m in linears], dim=0)
    merged = torch.nn.Linear(
        first.in_features,
        weight.shape[0],
        bias=has_bias,
        device=weight.device,
        dtype=weight.dtype,
    )
    merged.weight.data.copy_(weight)
    if has_bias:
        merged.bias.data.copy_(torch.cat([m.bias.detach() for m in linears], dim=0))
    return merged.eval()


def _modulate(x, norm, scale, shift, *, enabled: bool, quant_spec=None):
    if quant_spec is not None and x.is_cuda:
        if isinstance(quant_spec, str):
            from robotics_kernels.blackwell.prequant import prepare_norm_modulation
        else:
            from robotics_kernels.ampere_ada.modulation import prepare_norm_modulation

        return prepare_norm_modulation(x, scale, shift, quant_spec, eps=norm.eps)
    y = norm(x)
    if not enabled or not y.is_cuda:
        return y * (1 + scale) + shift
    from robotics_kernels.common.fused import modulate

    return modulate(y, scale, shift)


def _residual(x, y, gate, *, enabled: bool):
    if not enabled or not x.is_cuda:
        return x + gate * y
    from robotics_kernels.common.fused import gated_residual

    return gated_residual(x, y, gate)


def _residual_modulate(
    x,
    y,
    gate,
    norm,
    scale,
    shift,
    *,
    res_enabled: bool,
    mod_enabled: bool,
    quant_spec=None,
):
    if quant_spec is not None and x.is_cuda:
        if isinstance(quant_spec, str):
            from robotics_kernels.blackwell.prequant import (
                prepare_residual_norm_modulation,
            )
        else:
            from robotics_kernels.ampere_ada.modulation import (
                prepare_residual_norm_modulation,
            )

        return prepare_residual_norm_modulation(
            x, y.contiguous(), gate, scale, shift, quant_spec, eps=norm.eps
        )
    res = _residual(x, y, gate, enabled=res_enabled)
    return res, _modulate(res, norm, scale, shift, enabled=mod_enabled, quant_spec=None)


def _quantize_linear(
    module,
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
    raise ValueError(f"Unsupported Psi0 quantization precision: {precision!r}")


def _prequant_module(precision: str):
    if precision in ("fp8", "fp4"):
        from robotics_kernels.blackwell import prequant as pq

        return pq
    from robotics_kernels.ampere_ada import prequant as pq

    return pq


def _apply_linear_or_packed(linear, x):
    if hasattr(x, "data") and hasattr(x, "scales"):
        return linear.forward_packed(x)
    if getattr(x, "_robotics_packed_input", False):
        if hasattr(x, "for_precision"):
            return linear.forward_packed(x.for_precision(linear.precision))
        return linear.forward_packed(x.for_bits(linear.bits))
    return linear(x)


@contextmanager
def optimize_psi0(model, config):
    """Apply opt-in lossless and/or quantized optimizations to a Psi0Model."""
    import torch
    import torch.nn.functional as F

    config.validate_for_model("psi0")
    if set(config.enabled) - set(MODEL_SWITCHES["psi0"]):
        raise ValueError("Unsupported Psi0 optimization switch")
    if model.training:
        raise ValueError("Psi0 optimizations are inference-only")

    enabled = set(config.enabled)
    use_proj = "projection_fusion" in enabled
    use_time_cache = "condition_cache" in enabled
    use_mod = "modulation" in enabled
    use_res = "gated_residual" in enabled
    use_rope = "rope" in enabled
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
    quant_dit_act = "dit" in scopes and quant_spec is not None
    quant_dit_obs = ("dit" in scopes or "dit_obs" in scopes) and quant_spec is not None
    pq = _prequant_module(config.precision) if quant_spec is not None else None

    patches = Patches()
    report = {
        "switches": list(config.enabled),
        "precision": config.precision,
        "scopes": list(scopes),
        "tactic": config.tactic if config.precision in ("int8", "int4") else None,
        "quantized_counts": {"vision": 0, "text": 0, "dit_obs": 0, "dit_act": 0},
        "packed_projections": {"text_qkv": 0, "text_gate_up": 0, "dit_qkv": 0},
        "cuda_graphs": {"vision": 0, "language": 0, "action": 0},
    }

    try:
        # 1. Rule 2: Sibling projection packing (before quantization so packed GEMMs quantize)
        if use_proj:
            for layer in model.vlm.language_model.layers:
                attn = layer.self_attn
                qkv = _pack_linears((attn.q_proj, attn.k_proj, attn.v_proj))
                widths = (
                    attn.q_proj.out_features,
                    attn.k_proj.out_features,
                    attn.v_proj.out_features,
                )
                patches.set(attn, "merged_qkv", qkv)
                patches.set(attn, "qkv_widths", widths)
                report["packed_projections"]["text_qkv"] += 1

                mlp = layer.mlp
                gate_up = _pack_linears((mlp.gate_proj, mlp.up_proj))
                patches.set(mlp, "merged_gate_up", gate_up)
                report["packed_projections"]["text_gate_up"] += 1

            for block in model.action_header.transformer_blocks:
                attn = block.attn
                act_qkv = _pack_linears((attn.to_q, attn.to_k, attn.to_v))
                patches.set(attn, "merged_act_qkv", act_qkv)
                if block.context_pre_only:
                    obs_kv = _pack_linears((attn.add_k_proj, attn.add_v_proj))
                    patches.set(attn, "merged_obs_kv", obs_kv)
                else:
                    obs_qkv = _pack_linears(
                        (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj)
                    )
                    patches.set(attn, "merged_obs_qkv", obs_qkv)
                report["packed_projections"]["dit_qkv"] += 1

        # 2. Rule 3: Low-precision quantization by scope (including all 4 Vision PatchMergers!)
        if quant_spec is not None:
            q_kw = dict(
                precision=config.precision,
                tactic=config.tactic,
                pack_reuse=pack_reuse,
                biasless=biasless,
            )
            if quant_vision:
                for b_idx, block in enumerate(model.vlm.visual.blocks):
                    for parent, attr, role in (
                        (block.attn, "qkv", "attn_qkv"),
                        (block.attn, "proj", "attn_o"),
                        (block.mlp, "linear_fc1", "mlp_gate_up"),
                        (block.mlp, "linear_fc2", "mlp_down"),
                    ):
                        patches.set(
                            parent,
                            attr,
                            _quantize_linear(
                                getattr(parent, attr),
                                role=role,
                                target_name=f"vlm.visual.blocks.{b_idx}.{attr}",
                                **q_kw,
                            ),
                        )
                        report["quantized_counts"]["vision"] += 1
                for m_idx, merger in enumerate(
                    (
                        model.vlm.visual.merger,
                        *model.vlm.visual.deepstack_merger_list,
                    )
                ):
                    for attr, role in (
                        ("linear_fc1", "mlp_gate_up"),
                        ("linear_fc2", "mlp_down"),
                    ):
                        patches.set(
                            merger,
                            attr,
                            _quantize_linear(
                                getattr(merger, attr),
                                role=role,
                                target_name=f"vlm.visual.merger.{m_idx}.{attr}",
                                **q_kw,
                            ),
                        )
                        report["quantized_counts"]["vision"] += 1

            if quant_text:
                for l_idx, layer in enumerate(model.vlm.language_model.layers):
                    attn = layer.self_attn
                    if use_proj:
                        patches.set(
                            attn,
                            "merged_qkv",
                            _quantize_linear(
                                attn.merged_qkv,
                                role="attn_qkv",
                                target_name=f"vlm.lang.{l_idx}.qkv",
                                **q_kw,
                            ),
                        )
                        report["quantized_counts"]["text"] += 3
                    else:
                        for attr in ("q_proj", "k_proj", "v_proj"):
                            patches.set(
                                attn,
                                attr,
                                _quantize_linear(
                                    getattr(attn, attr),
                                    role="attn_qkv",
                                    target_name=f"vlm.lang.{l_idx}.{attr}",
                                    **q_kw,
                                ),
                            )
                            report["quantized_counts"]["text"] += 1
                    patches.set(
                        attn,
                        "o_proj",
                        _quantize_linear(
                            attn.o_proj,
                            role="attn_o",
                            target_name=f"vlm.lang.{l_idx}.o_proj",
                            **q_kw,
                        ),
                    )
                    report["quantized_counts"]["text"] += 1

                    mlp = layer.mlp
                    if use_proj:
                        patches.set(
                            mlp,
                            "merged_gate_up",
                            _quantize_linear(
                                mlp.merged_gate_up,
                                role="mlp_gate_up",
                                target_name=f"vlm.lang.{l_idx}.gate_up",
                                **q_kw,
                            ),
                        )
                        report["quantized_counts"]["text"] += 2
                    else:
                        for attr in ("gate_proj", "up_proj"):
                            patches.set(
                                mlp,
                                attr,
                                _quantize_linear(
                                    getattr(mlp, attr),
                                    role="mlp_gate_up",
                                    target_name=f"vlm.lang.{l_idx}.{attr}",
                                    **q_kw,
                                ),
                            )
                            report["quantized_counts"]["text"] += 1
                    patches.set(
                        mlp,
                        "down_proj",
                        _quantize_linear(
                            mlp.down_proj,
                            role="mlp_down",
                            target_name=f"vlm.lang.{l_idx}.down_proj",
                            **q_kw,
                        ),
                    )
                    report["quantized_counts"]["text"] += 1

            if quant_dit_act or quant_dit_obs:
                for b_idx, block in enumerate(model.action_header.transformer_blocks):
                    attn = block.attn
                    if quant_dit_act:
                        if use_proj:
                            patches.set(
                                attn,
                                "merged_act_qkv",
                                _quantize_linear(
                                    attn.merged_act_qkv,
                                    role="dit_qkv",
                                    target_name=f"dit.{b_idx}.act_qkv",
                                    **q_kw,
                                ),
                            )
                            report["quantized_counts"]["dit_act"] += 3
                        else:
                            for attr in ("to_q", "to_k", "to_v"):
                                patches.set(
                                    attn,
                                    attr,
                                    _quantize_linear(
                                        getattr(attn, attr),
                                        role="dit_qkv",
                                        target_name=f"dit.{b_idx}.{attr}",
                                        **q_kw,
                                    ),
                                )
                                report["quantized_counts"]["dit_act"] += 1
                        patches.set(
                            attn,
                            "to_out",
                            _quantize_linear(
                                attn.to_out,
                                role="dit_o",
                                target_name=f"dit.{b_idx}.to_out",
                                **q_kw,
                            ),
                        )
                        report["quantized_counts"]["dit_act"] += 1
                        for attr, role in (("fc1", "dit_fc1"), ("fc2", "dit_fc2")):
                            patches.set(
                                block.ff_act,
                                attr,
                                _quantize_linear(
                                    getattr(block.ff_act, attr),
                                    role=role,
                                    target_name=f"dit.{b_idx}.ff_act.{attr}",
                                    **q_kw,
                                ),
                            )
                            report["quantized_counts"]["dit_act"] += 1

                    if quant_dit_obs:
                        if use_proj:
                            if block.context_pre_only:
                                patches.set(
                                    attn,
                                    "merged_obs_kv",
                                    _quantize_linear(
                                        attn.merged_obs_kv,
                                        role="dit_qkv",
                                        target_name=f"dit.{b_idx}.obs_kv",
                                        **q_kw,
                                    ),
                                )
                                report["quantized_counts"]["dit_obs"] += 2
                            else:
                                patches.set(
                                    attn,
                                    "merged_obs_qkv",
                                    _quantize_linear(
                                        attn.merged_obs_qkv,
                                        role="dit_qkv",
                                        target_name=f"dit.{b_idx}.obs_qkv",
                                        **q_kw,
                                    ),
                                )
                                report["quantized_counts"]["dit_obs"] += 3
                        else:
                            for attr in ("add_q_proj", "add_k_proj", "add_v_proj"):
                                patches.set(
                                    attn,
                                    attr,
                                    _quantize_linear(
                                        getattr(attn, attr),
                                        role="dit_qkv",
                                        target_name=f"dit.{b_idx}.{attr}",
                                        **q_kw,
                                    ),
                                )
                                report["quantized_counts"]["dit_obs"] += 1
                        if attn.to_add_out is not None:
                            patches.set(
                                attn,
                                "to_add_out",
                                _quantize_linear(
                                    attn.to_add_out,
                                    role="dit_o",
                                    target_name=f"dit.{b_idx}.to_add_out",
                                    **q_kw,
                                ),
                            )
                            report["quantized_counts"]["dit_obs"] += 1
                        if block.ff_obs is not None:
                            for attr, role in (("fc1", "dit_fc1"), ("fc2", "dit_fc2")):
                                patches.set(
                                    block.ff_obs,
                                    attr,
                                    _quantize_linear(
                                        getattr(block.ff_obs, attr),
                                        role=role,
                                        target_name=f"dit.{b_idx}.ff_obs.{attr}",
                                        **q_kw,
                                    ),
                                )
                                report["quantized_counts"]["dit_obs"] += 1

        # 3. Vision stage fusions: fused QKV+RoPE+BHSD, LayerNorm->Quant, GELU->Quant
        if use_rope or quant_vision:
            from robotics_bench.models.psi0.modeling_psi0 import apply_rope

            for block in model.vlm.visual.blocks:
                if use_rope or (quant_vision and use_rmsnorm_q):

                    def _vis_attn_fwd(attn, hidden_states, position_embeddings):
                        qkv = _apply_linear_or_packed(attn.qkv, hidden_states)
                        cos, sin = position_embeddings
                        if use_rope and qkv.is_cuda:
                            from robotics_kernels.common.psi_fused import (
                                fused_qkv_rope_bhsd,
                            )

                            q, k, v = fused_qkv_rope_bhsd(qkv, cos, sin, attn.num_heads)
                        else:
                            seq = qkv.shape[0]
                            q, k, v = (
                                qkv.reshape(seq, 3, attn.num_heads, attn.head_dim)
                                .permute(1, 0, 2, 3)
                                .unbind(0)
                            )
                            q, k = apply_rope(q, k, cos.unsqueeze(1), sin.unsqueeze(1))
                            q = q.transpose(0, 1).unsqueeze(0)
                            k = k.transpose(0, 1).unsqueeze(0)
                            v = v.transpose(0, 1).unsqueeze(0)
                        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                        if quant_vision and y.is_cuda:
                            return attn.proj.forward_packed(
                                pq.prepare_bhsd_quant(y, quant_spec, squeeze_batch=True)
                            )
                        y = (
                            y.squeeze(0)
                            .transpose(0, 1)
                            .reshape(qkv.shape[0], attn.dim)
                            .contiguous()
                        )
                        return attn.proj(y)

                    patches.bind(block.attn, "forward", _vis_attn_fwd)

                if quant_vision and (use_act_q or use_rmsnorm_q):

                    def _vis_mlp_fwd(mlp, x):
                        h = _apply_linear_or_packed(mlp.linear_fc1, x)
                        if use_act_q:
                            return mlp.linear_fc2.forward_gelu(h, approximate="tanh")
                        return mlp.linear_fc2(mlp.act_fn(h))

                    patches.bind(block.mlp, "forward", _vis_mlp_fwd)

                if quant_vision and use_rmsnorm_q:

                    def _vis_block_fwd(blk, x, position_embeddings):
                        if x.is_cuda:
                            n1 = pq.prepare_layernorm_quant(
                                x,
                                blk.norm1.weight,
                                blk.norm1.bias,
                                quant_spec,
                                eps=blk.norm1.eps,
                            )
                            x = x + blk.attn(n1, position_embeddings)
                            n2 = pq.prepare_layernorm_quant(
                                x,
                                blk.norm2.weight,
                                blk.norm2.bias,
                                quant_spec,
                                eps=blk.norm2.eps,
                            )
                            return x + blk.mlp(n2)
                        x = x + blk.attn(blk.norm1(x), position_embeddings)
                        return x + blk.mlp(blk.norm2(x))

                    patches.bind(block, "forward", _vis_block_fwd)

            if quant_vision and (use_rmsnorm_q or use_act_q):
                for merger in (
                    model.vlm.visual.merger,
                    *model.vlm.visual.deepstack_merger_list,
                ):

                    def _merger_fwd(m, x):
                        if m.use_postshuffle_norm:
                            x_view = x.view(-1, m.hidden_size)
                            if use_rmsnorm_q and x_view.is_cuda:
                                h = _apply_linear_or_packed(
                                    m.linear_fc1,
                                    pq.prepare_layernorm_quant(
                                        x_view,
                                        m.norm.weight,
                                        m.norm.bias,
                                        quant_spec,
                                        eps=m.norm.eps,
                                    ),
                                )
                            else:
                                h = m.linear_fc1(m.norm(x_view))
                        else:
                            h = m.linear_fc1(m.norm(x).view(-1, m.hidden_size))
                        if use_act_q:
                            return m.linear_fc2.forward_gelu(h, approximate="none")
                        return m.linear_fc2(m.act_fn(h))

                    patches.bind(merger, "forward", _merger_fwd)

        # 4. Language stage fusions: fused QKV+RMSNorm+RoPE+native GQA (zero repeat_interleave!),
        #    fused residual+RMSNorm(+quant), fused SwiGLU(+quant), slice DeepStack add
        if use_proj or use_rope or (quant_text and (use_rmsnorm_q or use_act_q)):
            from robotics_bench.models.psi0.modeling_psi0 import apply_rope

            for layer in model.vlm.language_model.layers:

                def _text_attn_fwd(attn, hidden_states, position_embeddings):
                    cos, sin = position_embeddings
                    if hasattr(attn, "merged_qkv"):
                        qkv = _apply_linear_or_packed(attn.merged_qkv, hidden_states)
                        if use_rope and qkv.is_cuda:
                            from robotics_kernels.common.psi_fused import (
                                fused_qkv_rmsnorm_rope_gqa_bhsd,
                            )

                            q, k, v = fused_qkv_rmsnorm_rope_gqa_bhsd(
                                qkv,
                                attn.q_norm.weight,
                                attn.k_norm.weight,
                                cos,
                                sin,
                                attn.num_heads,
                                attn.num_kv_heads,
                                eps=attn.q_norm.eps,
                            )
                        else:
                            q, k, v = qkv.split(attn.qkv_widths, dim=-1)
                            bsz, seq = q.shape[0], q.shape[1]
                            q = attn.q_norm(
                                q.reshape(bsz, seq, attn.num_heads, attn.head_dim)
                            ).transpose(1, 2)
                            k = attn.k_norm(
                                k.reshape(bsz, seq, attn.num_kv_heads, attn.head_dim)
                            ).transpose(1, 2)
                            v = v.reshape(
                                bsz, seq, attn.num_kv_heads, attn.head_dim
                            ).transpose(1, 2)
                            q, k = apply_rope(q, k, cos.unsqueeze(1), sin.unsqueeze(1))
                    else:
                        q = _apply_linear_or_packed(attn.q_proj, hidden_states)
                        k = _apply_linear_or_packed(attn.k_proj, hidden_states)
                        v = _apply_linear_or_packed(attn.v_proj, hidden_states)
                        bsz, seq = q.shape[0], q.shape[1]
                        q = attn.q_norm(
                            q.reshape(bsz, seq, attn.num_heads, attn.head_dim)
                        ).transpose(1, 2)
                        k = attn.k_norm(
                            k.reshape(bsz, seq, attn.num_kv_heads, attn.head_dim)
                        ).transpose(1, 2)
                        v = v.reshape(
                            bsz, seq, attn.num_kv_heads, attn.head_dim
                        ).transpose(1, 2)
                        q, k = apply_rope(q, k, cos.unsqueeze(1), sin.unsqueeze(1))

                    # Native GQA SDPA eliminates 56 repeat_interleave copies!
                    if attn.num_kv_groups > 1:
                        y = F.scaled_dot_product_attention(
                            q, k, v, is_causal=True, enable_gqa=True
                        )
                    else:
                        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    if quant_text and y.is_cuda:
                        return attn.o_proj.forward_packed(
                            pq.prepare_bhsd_quant(y, quant_spec)
                        )
                    y = (
                        y.transpose(1, 2)
                        .reshape(q.shape[0], q.shape[2], attn.num_heads * attn.head_dim)
                        .contiguous()
                    )
                    return attn.o_proj(y)

                patches.bind(layer.self_attn, "forward", _text_attn_fwd)

                def _text_mlp_fwd(mlp, x):
                    if hasattr(mlp, "merged_gate_up"):
                        gu = _apply_linear_or_packed(mlp.merged_gate_up, x)
                        if quant_text and use_act_q and gu.is_cuda:
                            if quant_spec == "fp4" and hasattr(
                                mlp.down_proj, "forward_swiglu"
                            ):
                                return mlp.down_proj.forward_swiglu(
                                    gu, gu.shape[-1] // 2
                                )
                            gate, up = gu.chunk(2, dim=-1)
                            return mlp.down_proj.forward_packed(
                                pq.prepare_silu_mul_quant(gate, up, quant_spec)
                            )
                        if gu.is_cuda and not quant_text:
                            from robotics_kernels.common.psi_fused import fused_swiglu

                            return mlp.down_proj(fused_swiglu(gu))
                        gate, up = gu.chunk(2, dim=-1)
                    else:
                        gate = _apply_linear_or_packed(mlp.gate_proj, x)
                        up = _apply_linear_or_packed(mlp.up_proj, x)
                        if quant_text and use_act_q and gate.is_cuda:
                            return mlp.down_proj.forward_packed(
                                pq.prepare_silu_mul_quant(gate, up, quant_spec)
                            )
                    return mlp.down_proj(F.silu(gate) * up)

                patches.bind(layer.mlp, "forward", _text_mlp_fwd)

                if quant_text and use_rmsnorm_q:

                    def _text_layer_quant_fwd(lyr, hidden_states, position_embeddings):
                        if hidden_states.is_cuda:
                            normed_attn = pq.prepare_rmsnorm_quant(
                                hidden_states,
                                lyr.input_layernorm.weight,
                                quant_spec,
                                eps=lyr.input_layernorm.eps,
                            )
                            attn_out = lyr.self_attn(normed_attn, position_embeddings)
                            hidden_states, normed_mlp = (
                                pq.prepare_residual_rmsnorm_quant(
                                    hidden_states,
                                    attn_out,
                                    lyr.post_attention_layernorm.weight,
                                    quant_spec,
                                    eps=lyr.post_attention_layernorm.eps,
                                )
                            )
                            return hidden_states + lyr.mlp(normed_mlp)
                        hidden_states = hidden_states + lyr.self_attn(
                            lyr.input_layernorm(hidden_states), position_embeddings
                        )
                        return hidden_states + lyr.mlp(
                            lyr.post_attention_layernorm(hidden_states)
                        )

                    patches.bind(layer, "forward", _text_layer_quant_fwd)
                elif use_proj:

                    def _text_layer_bf16_fwd(lyr, hidden_states, position_embeddings):
                        if hidden_states.is_cuda:
                            from robotics_kernels.common.psi_fused import (
                                fused_residual_rmsnorm,
                            )

                            attn_out = lyr.self_attn(
                                lyr.input_layernorm(hidden_states), position_embeddings
                            )
                            hidden_states, normed_mlp = fused_residual_rmsnorm(
                                hidden_states,
                                attn_out,
                                lyr.post_attention_layernorm.weight,
                                eps=lyr.post_attention_layernorm.eps,
                            )
                            return hidden_states + lyr.mlp(normed_mlp)
                        hidden_states = hidden_states + lyr.self_attn(
                            lyr.input_layernorm(hidden_states), position_embeddings
                        )
                        return hidden_states + lyr.mlp(
                            lyr.post_attention_layernorm(hidden_states)
                        )

                    patches.bind(layer, "forward", _text_layer_bf16_fwd)

        # 5. Action DiT Head fusions: zero-copy fused_joint_qkv_bhsd (zero torch.cat!),
        #    prepare_residual_norm_modulation (4 ops -> 1 kernel!), time_table_cache
        act_mod_spec = quant_spec if (quant_dit_act and use_mod_q) else None
        obs_mod_spec = quant_spec if (quant_dit_obs and use_mod_q) else None
        if (
            use_proj
            or use_time_cache
            or use_mod
            or use_res
            or quant_dit_act
            or quant_dit_obs
        ):
            for block in model.action_header.transformer_blocks:
                for ff, is_q in (
                    (block.ff_act, quant_dit_act),
                    (block.ff_obs, quant_dit_obs),
                ):
                    if ff is None or not is_q:
                        continue

                    def _dit_ff_fwd(mod, x):
                        h = _apply_linear_or_packed(mod.fc1, x)
                        if use_act_q:
                            return mod.fc2.forward_gelu(h, approximate="tanh")
                        return mod.fc2(mod.act(h))

                    patches.bind(ff, "forward", _dit_ff_fwd)

                def _dit_attn_fwd(attn, hidden_states, encoder_hidden_states):
                    if hasattr(attn, "merged_act_qkv"):
                        aq = _apply_linear_or_packed(attn.merged_act_qkv, hidden_states)
                        trim_obs_q = attn.context_pre_only and hasattr(
                            attn, "merged_obs_kv"
                        )
                        oq = _apply_linear_or_packed(
                            attn.merged_obs_kv if trim_obs_q else attn.merged_obs_qkv,
                            encoder_hidden_states,
                        )
                        bsz, t_act = aq.shape[0], aq.shape[1]
                        t_obs = oq.shape[1]
                        if aq.is_cuda and bsz == 1:
                            from robotics_kernels.common.psi_fused import (
                                fused_joint_qkv_bhsd,
                            )

                            q_all, k_all, v_all = fused_joint_qkv_bhsd(
                                aq, oq, attn.heads, trim_obs_q=trim_obs_q
                            )
                        else:
                            qa, ka, va = [
                                t.reshape(
                                    bsz, t_act, attn.heads, attn.head_dim
                                ).transpose(1, 2)
                                for t in aq.chunk(3, dim=-1)
                            ]
                            if trim_obs_q:
                                ko, vo = [
                                    t.reshape(
                                        bsz, t_obs, attn.heads, attn.head_dim
                                    ).transpose(1, 2)
                                    for t in oq.chunk(2, dim=-1)
                                ]
                                q_all = qa
                            else:
                                qo, ko, vo = [
                                    t.reshape(
                                        bsz, t_obs, attn.heads, attn.head_dim
                                    ).transpose(1, 2)
                                    for t in oq.chunk(3, dim=-1)
                                ]
                                q_all = torch.cat((qa, qo), dim=2)
                            k_all = torch.cat((ka, ko), dim=2)
                            v_all = torch.cat((va, vo), dim=2)
                        out = F.scaled_dot_product_attention(
                            q_all, k_all, v_all, is_causal=False
                        )
                        if out.is_cuda and (quant_dit_act or quant_dit_obs):
                            if trim_obs_q:
                                if quant_dit_act:
                                    return (
                                        attn.to_out.forward_packed(
                                            pq.prepare_bhsd_quant(out, quant_spec)
                                        ),
                                        None,
                                    )
                                return (
                                    attn.to_out(
                                        out.transpose(1, 2).reshape(
                                            bsz, t_act, attn.dim
                                        )
                                    ),
                                    None,
                                )
                            if quant_dit_act:
                                act_out = attn.to_out.forward_packed(
                                    pq.prepare_bhsd_quant(
                                        out, quant_spec, t_start=0, t_len=t_act
                                    )
                                )
                            else:
                                act_out = attn.to_out(
                                    out[:, :, :t_act]
                                    .transpose(1, 2)
                                    .reshape(bsz, t_act, attn.dim)
                                )
                            if quant_dit_obs:
                                obs_out = attn.to_add_out.forward_packed(
                                    pq.prepare_bhsd_quant(
                                        out, quant_spec, t_start=t_act, t_len=t_obs
                                    )
                                )
                            else:
                                obs_out = attn.to_add_out(
                                    out[:, :, t_act:]
                                    .transpose(1, 2)
                                    .reshape(bsz, t_obs, attn.dim)
                                )
                            return act_out, obs_out
                        if trim_obs_q:
                            out = out.transpose(1, 2).reshape(bsz, t_act, attn.dim)
                            return attn.to_out(out), None
                        out = out.transpose(1, 2).reshape(bsz, t_act + t_obs, attn.dim)
                        return attn.to_out(out[:, :t_act]), attn.to_add_out(
                            out[:, t_act:]
                        )

                    qa = _apply_linear_or_packed(attn.to_q, hidden_states)
                    ka = _apply_linear_or_packed(attn.to_k, hidden_states)
                    va = _apply_linear_or_packed(attn.to_v, hidden_states)
                    bsz, t_act = qa.shape[0], qa.shape[1]
                    qa, ka, va = [
                        t.reshape(bsz, t_act, attn.heads, attn.head_dim).transpose(1, 2)
                        for t in (qa, ka, va)
                    ]
                    qo = _apply_linear_or_packed(attn.add_q_proj, encoder_hidden_states)
                    ko = _apply_linear_or_packed(attn.add_k_proj, encoder_hidden_states)
                    vo = _apply_linear_or_packed(attn.add_v_proj, encoder_hidden_states)
                    t_obs = qo.shape[1]
                    qo, ko, vo = [
                        t.reshape(bsz, t_obs, attn.heads, attn.head_dim).transpose(1, 2)
                        for t in (qo, ko, vo)
                    ]
                    q_all = torch.cat((qa, qo), dim=2)
                    k_all = torch.cat((ka, ko), dim=2)
                    v_all = torch.cat((va, vo), dim=2)
                    out = F.scaled_dot_product_attention(
                        q_all, k_all, v_all, is_causal=False
                    )
                    out = out.transpose(1, 2).reshape(bsz, t_act + t_obs, attn.dim)
                    act_out = attn.to_out(out[:, :t_act])
                    obs_out = (
                        None
                        if attn.context_pre_only
                        else attn.to_add_out(out[:, t_act:])
                    )
                    return act_out, obs_out

                patches.bind(block.attn, "forward", _dit_attn_fwd)

            time_tables = {}

            def _get_time_table(header, steps: int, dtype, device):
                key = (steps, dtype, device)
                if key in time_tables:
                    return time_tables[key]
                sigmas = torch.linspace(
                    1.0, 0.0, steps + 1, device=device, dtype=torch.float32
                )
                timesteps = sigmas[:-1] * float(header.cfg.train_diffusion_steps)
                prep = []
                for idx in range(steps):
                    dt = float((sigmas[idx + 1] - sigmas[idx]).item())
                    emb = header.time_ins_embed(timesteps[idx : idx + 1])
                    if emb.ndim == 2:
                        emb = emb.unsqueeze(1)
                    gates = []
                    for blk in header.transformer_blocks:
                        ag = tuple(
                            t.contiguous()
                            for t in blk.norm1_act.linear(
                                blk.norm1_act.silu(emb)
                            ).chunk(6, dim=-1)
                        )
                        obs_coded = blk.norm1_obs.silu(emb)
                        if blk.context_pre_only:
                            obs_coded = obs_coded.to(dtype)
                        og = tuple(
                            t.contiguous()
                            for t in blk.norm1_obs.linear(obs_coded).chunk(
                                2 if blk.context_pre_only else 6, dim=-1
                            )
                        )
                        gates.append((ag, og))
                    out_gates = tuple(
                        t.contiguous()
                        for t in header.action_proj_out.adaLN_modulation(emb).chunk(
                            2, dim=-1
                        )
                    )
                    prep.append((dt, gates, out_gates))
                time_tables[key] = prep
                return prep

            def _fast_sample(header, vlm_hidden, states, noise, num_steps=None):
                steps = num_steps or header.cfg.num_inference_steps
                condition = header.obs_proj(vlm_hidden, states)
                sample = noise.to(vlm_hidden.dtype)
                if use_time_cache:
                    prep = _get_time_table(
                        header, steps, vlm_hidden.dtype, vlm_hidden.device
                    )
                else:
                    sigmas = torch.linspace(
                        1.0,
                        0.0,
                        steps + 1,
                        device=vlm_hidden.device,
                        dtype=torch.float32,
                    )
                    timesteps = sigmas[:-1] * float(header.cfg.train_diffusion_steps)
                    prep = []
                    for idx in range(steps):
                        dt = float((sigmas[idx + 1] - sigmas[idx]).item())
                        emb = header.time_ins_embed(timesteps[idx : idx + 1])
                        if emb.ndim == 2:
                            emb = emb.unsqueeze(1)
                        gates = []
                        for blk in header.transformer_blocks:
                            ag = blk.norm1_act.linear(blk.norm1_act.silu(emb)).chunk(
                                6, dim=-1
                            )
                            obs_coded = blk.norm1_obs.silu(emb)
                            if blk.context_pre_only:
                                obs_coded = obs_coded.to(vlm_hidden.dtype)
                            og = blk.norm1_obs.linear(obs_coded).chunk(
                                2 if blk.context_pre_only else 6, dim=-1
                            )
                            gates.append((ag, og))
                        out_gates = header.action_proj_out.adaLN_modulation(emb).chunk(
                            2, dim=-1
                        )
                        prep.append((dt, gates, out_gates))

                blocks = header.transformer_blocks
                n_blocks = len(blocks)
                for dt, gates, out_gates in prep:
                    x = header.action_proj_in(sample)
                    o = condition
                    # Block 0 inputs
                    ag0, og0 = gates[0]
                    na = _modulate(
                        x,
                        blocks[0].norm1_act.norm,
                        ag0[1],
                        ag0[0],
                        enabled=use_mod,
                        quant_spec=act_mod_spec,
                    )
                    no = _modulate(
                        o,
                        blocks[0].norm1_obs.norm,
                        og0[0] if blocks[0].context_pre_only else og0[1],
                        og0[1] if blocks[0].context_pre_only else og0[0],
                        enabled=use_mod,
                        quant_spec=obs_mod_spec,
                    )
                    for idx, (blk, (ag, og)) in enumerate(zip(blocks, gates)):
                        ax, ox = blk.attn(na, no)
                        # Rule 1: Residual + LayerNorm + Modulate (+ Quant) in 1 kernel!
                        x, na2 = _residual_modulate(
                            x,
                            ax,
                            ag[2],
                            blk.norm2_act,
                            ag[4],
                            ag[3],
                            res_enabled=use_res,
                            mod_enabled=use_mod,
                            quant_spec=act_mod_spec,
                        )
                        ff_a = blk.ff_act(na2)
                        if idx + 1 < n_blocks:
                            ag_next, og_next = gates[idx + 1]
                            x, na = _residual_modulate(
                                x,
                                ff_a,
                                ag[5],
                                blocks[idx + 1].norm1_act.norm,
                                ag_next[1],
                                ag_next[0],
                                res_enabled=use_res,
                                mod_enabled=use_mod,
                                quant_spec=act_mod_spec,
                            )
                        else:
                            x = _residual(x, ff_a, ag[5], enabled=use_res)

                        if not blk.context_pre_only:
                            o, no2 = _residual_modulate(
                                o,
                                ox,
                                og[2],
                                blk.norm2_obs,
                                og[4],
                                og[3],
                                res_enabled=use_res,
                                mod_enabled=use_mod,
                                quant_spec=obs_mod_spec,
                            )
                            ff_o = blk.ff_obs(no2)
                            if idx + 1 < n_blocks:
                                nxt = blocks[idx + 1]
                                og_next = gates[idx + 1][1]
                                o, no = _residual_modulate(
                                    o,
                                    ff_o,
                                    og[5],
                                    nxt.norm1_obs.norm,
                                    og_next[0] if nxt.context_pre_only else og_next[1],
                                    og_next[1] if nxt.context_pre_only else og_next[0],
                                    res_enabled=use_res,
                                    mod_enabled=use_mod,
                                    quant_spec=obs_mod_spec,
                                )
                            else:
                                o = _residual(o, ff_o, og[5], enabled=use_res)

                    shift_out, scale_out = out_gates
                    if header.action_proj_out.final_layer_norm:
                        modulated = _modulate(
                            x,
                            header.action_proj_out.norm_final,
                            scale_out,
                            shift_out,
                            enabled=use_mod,
                        )
                    else:
                        modulated = x * scale_out + shift_out
                    pred = header.action_proj_out.linear(modulated)
                    sample = (sample.float() + dt * pred).to(pred.dtype)
                return sample.float()

            patches.bind(model.action_header, "sample", _fast_sample)

        # 6. Rule 4: Per-stage CUDA Graphs (Vision / Language / Action DiT)
        if use_graph:
            orig_vision = model.encode_vision
            orig_language = model.encode_language
            orig_action = model.sample_action_head
            vision_graphs = {}
            language_graphs = {}
            action_graphs = {}

            def _graph_vision(m, pixel_values):
                if not pixel_values.is_cuda:
                    return orig_vision(pixel_values)
                key = (pixel_values.shape, pixel_values.dtype, pixel_values.device)
                if key not in vision_graphs:
                    static_pix = pixel_values.clone()
                    stream = torch.cuda.Stream(device=pixel_values.device)
                    stream.wait_stream(torch.cuda.current_stream(pixel_values.device))
                    with torch.cuda.stream(stream):
                        orig_vision(static_pix)
                        orig_vision(static_pix)
                    torch.cuda.current_stream(pixel_values.device).wait_stream(stream)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        static_out = orig_vision(static_pix)
                    vision_graphs[key] = (g, static_pix, static_out)
                    report["cuda_graphs"]["vision"] += 1
                g, static_pix, static_out = vision_graphs[key]
                static_pix.copy_(pixel_values)
                g.replay()
                return static_out

            def _graph_language(m, input_ids, visual_idx, merged_vision, deep_features):
                if not merged_vision.is_cuda:
                    return orig_language(
                        input_ids, visual_idx, merged_vision, deep_features
                    )
                key = (
                    input_ids.shape,
                    merged_vision.shape,
                    merged_vision.dtype,
                    merged_vision.device,
                    len(deep_features),
                )
                if key not in language_graphs:
                    s_ids = input_ids.clone()
                    s_vidx = visual_idx.clone()
                    s_merged = merged_vision.clone()
                    s_deep = [t.clone() for t in deep_features]
                    stream = torch.cuda.Stream(device=merged_vision.device)
                    stream.wait_stream(torch.cuda.current_stream(merged_vision.device))
                    with torch.cuda.stream(stream):
                        orig_language(s_ids, s_vidx, s_merged, s_deep)
                        orig_language(s_ids, s_vidx, s_merged, s_deep)
                    torch.cuda.current_stream(merged_vision.device).wait_stream(stream)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        s_out = orig_language(s_ids, s_vidx, s_merged, s_deep)
                    language_graphs[key] = (g, s_ids, s_vidx, s_merged, s_deep, s_out)
                    report["cuda_graphs"]["language"] += 1
                g, s_ids, s_vidx, s_merged, s_deep, s_out = language_graphs[key]
                s_ids.copy_(input_ids)
                s_vidx.copy_(visual_idx)
                s_merged.copy_(merged_vision)
                for dst, src in zip(s_deep, deep_features):
                    dst.copy_(src)
                g.replay()
                return s_out

            def _graph_action(m, vlm_hidden, states, noise, num_steps=None):
                if not vlm_hidden.is_cuda:
                    return orig_action(vlm_hidden, states, noise, num_steps=num_steps)
                steps = num_steps or m.cfg.num_inference_steps
                key = (
                    vlm_hidden.shape,
                    states.shape,
                    noise.shape,
                    vlm_hidden.dtype,
                    vlm_hidden.device,
                    steps,
                )
                if key not in action_graphs:
                    s_vlm = vlm_hidden.clone()
                    s_st = states.clone()
                    s_noise = noise.clone()
                    stream = torch.cuda.Stream(device=vlm_hidden.device)
                    stream.wait_stream(torch.cuda.current_stream(vlm_hidden.device))
                    with torch.cuda.stream(stream):
                        orig_action(s_vlm, s_st, s_noise, num_steps=steps)
                        orig_action(s_vlm, s_st, s_noise, num_steps=steps)
                    torch.cuda.current_stream(vlm_hidden.device).wait_stream(stream)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        s_out = orig_action(s_vlm, s_st, s_noise, num_steps=steps)
                    action_graphs[key] = (g, s_vlm, s_st, s_noise, s_out)
                    report["cuda_graphs"]["action"] += 1
                g, s_vlm, s_st, s_noise, s_out = action_graphs[key]
                s_vlm.copy_(vlm_hidden)
                s_st.copy_(states)
                s_noise.copy_(noise)
                g.replay()
                return s_out

            patches.bind(model, "encode_vision", _graph_vision)
            patches.bind(model, "encode_language", _graph_language)
            patches.bind(model, "sample_action_head", _graph_action)

        yield report
    finally:
        patches.restore()
