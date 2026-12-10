"""Declarative 4-rule quantized fusion adapter for DynamicVLA (FastVLM/Qwen2 + Expert)."""

from __future__ import annotations

from contextlib import contextmanager

from ..patching import Patches
from ..fusion_template import (
    ActQuantBoundary,
    ModelFusionSpec,
    NormQuantBoundary,
    SiblingLinearGroup,
    apply_fusion_spec,
)


def dynamicvla_fusion_spec(
    model, *, scopes: tuple[str, ...] = ("text", "expert")
) -> ModelFusionSpec:
    """Discover DynamicVLA's Qwen2 VLM + Action Expert boundaries declaratively."""
    norm_boundaries: list[NormQuantBoundary] = []
    act_boundaries: list[ActQuantBoundary] = []
    sibling_groups: list[SiblingLinearGroup] = []

    def in_scope(name: str) -> bool:
        is_expert = "lm_expert." in name
        is_text = "text_model." in name and not is_expert
        if "text" in scopes and is_text:
            return True
        if "expert" in scopes and is_expert:
            return True
        return False

    for name, module in model.named_modules():
        if not in_scope(name):
            continue
        if (
            hasattr(module, "input_layernorm")
            and hasattr(module, "self_attn")
            and hasattr(module, "post_attention_layernorm")
            and hasattr(module, "mlp")
        ):
            attn = module.self_attn
            qkv_refs = tuple(
                (attn, attr)
                for attr in ("q_proj", "k_proj", "v_proj")
                if hasattr(attn, attr)
            )
            if qkv_refs:
                norm_boundaries.append(
                    NormQuantBoundary(
                        name=f"{name}.input_layernorm",
                        norm_module=module.input_layernorm,
                        consumer_refs=qkv_refs,
                        norm_kind="rmsnorm",
                        scale_offset=0.0,
                        eps_attr="variance_epsilon",
                    )
                )
                if len(qkv_refs) >= 2:
                    sibling_groups.append(
                        SiblingLinearGroup(
                            name=f"{name}.self_attn.qkv",
                            parent_module=attn,
                            member_names=tuple(attr for _, attr in qkv_refs),
                        )
                    )
            mlp = module.mlp
            if all(hasattr(mlp, a) for a in ("gate_proj", "up_proj", "down_proj")):
                norm_boundaries.append(
                    NormQuantBoundary(
                        name=f"{name}.post_attention_layernorm",
                        norm_module=module.post_attention_layernorm,
                        consumer_refs=((mlp, "gate_proj"), (mlp, "up_proj")),
                        norm_kind="rmsnorm",
                        scale_offset=0.0,
                        eps_attr="variance_epsilon",
                    )
                )
                sibling_groups.append(
                    SiblingLinearGroup(
                        name=f"{name}.mlp.gate_up",
                        parent_module=mlp,
                        member_names=("gate_proj", "up_proj"),
                    )
                )
                act_boundaries.append(
                    ActQuantBoundary(
                        name=f"{name}.mlp",
                        parent_module=mlp,
                        act_kind="silu_mul",
                        producer_names=("gate_proj", "up_proj"),
                        consumer_name="down_proj",
                    )
                )

    def selector(module_name: str) -> str | None:
        leaf = module_name.rsplit(".", 1)[-1]
        if leaf not in {
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        }:
            return None
        if "lm_expert." in module_name:
            return "expert" if "expert" in scopes else None
        if "text_model." in module_name:
            return "text" if "text" in scopes else None
        return None

    return ModelFusionSpec(
        model_name="dynamicvla",
        norm_boundaries=tuple(norm_boundaries),
        act_boundaries=tuple(act_boundaries),
        sibling_groups=tuple(sibling_groups),
        candidate_selector=selector,
    )


def _bind_dynamicvla_flow_graph(model, patches: Patches, report: dict):
    """Rule 4: hoist loop-invariant masks/timesteps and capture the denoising loop in one CUDA Graph."""
    import torch
    import torch.nn.functional as F

    from robotics_bench.models.dynamicvla.modeling_dynamicvla import (
        create_sinusoidal_pos_embedding,
        make_att_2d_masks,
    )

    graphs: dict[tuple, dict] = {}
    stats = {"captures": 0, "replays": 0}
    report["cuda_graph"] = stats

    def _run_loop(
        self, x_t, full_att_2d_masks, position_ids, past_kv, time_embs, dt_tensor
    ):
        cur = x_t.clone()
        for step_emb in time_embs:
            action_emb = self.action_in_proj(cur)
            t_emb = step_emb.to(dtype=action_emb.dtype).expand_as(action_emb)
            action_time_emb = self.action_time_mlp_out(
                F.silu(self.action_time_mlp_in(torch.cat([action_emb, t_emb], dim=2)))
            )
            outputs_embeds, _ = self.vlm_with_expert.forward(
                attention_mask=full_att_2d_masks,
                position_ids=position_ids,
                past_key_values=past_kv,
                inputs_embeds=[None, action_time_emb],
                use_cache=self.config.use_cache,
                fill_kv_cache=False,
            )
            suffix_out = outputs_embeds[1][:, -self.config.chunk_size :].to(
                dtype=torch.float32
            )
            v_t = self.action_out_proj(suffix_out)
            cur = cur + dt_tensor * v_t
        return cur

    def sample_actions_graphed(
        self, images, img_masks, lang_tokens, lang_masks, state, noise=None
    ):
        bsize = state.shape[0]
        device = state.device
        if noise is None:
            noise = self._sample_noise(
                (bsize, self.config.chunk_size, self.config.max_action_dim), device
            )
        prefix_pad_masks, past_key_values = self.sample_vlm_embedding(
            images, img_masks, lang_tokens, lang_masks, state
        )
        num_steps = int(self.config.num_steps)
        dt_val = -1.0 / num_steps
        suffix_len = int(self.config.chunk_size)
        prefix_len = int(prefix_pad_masks.shape[1])

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
            bsize, suffix_len, prefix_len
        )
        suffix_pad_masks = torch.ones(
            bsize, suffix_len, dtype=torch.bool, device=device
        )
        suffix_att_masks = torch.ones(
            bsize, suffix_len, dtype=torch.float32, device=device
        )
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat(
            [prefix_pad_2d_masks, suffix_att_2d_masks], dim=2
        ).contiguous()
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = self._get_position_ids(
            prefix_offsets, suffix_pad_masks
        ).contiguous()

        key = (
            bsize,
            prefix_len,
            suffix_len,
            num_steps,
            tuple(sorted(past_key_values.keys())),
            tuple(
                (
                    tuple(past_key_values[i]["key_states"].shape),
                    past_key_values[i]["key_states"].dtype,
                )
                for i in sorted(past_key_values.keys())
            ),
        )
        entry = graphs.get(key)
        if entry is None:
            dt_tensor = torch.tensor(dt_val, dtype=torch.float32, device=device)
            time_embs = []
            t_cur = torch.tensor(1.0, dtype=torch.float32, device=device)
            for _ in range(num_steps):
                te = create_sinusoidal_pos_embedding(
                    t_cur.expand(bsize),
                    self.vlm_with_expert.expert_hidden_size,
                    self.config.min_period,
                    self.config.max_period,
                    device=device,
                )[:, None, :].contiguous()
                time_embs.append(te)
                t_cur = t_cur + dt_tensor

            static_noise = noise.clone().contiguous()
            static_mask = full_att_2d_masks.clone()
            static_pos = position_ids.clone()
            static_kv = {
                i: {
                    "key_states": v["key_states"].clone().contiguous(),
                    "value_states": v["value_states"].clone().contiguous(),
                }
                for i, v in past_key_values.items()
            }
            # Warmup on a side stream before CUDA Graph capture
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                _ = _run_loop(
                    self,
                    static_noise,
                    static_mask,
                    static_pos,
                    static_kv,
                    time_embs,
                    dt_tensor,
                )
            torch.cuda.current_stream(device).wait_stream(s)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = _run_loop(
                    self,
                    static_noise,
                    static_mask,
                    static_pos,
                    static_kv,
                    time_embs,
                    dt_tensor,
                )
            entry = {
                "graph": graph,
                "noise": static_noise,
                "mask": static_mask,
                "pos": static_pos,
                "kv": static_kv,
                "time_embs": time_embs,
                "dt": dt_tensor,
                "out": static_out,
            }
            graphs[key] = entry
            stats["captures"] += 1

        entry["noise"].copy_(noise)
        entry["mask"].copy_(full_att_2d_masks)
        entry["pos"].copy_(position_ids)
        for i, v in past_key_values.items():
            entry["kv"][i]["key_states"].copy_(v["key_states"])
            entry["kv"][i]["value_states"].copy_(v["value_states"])
        entry["graph"].replay()
        stats["replays"] += 1
        return entry["out"].clone()

    patches.bind(model, "sample_actions", sample_actions_graphed)


@contextmanager
def optimize_dynamicvla(
    model,
    *,
    precision: str = "int8",
    scopes: tuple[str, ...] = ("text", "expert"),
    tactic: int = 0,
    shared_quant: bool = True,
    group_siblings: bool = False,
    group_views: bool = False,
    biasless_epilogue: bool = True,
    fuse_norm_quant: bool = True,
    fuse_act_quant: bool = True,
    pack_reuse: bool = True,
    cuda_graph: bool = False,
):
    """Apply the 4-rule quantized fusion template to DynamicVLA."""
    spec = dynamicvla_fusion_spec(model, scopes=scopes)
    patches = Patches()
    with apply_fusion_spec(
        model,
        spec,
        precision=precision,
        scopes=scopes,
        tactic=tactic,
        shared_quant=shared_quant,
        group_siblings=group_siblings,
        group_views=group_views,
        biasless_epilogue=biasless_epilogue,
        fuse_norm_quant=fuse_norm_quant,
        fuse_act_quant=fuse_act_quant,
        pack_reuse=pack_reuse,
    ) as report:
        try:
            if cuda_graph:
                _bind_dynamicvla_flow_graph(model, patches, report)
            yield report
        finally:
            patches.restore()
