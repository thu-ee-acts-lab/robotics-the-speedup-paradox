"""Standalone PyTorch implementation of the Psi0 VLA architecture.

Architecture matches the released Psi0 flow-matching policies:
- VLM Backbone (Qwen3-VL-2B-Instruct):
  - Vision Encoder: 24 ViT blocks (D=1024, H=16, head_dim=64, MLP=4096 GELU-tanh,
    2D RoPE, PatchEmbed3D, 2x2 spatial PatchMerger + 3 DeepStack mergers at [5,11,17])
    -> 96 block Linear layers, default 308 patches (1x14x22) -> 77 visual tokens.
  - Language Model: 28 Transformer layers (D=2048, MLP=6144 SwiGLU, GQA 16Q/8KV,
    head_dim=128, Q/K RMSNorm, M-RoPE, DeepStack visual residual injection at layers 0..2)
    -> 196 block Linear layers, default 110 tokens (77 visual + 33 text).
- Flow-Matching Action Head (ActionTransformerModel):
  - 6 SD3-style dual-stream VLATransformerBlocks (D=1536, H=24, head_dim=64,
    MLP=6144 GELU-tanh, block 5 context_pre_only=True, AdaLayerNormZero/Continuous)
    -> 69 block Linear layers (30 action tokens + 111 obs tokens), 10 Euler steps.
  - Presets: `decoupled_wbc` (36-D action, 36-D state) and `sonic` (78-D action, 43-D state).

Zero external dependencies beyond PyTorch (`torch`, `torch.nn`, `torch.nn.functional`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Psi0Config:
    """Configuration for standalone Psi0 model instantiation."""

    # Vision encoder (Qwen3-VL-2B ViT)
    vision_depth: int = 24
    vision_hidden_size: int = 1024
    vision_num_heads: int = 16
    vision_intermediate_size: int = 4096
    vision_patch_size: int = 16
    vision_temporal_patch_size: int = 2
    vision_spatial_merge_size: int = 2
    vision_out_hidden_size: int = 2048
    vision_deepstack_indexes: tuple[int, ...] = (5, 11, 17)
    vision_grid_thw: tuple[int, int, int] = (1, 14, 22)

    # Language model (Qwen3-VL-2B Text)
    text_num_layers: int = 28
    text_hidden_size: int = 2048
    text_intermediate_size: int = 6144
    text_num_heads: int = 16
    text_num_kv_heads: int = 8
    text_head_dim: int = 128
    text_rms_norm_eps: float = 1e-6
    text_vocab_size: int = 151936
    text_seq_len: int = 110
    text_visual_start: int = 15

    # Action Transformer Head (6-block dual-stream flow matching DiT)
    action_num_blocks: int = 6
    action_hidden_dim: int = 1536
    action_num_heads: int = 24
    action_head_dim: int = 64
    action_mlp_ratio: int = 4
    action_chunk_size: int = 30
    action_dim: int = 36
    odim: int = 36
    time_dim: int = 256
    num_inference_steps: int = 10
    train_diffusion_steps: int = 1000
    final_layer_norm: bool = False

    @property
    def num_vision_patches(self) -> int:
        t, h, w = self.vision_grid_thw
        return t * h * w

    @property
    def num_visual_tokens(self) -> int:
        return self.num_vision_patches // (self.vision_spatial_merge_size**2)

    @classmethod
    def decoupled_wbc(cls) -> "Psi0Config":
        """Released 36-D Decoupled-WBC checkpoint architecture."""
        return cls(action_dim=36, odim=36, action_chunk_size=30, num_inference_steps=10)

    @classmethod
    def sonic(cls) -> "Psi0Config":
        """Released 78-D SONIC checkpoint architecture (64-D token + 14-D hands)."""
        return cls(action_dim=78, odim=43, action_chunk_size=30, num_inference_steps=10)


class Psi0RMSNorm(nn.Module):
    """RMSNorm matching Qwen3-VL float32 variance reduction semantics."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        variance = x_fp32.pow(2).mean(-1, keepdim=True)
        out = x_fp32 * torch.rsqrt(variance + self.eps)
        return self.weight * out.to(input_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply half-split rotary embeddings to Q and K."""
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen3VLPatchEmbed(nn.Module):
    """3D patch embedding matching Qwen3-VL (temporal=2, patch=16x16)."""

    def __init__(self, cfg: Psi0Config):
        super().__init__()
        self.patch_size = cfg.vision_patch_size
        self.temporal_patch_size = cfg.vision_temporal_patch_size
        self.embed_dim = cfg.vision_hidden_size
        kernel = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.proj = nn.Conv3d(
            3, self.embed_dim, kernel_size=kernel, stride=kernel, bias=True
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = pixel_values.view(
            -1, 3, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        return self.proj(x).view(-1, self.embed_dim)


class Qwen3VLPatchMerger(nn.Module):
    """2x2 spatial token merger (1024 -> 4096 -> 2048)."""

    def __init__(self, cfg: Psi0Config, *, use_postshuffle_norm: bool = False):
        super().__init__()
        self.hidden_size = cfg.vision_hidden_size * (cfg.vision_spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        norm_dim = self.hidden_size if use_postshuffle_norm else cfg.vision_hidden_size
        self.norm = nn.LayerNorm(norm_dim, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(
            self.hidden_size, cfg.vision_out_hidden_size, bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_postshuffle_norm:
            x = self.norm(x.view(-1, self.hidden_size))
        else:
            x = self.norm(x).view(-1, self.hidden_size)
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class Qwen3VLVisionAttention(nn.Module):
    """Vision self-attention with fused QKV, 2D RoPE, and SDPA."""

    def __init__(self, cfg: Psi0Config):
        super().__init__()
        self.dim = cfg.vision_hidden_size
        self.num_heads = cfg.vision_num_heads
        self.head_dim = self.dim // self.num_heads
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        seq = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(seq, 3, self.num_heads, self.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        q, k = apply_rope(q, k, cos.unsqueeze(1), sin.unsqueeze(1))
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        y = y.squeeze(0).transpose(0, 1).reshape(seq, self.dim).contiguous()
        return self.proj(y)


class Qwen3VLVisionMLP(nn.Module):
    def __init__(self, cfg: Psi0Config):
        super().__init__()
        self.linear_fc1 = nn.Linear(
            cfg.vision_hidden_size, cfg.vision_intermediate_size, bias=True
        )
        self.act_fn = nn.GELU(approximate="tanh")
        self.linear_fc2 = nn.Linear(
            cfg.vision_intermediate_size, cfg.vision_hidden_size, bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class Qwen3VLVisionBlock(nn.Module):
    def __init__(self, cfg: Psi0Config):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.vision_hidden_size, eps=1e-6)
        self.attn = Qwen3VLVisionAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.vision_hidden_size, eps=1e-6)
        self.mlp = Qwen3VLVisionMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), position_embeddings)
        x = x + self.mlp(self.norm2(x))
        return x


class Qwen3VLVisionEncoder(nn.Module):
    """24-layer Qwen3-VL ViT encoder with 3 DeepStack mergers."""

    def __init__(self, cfg: Psi0Config):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = Qwen3VLPatchEmbed(cfg)
        self.deepstack_visual_indexes = tuple(cfg.vision_deepstack_indexes)
        self.blocks = nn.ModuleList(
            [Qwen3VLVisionBlock(cfg) for _ in range(cfg.vision_depth)]
        )
        self.merger = Qwen3VLPatchMerger(cfg, use_postshuffle_norm=False)
        self.deepstack_merger_list = nn.ModuleList(
            [
                Qwen3VLPatchMerger(cfg, use_postshuffle_norm=True)
                for _ in self.deepstack_visual_indexes
            ]
        )

        # Static 2D positional embedding & rotary tables for the configured grid.
        seq = cfg.num_vision_patches
        head_dim = cfg.vision_hidden_size // cfg.vision_num_heads
        self.register_buffer(
            "pos_embed_cache", torch.zeros(seq, cfg.vision_hidden_size)
        )
        freqs = torch.linspace(0.0, 1.0, seq).unsqueeze(1) * torch.linspace(
            0.1, 1.0, head_dim
        ).unsqueeze(0)
        self.register_buffer("rot_cos", torch.cos(freqs))
        self.register_buffer("rot_sin", torch.sin(freqs))

    def forward(
        self, pixel_values: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.patch_embed(pixel_values) + self.pos_embed_cache.to(pixel_values.dtype)
        pos_emb = (
            self.rot_cos.to(pixel_values.dtype),
            self.rot_sin.to(pixel_values.dtype),
        )
        deep_features: list[torch.Tensor] = []
        for idx, block in enumerate(self.blocks):
            x = block(x, pos_emb)
            if idx in self.deepstack_visual_indexes:
                deep_features.append(self.deepstack_merger_list[len(deep_features)](x))
        return self.merger(x), deep_features


class Qwen3VLTextAttention(nn.Module):
    """Qwen3-VL GQA (16Q/8KV, head_dim=128) with Q/K RMSNorm and M-RoPE."""

    def __init__(self, cfg: Psi0Config):
        super().__init__()
        self.num_heads = cfg.text_num_heads
        self.num_kv_heads = cfg.text_num_kv_heads
        self.head_dim = cfg.text_head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.q_proj = nn.Linear(
            cfg.text_hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            cfg.text_hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            cfg.text_hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, cfg.text_hidden_size, bias=False
        )
        self.q_norm = Psi0RMSNorm(self.head_dim, eps=cfg.text_rms_norm_eps)
        self.k_norm = Psi0RMSNorm(self.head_dim, eps=cfg.text_rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        bsz, seq, _ = hidden_states.shape
        q = self.q_norm(
            self.q_proj(hidden_states).view(bsz, seq, self.num_heads, self.head_dim)
        ).transpose(1, 2)
        k = self.k_norm(
            self.k_proj(hidden_states).view(bsz, seq, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v = (
            self.v_proj(hidden_states)
            .view(bsz, seq, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        cos, sin = position_embeddings
        q, k = apply_rope(q, k, cos.unsqueeze(1), sin.unsqueeze(1))
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = (
            y.transpose(1, 2)
            .reshape(bsz, seq, self.num_heads * self.head_dim)
            .contiguous()
        )
        return self.o_proj(y)


class Qwen3VLTextMLP(nn.Module):
    """SwiGLU MLP (2048 -> 6144 -> 2048, bias=False)."""

    def __init__(self, cfg: Psi0Config):
        super().__init__()
        self.gate_proj = nn.Linear(
            cfg.text_hidden_size, cfg.text_intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            cfg.text_hidden_size, cfg.text_intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            cfg.text_intermediate_size, cfg.text_hidden_size, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3VLTextLayer(nn.Module):
    def __init__(self, cfg: Psi0Config):
        super().__init__()
        self.input_layernorm = Psi0RMSNorm(
            cfg.text_hidden_size, eps=cfg.text_rms_norm_eps
        )
        self.self_attn = Qwen3VLTextAttention(cfg)
        self.post_attention_layernorm = Psi0RMSNorm(
            cfg.text_hidden_size, eps=cfg.text_rms_norm_eps
        )
        self.mlp = Qwen3VLTextMLP(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings
        )
        hidden_states = hidden_states + self.mlp(
            self.post_attention_layernorm(hidden_states)
        )
        return hidden_states


class Qwen3VLLanguageModel(nn.Module):
    """28-layer Qwen3-VL-2B text decoder with DeepStack visual injection."""

    def __init__(self, cfg: Psi0Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.text_vocab_size, cfg.text_hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3VLTextLayer(cfg) for _ in range(cfg.text_num_layers)]
        )
        self.norm = Psi0RMSNorm(cfg.text_hidden_size, eps=cfg.text_rms_norm_eps)
        freqs = torch.linspace(0.0, 1.0, cfg.text_seq_len).unsqueeze(
            1
        ) * torch.linspace(0.1, 1.0, cfg.text_head_dim).unsqueeze(0)
        self.register_buffer("rot_cos", torch.cos(freqs).unsqueeze(0))
        self.register_buffer("rot_sin", torch.sin(freqs).unsqueeze(0))

    def forward(
        self,
        input_ids: torch.Tensor,
        visual_idx: torch.Tensor,
        merged_vision: torch.Tensor,
        deep_features: list[torch.Tensor],
    ) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        h = h.index_copy(1, visual_idx, merged_vision.unsqueeze(0).to(h.dtype))
        pos_emb = (
            self.rot_cos[:, : h.shape[1]].to(h.dtype),
            self.rot_sin[:, : h.shape[1]].to(h.dtype),
        )
        for idx, layer in enumerate(self.layers):
            h = layer(h, pos_emb)
            if idx < len(deep_features):
                h = h.index_copy(
                    1,
                    visual_idx,
                    h.index_select(1, visual_idx)
                    + deep_features[idx].unsqueeze(0).to(h.dtype),
                )
        return self.norm(h)


class Qwen3VLBackbone(nn.Module):
    """Combined Qwen3-VL-2B Vision + Language backbone."""

    def __init__(self, cfg: Psi0Config):
        super().__init__()
        self.visual = Qwen3VLVisionEncoder(cfg)
        self.language_model = Qwen3VLLanguageModel(cfg)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        visual_idx: torch.Tensor,
    ) -> torch.Tensor:
        merged, deep = self.visual(pixel_values)
        return self.language_model(input_ids, visual_idx, merged, deep)


class TimeNetwork(nn.Module):
    """Sinusoidal timestep projection matching Psi0 `_TimeNetwork`."""

    def __init__(self, time_dim: int, out_dim: int):
        super().__init__()
        half_dim = time_dim // 2
        w = math.log(10000.0) / (half_dim - 1)
        freqs = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -w)
        self.w = nn.Parameter(freqs, requires_grad=False)
        self.out_net = nn.Sequential(
            nn.Linear(time_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        ang = t.to(self.w.dtype)[..., None] * self.w
        emb = torch.cat((torch.cos(ang), torch.sin(ang)), dim=-1)
        return self.out_net(emb.to(self.out_net[0].weight.dtype))


class AdaLayerNormZero(nn.Module):
    """SD3/Psi0 AdaLN-Zero producing 6 modulation vectors."""

    def __init__(self, dim: int):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, 6 * dim, bias=True)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(
        self, x: torch.Tensor, emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if emb.ndim == 2:
            emb = emb.unsqueeze(1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.linear(
            self.silu(emb)
        ).chunk(6, dim=-1)
        return (
            self.norm(x) * (1 + scale_msa) + shift_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        )


class AdaLayerNormContinuous(nn.Module):
    """SD3/Psi0 AdaLN-Continuous for context_pre_only final block."""

    def __init__(self, dim: int):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, 2 * dim, bias=True)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if emb.ndim == 2:
            emb = emb.unsqueeze(1)
        scale, shift = self.linear(self.silu(emb).to(x.dtype)).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale) + shift


class ActionFeedForward(nn.Module):
    """GELU-tanh MLP (1536 -> 6144 -> 1536, bias=True)."""

    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        inner = dim * mult
        self.fc1 = nn.Linear(dim, inner, bias=True)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(inner, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class JointVLAAttention(nn.Module):
    """SD3-style dual-stream joint self-attention between action and observation streams."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        *,
        context_pre_only: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.heads = num_heads
        self.head_dim = head_dim
        self.context_pre_only = context_pre_only
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_k = nn.Linear(dim, dim, bias=True)
        self.to_v = nn.Linear(dim, dim, bias=True)
        self.add_q_proj = nn.Linear(dim, dim, bias=True)
        self.add_k_proj = nn.Linear(dim, dim, bias=True)
        self.add_v_proj = nn.Linear(dim, dim, bias=True)
        self.to_out = nn.Linear(dim, dim, bias=True)
        self.to_add_out = None if context_pre_only else nn.Linear(dim, dim, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, t_act, _ = hidden_states.shape
        q = (
            self.to_q(hidden_states)
            .view(bsz, t_act, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.to_k(hidden_states)
            .view(bsz, t_act, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.to_v(hidden_states)
            .view(bsz, t_act, self.heads, self.head_dim)
            .transpose(1, 2)
        )

        t_obs = encoder_hidden_states.shape[1]
        oq = (
            self.add_q_proj(encoder_hidden_states)
            .view(bsz, t_obs, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        ok = (
            self.add_k_proj(encoder_hidden_states)
            .view(bsz, t_obs, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        ov = (
            self.add_v_proj(encoder_hidden_states)
            .view(bsz, t_obs, self.heads, self.head_dim)
            .transpose(1, 2)
        )

        q_all = torch.cat((q, oq), dim=2)
        k_all = torch.cat((k, ok), dim=2)
        v_all = torch.cat((v, ov), dim=2)
        out = F.scaled_dot_product_attention(q_all, k_all, v_all, is_causal=False)
        out = out.transpose(1, 2).reshape(bsz, t_act + t_obs, self.dim)
        act_out = self.to_out(out[:, :t_act])
        obs_out = None if self.context_pre_only else self.to_add_out(out[:, t_act:])
        return act_out, obs_out


class VLATransformerBlock(nn.Module):
    """Dual-stream MMDiT/VLA transformer block for Psi0 Action Head."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        *,
        mlp_ratio: int = 4,
        context_pre_only: bool = False,
    ):
        super().__init__()
        self.context_pre_only = context_pre_only
        self.norm1_act = AdaLayerNormZero(dim)
        self.norm1_obs = (
            AdaLayerNormContinuous(dim) if context_pre_only else AdaLayerNormZero(dim)
        )
        self.attn = JointVLAAttention(
            dim, num_heads, head_dim, context_pre_only=context_pre_only
        )
        self.norm2_act = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff_act = ActionFeedForward(dim, mult=mlp_ratio)
        if not context_pre_only:
            self.norm2_obs = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.ff_obs = ActionFeedForward(dim, mult=mlp_ratio)
        else:
            self.norm2_obs = None
            self.ff_obs = None

    def forward(
        self,
        action_hidden: torch.Tensor,
        obs_hidden: torch.Tensor,
        temb: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        norm_act, gate_msa_act, shift_mlp_act, scale_mlp_act, gate_mlp_act = (
            self.norm1_act(action_hidden, temb)
        )
        obs_temb = temb[:, -1] if temb.ndim > 2 else temb
        if self.context_pre_only:
            norm_obs = self.norm1_obs(obs_hidden, obs_temb)
            gate_msa_obs = shift_mlp_obs = scale_mlp_obs = gate_mlp_obs = None
        else:
            norm_obs, gate_msa_obs, shift_mlp_obs, scale_mlp_obs, gate_mlp_obs = (
                self.norm1_obs(obs_hidden, obs_temb)
            )
        act_attn, obs_attn = self.attn(norm_act, norm_obs)
        action_hidden = action_hidden + gate_msa_act * act_attn
        norm_act2 = self.norm2_act(action_hidden) * (1 + scale_mlp_act) + shift_mlp_act
        action_hidden = action_hidden + gate_mlp_act * self.ff_act(norm_act2)

        if self.context_pre_only:
            return action_hidden, None
        obs_hidden = obs_hidden + gate_msa_obs * obs_attn
        norm_obs2 = self.norm2_obs(obs_hidden) * (1 + scale_mlp_obs) + shift_mlp_obs
        obs_hidden = obs_hidden + gate_mlp_obs * self.ff_obs(norm_obs2)
        return action_hidden, obs_hidden


class ObservationProjection(nn.Module):
    """Projects VLM hidden states (2048->1536) and appends proprio token (odim->1536)."""

    def __init__(self, view_feature_dim: int, odim: int, output_dim: int):
        super().__init__()
        self.views_proj = nn.Linear(view_feature_dim, output_dim, bias=True)
        self.state_proj = nn.Linear(odim, output_dim, bias=True)
        self.obs_pos = nn.Parameter(torch.zeros(1, 1, output_dim))

    def forward(self, views: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        view_tokens = self.views_proj(views)
        state_token = self.state_proj(states.to(view_tokens.dtype)) + self.obs_pos.to(
            view_tokens.dtype
        )
        return torch.cat((view_tokens, state_token), dim=1)


class ActionProjectionIn(nn.Module):
    def __init__(self, action_chunk_size: int, action_dim: int, output_dim: int):
        super().__init__()
        self.ac_proj = nn.Sequential(
            nn.Linear(action_dim, action_dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(action_dim, output_dim, bias=True),
        )
        self.dec_pos = nn.Parameter(torch.zeros(1, action_chunk_size, output_dim))

    def forward(self, noisy_actions: torch.Tensor) -> torch.Tensor:
        return self.ac_proj(noisy_actions) + self.dec_pos.to(noisy_actions.dtype)


class ActionProjectionOut(nn.Module):
    def __init__(
        self, hidden_size: int, action_dim: int, *, final_layer_norm: bool = False
    ):
        super().__init__()
        self.final_layer_norm = final_layer_norm
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, action_dim, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        if temb.ndim == 2:
            temb = temb.unsqueeze(1)
        shift, scale = self.adaLN_modulation(temb).chunk(2, dim=-1)
        if self.final_layer_norm:
            x = self.norm_final(x) * (1 + scale) + shift
        else:
            x = x * scale + shift
        return self.linear(x)


class Psi0ActionTransformer(nn.Module):
    """6-block dual-stream flow-matching Action Transformer."""

    def __init__(self, cfg: Psi0Config):
        super().__init__()
        self.cfg = cfg
        self.time_ins_embed = TimeNetwork(cfg.time_dim, cfg.action_hidden_dim)
        self.obs_proj = ObservationProjection(
            cfg.text_hidden_size, cfg.odim, cfg.action_hidden_dim
        )
        self.action_proj_in = ActionProjectionIn(
            cfg.action_chunk_size, cfg.action_dim, cfg.action_hidden_dim
        )
        self.transformer_blocks = nn.ModuleList(
            [
                VLATransformerBlock(
                    cfg.action_hidden_dim,
                    cfg.action_num_heads,
                    cfg.action_head_dim,
                    mlp_ratio=cfg.action_mlp_ratio,
                    context_pre_only=(i == cfg.action_num_blocks - 1),
                )
                for i in range(cfg.action_num_blocks)
            ]
        )
        self.action_proj_out = ActionProjectionOut(
            cfg.action_hidden_dim,
            cfg.action_dim,
            final_layer_norm=cfg.final_layer_norm,
        )

    def forward_step(
        self,
        sample: torch.Tensor,
        condition: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        temb = self.time_ins_embed(timestep)
        x = self.action_proj_in(sample)
        o = condition
        for block in self.transformer_blocks:
            x, o = block(x, o, temb)
        return self.action_proj_out(x, temb)

    def sample(
        self,
        vlm_hidden: torch.Tensor,
        states: torch.Tensor,
        noise: torch.Tensor,
        num_steps: Optional[int] = None,
    ) -> torch.Tensor:
        steps = num_steps or self.cfg.num_inference_steps
        device = vlm_hidden.device
        sigmas = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
        timesteps = sigmas[:-1] * float(self.cfg.train_diffusion_steps)
        condition = self.obs_proj(vlm_hidden, states)
        sample = noise.to(vlm_hidden.dtype)
        for idx in range(steps):
            dt = float((sigmas[idx + 1] - sigmas[idx]).item())
            t = timesteps[idx : idx + 1]
            pred = self.forward_step(sample, condition, t)
            sample = (sample.float() + dt * pred).to(pred.dtype)
        return sample.float()


class Psi0Model(nn.Module):
    """Complete standalone Psi0 policy (Qwen3-VL-2B + 6-block Flow-Matching DiT)."""

    def __init__(self, cfg: Psi0Config):
        super().__init__()
        self.cfg = cfg
        self.vlm = Qwen3VLBackbone(cfg)
        self.action_header = Psi0ActionTransformer(cfg)

    def encode_vision(
        self, pixel_values: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return self.vlm.visual(pixel_values)

    def encode_language(
        self,
        input_ids: torch.Tensor,
        visual_idx: torch.Tensor,
        merged_vision: torch.Tensor,
        deep_features: list[torch.Tensor],
    ) -> torch.Tensor:
        return self.vlm.language_model(
            input_ids, visual_idx, merged_vision, deep_features
        )

    def sample_action_head(
        self,
        vlm_hidden: torch.Tensor,
        states: torch.Tensor,
        noise: torch.Tensor,
        num_steps: Optional[int] = None,
    ) -> torch.Tensor:
        return self.action_header.sample(vlm_hidden, states, noise, num_steps=num_steps)

    @torch.inference_mode()
    def predict_action(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        visual_idx: torch.Tensor,
        states: torch.Tensor,
        noise: torch.Tensor,
        *,
        num_steps: Optional[int] = None,
        stage_events: Optional[dict] = None,
    ) -> torch.Tensor:
        if stage_events is not None:
            stage_events["start"].record()
        merged, deep = self.encode_vision(pixel_values)
        if stage_events is not None:
            stage_events["vision_end"].record()
        vlm_hidden = self.encode_language(input_ids, visual_idx, merged, deep)
        if stage_events is not None:
            stage_events["language_end"].record()
        actions = self.sample_action_head(
            vlm_hidden, states, noise, num_steps=num_steps
        )
        if stage_events is not None:
            stage_events["end"].record()
        return actions

    def block_linear_counts(self) -> dict[str, int]:
        """Count quantized-candidate Linear layers across vision, language, and dit."""
        vision = sum(
            1 for m in self.vlm.visual.blocks.modules() if isinstance(m, nn.Linear)
        )
        language = sum(
            1
            for m in self.vlm.language_model.layers.modules()
            if isinstance(m, nn.Linear)
        )
        dit = sum(
            1
            for b in self.action_header.transformer_blocks
            for sub in (b.attn, b.ff_act, b.ff_obs)
            if sub is not None
            for m in sub.modules()
            if isinstance(m, nn.Linear)
        )
        return {
            "vision": vision,
            "language": language,
            "dit": dit,
            "total": vision + language + dit,
        }
