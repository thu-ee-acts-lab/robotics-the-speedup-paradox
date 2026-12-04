"""Standalone PyTorch implementation of the piR2 (GR00T-N1.7-LIBERO) streaming VLA.

Architecture matches the official GR00T-N1.7-LIBERO Spatial streaming policy:
- VLM Backbone (Qwen3-VL / Cosmos-Reason2-2B, select_layer=16):
  - Vision Encoder: 24 ViT blocks (D=1024, H=16, head_dim=64, MLP=4096 GELU-tanh,
    2D RoPE, PatchEmbed3D, 2x2 spatial PatchMerger + 3 DeepStack mergers at [5,11,17])
    -> 2 cameras x 256x256 (512 patches -> 128 visual tokens).
  - Language Model: 16 Transformer layers (D=2048, MLP=6144 SwiGLU, GQA 16Q/8KV,
    head_dim=128, Q/K RMSNorm, M-RoPE, DeepStack visual residual injection at layers 0..2),
    default 156 tokens (128 visual + 28 text).
- Derived VL Context:
  - vlln: LayerNorm(2048)
  - vl_self_attention: 4 Transformer blocks (D=2048, H=32, head_dim=64, MLP=8192 GELU-tanh)
- Streaming Action Head (AlternateVLDiT + Multi-Embodiment Encoders/Decoder):
  - state_encoder: CategorySpecificMLP(32, 132 -> 1024 -> 1536)
  - action_encoder: MultiEmbodimentActionEncoder(32, 132 -> 1536) + position_embedding(40, 1536)
  - AlternateVLDiT: 32 blocks (D=1536, H=32, head_dim=48, MLP=6144 GELU-tanh, AdaLayerNorm):
      16 even cross-attention blocks (VL -> SA, alternating text/image masks)
      + 16 odd self-attention blocks (SA -> SA)
      + final AdaLayerNorm + proj_out_2 (1536 -> 1024)
  - action_decoder: CategorySpecificMLP(32, 1024 -> 1024 -> 132)
  - Streaming FIFO schedule: H=40, slide_steps=1, 1 DiT substep per control tick.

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
class PiR2Config:
    """Configuration for standalone piR2 (GR00T-N1.7-LIBERO) model instantiation."""

    # Vision encoder (Qwen3-VL-2B ViT, 2 cameras x 256x256)
    vision_depth: int = 24
    vision_hidden_size: int = 1024
    vision_num_heads: int = 16
    vision_intermediate_size: int = 4096
    vision_patch_size: int = 16
    vision_temporal_patch_size: int = 2
    vision_spatial_merge_size: int = 2
    vision_out_hidden_size: int = 2048
    vision_deepstack_indexes: tuple[int, ...] = (5, 11, 17)
    vision_num_cameras: int = 2
    vision_grid_hw: tuple[int, int] = (16, 16)

    # Language model (Qwen3-VL-2B Text truncated at select_layer=16)
    text_num_layers: int = 16
    text_hidden_size: int = 2048
    text_intermediate_size: int = 6144
    text_num_heads: int = 16
    text_num_kv_heads: int = 8
    text_head_dim: int = 128
    text_rms_norm_eps: float = 1e-6
    text_vocab_size: int = 151936
    text_seq_len: int = 156
    text_visual_start: int = 14

    # VL self-attention adapter (4 layers on top of vlln)
    vlsa_num_layers: int = 4
    vlsa_num_heads: int = 32
    vlsa_head_dim: int = 64

    # AlternateVLDiT action head (32 layers, 16 cross + 16 self)
    dit_num_layers: int = 32
    dit_num_heads: int = 32
    dit_head_dim: int = 48
    dit_output_dim: int = 1024
    dit_attend_text_every_n: int = 2
    action_horizon: int = 40
    max_state_dim: int = 132
    max_action_dim: int = 132
    hidden_size: int = 1024
    max_num_embodiments: int = 32
    num_timestep_buckets: int = 1000
    noise_s: float = 0.999
    slide_steps: int = 1
    num_substeps: int = 1

    @property
    def dit_inner_dim(self) -> int:
        return self.dit_num_heads * self.dit_head_dim

    @property
    def patches_per_camera(self) -> int:
        h, w = self.vision_grid_hw
        return h * w

    @property
    def num_vision_patches(self) -> int:
        return self.vision_num_cameras * self.patches_per_camera

    @property
    def num_visual_tokens(self) -> int:
        return self.num_vision_patches // (self.vision_spatial_merge_size**2)

    @classmethod
    def libero_spatial(cls) -> "PiR2Config":
        """Official GR00T-N1.7-LIBERO Spatial streaming piR2 architecture."""
        return cls()


class PiR2RMSNorm(nn.Module):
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
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class PiR2PatchEmbed(nn.Module):
    def __init__(self, cfg: PiR2Config):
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


class PiR2PatchMerger(nn.Module):
    def __init__(self, cfg: PiR2Config, *, use_postshuffle_norm: bool = False):
        super().__init__()
        self.hidden_size = cfg.vision_hidden_size * (cfg.vision_spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        norm_dim = self.hidden_size if use_postshuffle_norm else cfg.vision_hidden_size
        self.norm = nn.LayerNorm(norm_dim, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.linear_fc2 = nn.Linear(
            self.hidden_size, cfg.vision_out_hidden_size, bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(
            x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x
        ).view(-1, self.hidden_size)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class PiR2VisionAttention(nn.Module):
    def __init__(self, cfg: PiR2Config):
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
        lengths: tuple[int, ...],
    ) -> torch.Tensor:
        seq = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(seq, 3, self.num_heads, self.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        q_f, k_f = apply_rope(
            q.float(), k.float(), cos.unsqueeze(1).float(), sin.unsqueeze(1).float()
        )
        q, k = q_f.to(v.dtype), k_f.to(v.dtype)
        # Native per-camera split (eager reference)
        outs = []
        off = 0
        for length in lengths:
            qi = q[off : off + length].transpose(0, 1).unsqueeze(0)
            ki = k[off : off + length].transpose(0, 1).unsqueeze(0)
            vi = v[off : off + length].transpose(0, 1).unsqueeze(0)
            yi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=False)
            outs.append(yi.squeeze(0).transpose(0, 1).reshape(length, self.dim))
            off += length
        return self.proj(torch.cat(outs, dim=0))


class PiR2VisionMLP(nn.Module):
    def __init__(self, cfg: PiR2Config):
        super().__init__()
        self.linear_fc1 = nn.Linear(
            cfg.vision_hidden_size, cfg.vision_intermediate_size, bias=True
        )
        self.linear_fc2 = nn.Linear(
            cfg.vision_intermediate_size, cfg.vision_hidden_size, bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(F.gelu(self.linear_fc1(x), approximate="tanh"))


class PiR2VisionBlock(nn.Module):
    def __init__(self, cfg: PiR2Config):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.vision_hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(cfg.vision_hidden_size, eps=1e-6)
        self.attn = PiR2VisionAttention(cfg)
        self.mlp = PiR2VisionMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        lengths: tuple[int, ...],
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), position_embeddings, lengths)
        x = x + self.mlp(self.norm2(x))
        return x


class PiR2VisionEncoder(nn.Module):
    def __init__(self, cfg: PiR2Config):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PiR2PatchEmbed(cfg)
        self.pos_embed = nn.Parameter(
            torch.zeros(cfg.num_vision_patches, cfg.vision_hidden_size)
        )
        self.blocks = nn.ModuleList(
            [PiR2VisionBlock(cfg) for _ in range(cfg.vision_depth)]
        )
        self.merger = PiR2PatchMerger(cfg, use_postshuffle_norm=False)
        self.deepstack_visual_indexes = list(cfg.vision_deepstack_indexes)
        self.deepstack_merger_list = nn.ModuleList(
            [
                PiR2PatchMerger(cfg, use_postshuffle_norm=True)
                for _ in self.deepstack_visual_indexes
            ]
        )
        head_dim = cfg.vision_hidden_size // cfg.vision_num_heads
        cos, sin = self._build_2d_rope(cfg.num_vision_patches, head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @staticmethod
    def _build_2d_rope(
        seq_len: int, head_dim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        half = head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, 2).float() / half))
        pos = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs, freqs, freqs), dim=-1)[..., :head_dim]
        return emb.cos(), emb.sin()

    def forward(
        self, pixel_values: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.patch_embed(pixel_values) + self.pos_embed.to(dtype=pixel_values.dtype)
        v_cos = self.rope_cos.to(device=x.device, dtype=x.dtype)
        v_sin = self.rope_sin.to(device=x.device, dtype=x.dtype)
        lengths = (self.cfg.patches_per_camera,) * self.cfg.vision_num_cameras
        deepstack: list[torch.Tensor] = []
        ds_map = {idx: k for k, idx in enumerate(self.deepstack_visual_indexes)}
        for i, blk in enumerate(self.blocks):
            x = blk(x, (v_cos, v_sin), lengths)
            if i in ds_map:
                deepstack.append(self.deepstack_merger_list[ds_map[i]](x))
        return self.merger(x), deepstack


class PiR2TextAttention(nn.Module):
    def __init__(self, cfg: PiR2Config):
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
        self.q_norm = PiR2RMSNorm(self.head_dim, eps=cfg.text_rms_norm_eps)
        self.k_norm = PiR2RMSNorm(self.head_dim, eps=cfg.text_rms_norm_eps)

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
        # Eager reference repeats KV heads explicitly
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).reshape(bsz, seq, -1))


class PiR2TextMLP(nn.Module):
    def __init__(self, cfg: PiR2Config):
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


class PiR2TextLayer(nn.Module):
    def __init__(self, cfg: PiR2Config):
        super().__init__()
        self.input_layernorm = PiR2RMSNorm(
            cfg.text_hidden_size, eps=cfg.text_rms_norm_eps
        )
        self.self_attn = PiR2TextAttention(cfg)
        self.post_attention_layernorm = PiR2RMSNorm(
            cfg.text_hidden_size, eps=cfg.text_rms_norm_eps
        )
        self.mlp = PiR2TextMLP(cfg)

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


class PiR2LanguageModel(nn.Module):
    def __init__(self, cfg: PiR2Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.text_vocab_size, cfg.text_hidden_size)
        self.layers = nn.ModuleList(
            [PiR2TextLayer(cfg) for _ in range(cfg.text_num_layers)]
        )
        cos, sin = self._build_text_rope(cfg.text_seq_len, cfg.text_head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @staticmethod
    def _build_text_rope(
        seq_len: int, head_dim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (
            1000000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )
        pos = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)

    def forward(
        self,
        input_ids: torch.Tensor,
        image_embeds: torch.Tensor,
        visual_idx: torch.Tensor,
        deepstack: list[torch.Tensor],
    ) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        h = h.index_copy(1, visual_idx, image_embeds.to(h.dtype).unsqueeze(0))
        l_cos = self.rope_cos[:, : h.shape[1]].to(device=h.device, dtype=h.dtype)
        l_sin = self.rope_sin[:, : h.shape[1]].to(device=h.device, dtype=h.dtype)
        for j, layer in enumerate(self.layers):
            h = layer(h, (l_cos, l_sin))
            if j < len(deepstack):
                h = h.index_copy(
                    1,
                    visual_idx,
                    h.index_select(1, visual_idx)
                    + deepstack[j].to(h.dtype).unsqueeze(0),
                )
        return h


class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories: int, input_dim: int, output_dim: int):
        super().__init__()
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, output_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, output_dim))

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.W[cat_ids]) + self.b[cat_ids].unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(
        self, num_categories: int, input_dim: int, hidden_dim: int, output_dim: int
    ):
        super().__init__()
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.relu(self.layer1(x, cat_ids)), cat_ids)


class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim: int, hidden_size: int, num_embodiments: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)

    def forward(
        self, actions: torch.Tensor, timesteps: torch.Tensor, cat_ids: torch.Tensor
    ) -> torch.Tensor:
        a_emb = self.W1(actions, cat_ids)
        half = self.hidden_size // 2
        exp = -torch.arange(half, dtype=torch.float32, device=actions.device) * (
            math.log(10000.0) / half
        )
        freqs = timesteps.float().unsqueeze(-1) * exp.exp()
        tau_emb = torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1).to(
            dtype=a_emb.dtype
        )
        x = F.silu(self.W2(torch.cat([a_emb, tau_emb], dim=-1), cat_ids))
        return self.W3(x, cat_ids)


class VLSelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int):
        super().__init__()
        self.heads = num_heads
        self.head_dim = head_dim
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.to_q = nn.Linear(dim, num_heads * head_dim, bias=True)
        self.to_k = nn.Linear(dim, num_heads * head_dim, bias=True)
        self.to_v = nn.Linear(dim, num_heads * head_dim, bias=True)
        self.to_out = nn.Linear(num_heads * head_dim, dim, bias=True)
        self.norm3 = nn.LayerNorm(dim, eps=1e-5)
        self.ff_in = nn.Linear(dim, dim * 4, bias=True)
        self.ff_out = nn.Linear(dim * 4, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        h = self.norm1(x)
        q = self.to_q(h).view(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
        k = self.to_k(h).view(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
        v = self.to_v(h).view(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.to_out(y.transpose(1, 2).reshape(bsz, seq, dim))
        x = x + self.ff_out(F.gelu(self.ff_in(self.norm3(x)), approximate="tanh"))
        return x


class AlternateVLDiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        cross_dim: int,
        num_heads: int,
        head_dim: int,
        is_cross: bool,
    ):
        super().__init__()
        self.is_cross = is_cross
        self.heads = num_heads
        self.head_dim = head_dim
        self.norm1_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm1_linear = nn.Linear(dim, dim * 2, bias=True)
        kv_in = cross_dim if is_cross else dim
        self.to_q = nn.Linear(dim, num_heads * head_dim, bias=True)
        self.to_k = nn.Linear(kv_in, num_heads * head_dim, bias=True)
        self.to_v = nn.Linear(kv_in, num_heads * head_dim, bias=True)
        self.to_out = nn.Linear(num_heads * head_dim, dim, bias=True)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff_in = nn.Linear(dim, dim * 4, bias=True)
        self.ff_out = nn.Linear(dim * 4, dim, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        activated_temb: torch.Tensor,
        vl_proc: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, t_len, dim = x.shape
        scale, shift = self.norm1_linear(activated_temb).chunk(2, dim=-1)
        normed = self.norm1_norm(x) * (1.0 + scale) + shift
        q = (
            self.to_q(normed)
            .view(bsz, t_len, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        kv_src = vl_proc if self.is_cross else normed
        s_len = kv_src.shape[1]
        k = (
            self.to_k(kv_src)
            .view(bsz, s_len, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.to_v(kv_src)
            .view(bsz, s_len, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=False
        )
        x = x + self.to_out(y.transpose(1, 2).reshape(bsz, t_len, dim))
        x = x + self.ff_out(F.gelu(self.ff_in(self.norm3(x)), approximate="tanh"))
        return x


class TimestepEncoder(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.linear_1 = nn.Linear(256, embedding_dim, bias=True)
        self.linear_2 = nn.Linear(embedding_dim, embedding_dim, bias=True)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = 128
        exp = (
            -math.log(10000.0)
            * torch.arange(half, dtype=torch.float32, device=timesteps.device)
            / half
        )
        args = timesteps.float().unsqueeze(-1) * exp.exp()
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(
            dtype=self.linear_1.weight.dtype
        )
        return self.linear_2(F.silu(self.linear_1(emb)))


class AlternateVLDiT(nn.Module):
    def __init__(self, cfg: PiR2Config):
        super().__init__()
        dim = cfg.dit_inner_dim
        self.attend_text_every_n = cfg.dit_attend_text_every_n
        self.timestep_encoder = TimestepEncoder(dim)
        self.transformer_blocks = nn.ModuleList(
            [
                AlternateVLDiTBlock(
                    dim=dim,
                    cross_dim=cfg.text_hidden_size,
                    num_heads=cfg.dit_num_heads,
                    head_dim=cfg.dit_head_dim,
                    is_cross=(idx % 2 == 0),
                )
                for idx in range(cfg.dit_num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(dim, dim * 2, bias=True)
        self.proj_out_2 = nn.Linear(dim, cfg.dit_output_dim, bias=True)

    def forward(
        self,
        sa_embs: torch.Tensor,
        dit_t: torch.Tensor,
        vl_proc: torch.Tensor,
        im_mask: torch.Tensor,
        nm_mask: torch.Tensor,
    ) -> torch.Tensor:
        activated = F.silu(self.timestep_encoder(dit_t))
        x = sa_embs
        for idx, blk in enumerate(self.transformer_blocks):
            if blk.is_cross:
                mask = nm_mask if idx % (2 * self.attend_text_every_n) == 0 else im_mask
                x = blk(x, activated, vl_proc=vl_proc, attn_mask=mask)
            else:
                x = blk(x, activated)
        shift_out, scale_out = self.proj_out_1(activated).chunk(2, dim=-1)
        x = self.norm_out(x) * (1.0 + scale_out) + shift_out
        return self.proj_out_2(x)


class PiR2Model(nn.Module):
    """Standalone GR00T-N1.7-LIBERO piR2 streaming policy (zero external deps)."""

    def __init__(self, cfg: PiR2Config):
        super().__init__()
        self.cfg = cfg
        self.visual = PiR2VisionEncoder(cfg)
        self.language_model = PiR2LanguageModel(cfg)
        self.vlln = nn.LayerNorm(cfg.text_hidden_size, eps=1e-5)
        self.vl_self_attention = nn.ModuleList(
            [
                VLSelfAttentionBlock(
                    cfg.text_hidden_size, cfg.vlsa_num_heads, cfg.vlsa_head_dim
                )
                for _ in range(cfg.vlsa_num_layers)
            ]
        )
        self.state_encoder = CategorySpecificMLP(
            cfg.max_num_embodiments,
            cfg.max_state_dim,
            cfg.hidden_size,
            cfg.dit_inner_dim,
        )
        self.action_encoder = MultiEmbodimentActionEncoder(
            cfg.max_action_dim, cfg.dit_inner_dim, cfg.max_num_embodiments
        )
        self.position_embedding = nn.Embedding(cfg.action_horizon, cfg.dit_inner_dim)
        self.dit = AlternateVLDiT(cfg)
        self.action_decoder = CategorySpecificMLP(
            cfg.max_num_embodiments,
            cfg.dit_output_dim,
            cfg.hidden_size,
            cfg.max_action_dim,
        )

    def block_linear_counts(self) -> dict[str, int]:
        vis = len(self.visual.blocks) * 4
        lang = len(self.language_model.layers) * 7
        vlsa = len(self.vl_self_attention) * 6
        dit = len(self.dit.transformer_blocks) * 7 + 2
        return {
            "vision": vis,
            "language": lang,
            "vl_self_attention": vlsa,
            "dit": dit,
            "total": vis + lang + vlsa + dit,
        }

    def encode_vlm(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        visual_idx: torch.Tensor,
        *,
        stage_events: Optional[dict] = None,
    ) -> torch.Tensor:
        if stage_events is not None:
            stage_events["start"].record()
        image_embeds, deepstack = self.visual(pixel_values)
        if stage_events is not None:
            stage_events["vision_end"].record()
        vl_raw = self.language_model(input_ids, image_embeds, visual_idx, deepstack)
        if stage_events is not None:
            stage_events["language_end"].record()
        return vl_raw

    def compute_derived_vl(
        self, vl_raw: torch.Tensor, image_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.vlln(vl_raw)
        for blk in self.vl_self_attention:
            x = blk(x)
        bsz, seq, _ = x.shape
        heads = self.cfg.dit_num_heads
        neg_inf = float("-inf")
        im_mask = (
            torch.where(image_mask, 0.0, neg_inf)
            .to(x.dtype)[:, None, None, :]
            .expand(bsz, heads, 1, seq)
            .contiguous()
        )
        nm_mask = (
            torch.where(~image_mask, 0.0, neg_inf)
            .to(x.dtype)[:, None, None, :]
            .expand(bsz, heads, 1, seq)
            .contiguous()
        )
        return x, im_mask, nm_mask

    def step_streaming_dit(
        self,
        vl_raw: torch.Tensor,
        image_mask: torch.Tensor,
        state: torch.Tensor,
        embodiment_id: torch.Tensor,
        stream_buf: torch.Tensor,
        stream_buf_t: torch.Tensor,
        new_noise: torch.Tensor,
        *,
        stage_events: Optional[dict] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        bsz = state.shape[0]
        dev = state.device
        dtype = stream_buf.dtype
        t_len = cfg.action_horizon
        s = cfg.slide_steps
        vl_proc, im_mask, nm_mask = self.compute_derived_vl(vl_raw, image_mask)

        # Streaming target_per_p schedule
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

        dt_per_pos = (target_per_p - stream_buf_t).clamp(min=0)
        t_disc = (
            (stream_buf_t / cfg.noise_s * cfg.num_timestep_buckets)
            .long()
            .clamp(0, cfg.num_timestep_buckets - 1)
        )
        state_features = self.state_encoder(state.view(bsz, 1, -1), embodiment_id)
        action_features = self.action_encoder(stream_buf, t_disc, embodiment_id)
        pos_embs = self.position_embedding(
            torch.arange(t_len, dtype=torch.long, device=dev)
        ).unsqueeze(0)
        action_features = action_features + pos_embs
        sa_embs = torch.cat((state_features, action_features), dim=1)
        dit_t = torch.cat(
            [torch.zeros((bsz, 1), dtype=t_disc.dtype, device=dev), t_disc], dim=1
        )
        model_out = self.dit(sa_embs, dit_t, vl_proc, im_mask, nm_mask)
        pred = self.action_decoder(model_out, embodiment_id)
        velocity = pred[:, -t_len:]
        step = dt_per_pos.to(velocity.dtype)
        next_buf = stream_buf + step.unsqueeze(-1) * velocity
        next_buf_t = stream_buf_t + step
        shifted_buf = torch.cat([next_buf[:, s:], new_noise], dim=1)
        shifted_buf_t = torch.cat(
            [
                next_buf_t[:, s:],
                torch.zeros((bsz, s), device=dev, dtype=stream_buf_t.dtype),
            ],
            dim=1,
        )
        if stage_events is not None:
            stage_events["end"].record()
        return next_buf, shifted_buf, shifted_buf_t

    def predict_action(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        visual_idx: torch.Tensor,
        image_mask: torch.Tensor,
        state: torch.Tensor,
        embodiment_id: torch.Tensor,
        stream_buf: torch.Tensor,
        stream_buf_t: torch.Tensor,
        new_noise: torch.Tensor,
        *,
        cached_vl_raw: Optional[torch.Tensor] = None,
        stage_events: Optional[dict] = None,
    ) -> torch.Tensor:
        if cached_vl_raw is None:
            vl_raw = self.encode_vlm(
                pixel_values, input_ids, visual_idx, stage_events=stage_events
            )
        else:
            if stage_events is not None:
                stage_events["start"].record()
                stage_events["vision_end"].record()
                stage_events["language_end"].record()
            vl_raw = cached_vl_raw
        action_pred, _shifted, _shifted_t = self.step_streaming_dit(
            vl_raw,
            image_mask,
            state,
            embodiment_id,
            stream_buf,
            stream_buf_t,
            new_noise,
            stage_events=stage_events,
        )
        return action_pred
