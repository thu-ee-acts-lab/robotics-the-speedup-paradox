"""Standalone Wan2.1 3D causal VAE encoder for zero-checkpoint synthetic benchmarks.

Matches the Wan2.1 3D VAE encoder architecture used by Cosmos-Policy
(dim=96, dim_mult=[1,2,4,4], num_res_blocks=2, z_dim=16, temporal_window=16,
temporal_compression_factor=4, spatial 8x downsampling from 224x224 to 28x28)
without requiring the external `cosmos_policy` package or pretrained weights.

Exposes the exact module/class boundaries checked by repository-owned VAE
optimizations (`optimize_vae_pointwise`, `optimize_conditioning_prefix`,
`optimize_vae_spatial_padding`) so cross-device synthetic benchmarks exercise
the real owned optimization code end-to-end.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

CACHE_T = 2


class CausalConv3d(nn.Conv3d):
    """Causal 3D convolution with explicit left temporal and symmetric spatial padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
    ):
        if isinstance(padding, int):
            pt = ph = pw = padding
        else:
            pt, ph, pw = padding
        super().__init__(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
        )
        self._padding = (pw, pw, ph, ph, 2 * pt, 0)

    def forward(self, x: torch.Tensor, cache_x: torch.Tensor | None = None):
        padding = list(self._padding)
        if cache_x is not None and padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        x = F.pad(x, padding)
        return super().forward(x)


CausalConv3d.__module__ = "cosmos_policy._src.predict2.tokenizers.wan2pt1"


class RMS_norm(nn.Module):
    """Channel-first RMS normalization matching Wan2.1 VAE."""

    def __init__(self, dim: int, *, images: bool = True, bias: bool = False):
        super().__init__()
        broadcastable_dims = (1, 1) if images else (1, 1, 1)
        shape = (dim, *broadcastable_dims)
        self.channel_first = True
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=1) * self.scale * self.gamma + self.bias


RMS_norm.__module__ = "cosmos_policy._src.predict2.tokenizers.wan2pt1"


class Resample(nn.Module):
    """Spatial 2x and optional causal temporal 2x downsampler."""

    def __init__(self, dim: int, mode: str):
        super().__init__()
        if mode not in ("downsample2d", "downsample3d"):
            raise ValueError(f"Unsupported encoder resample mode: {mode}")
        self.dim = dim
        self.mode = mode
        self.resample = nn.Sequential(
            nn.ZeroPad2d((0, 1, 0, 1)),
            nn.Conv2d(dim, dim, 3, stride=(2, 2)),
        )
        if mode == "downsample3d":
            self.time_conv = CausalConv3d(
                dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0)
            )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        b, c, t, h, w = x.size()
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.resample(x)
        x = x.view(b, t, c, x.size(2), x.size(3)).permute(0, 2, 1, 3, 4)

        if self.mode == "downsample3d":
            if feat_cache is not None and feat_idx is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x.clone()
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -1:, :, :].clone()
                    x = self.time_conv(
                        torch.cat([feat_cache[idx][:, :, -1:, :, :], x], dim=2)
                    )
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
        return x


class ResidualBlock(nn.Module):
    """Wan2.1 causal 3D residual block with paired RMS_norm + SiLU."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(0.0),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = (
            CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [
                            feat_cache[idx][:, :, -1, :, :]
                            .unsqueeze(2)
                            .to(cache_x.device),
                            cache_x,
                        ],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + h


class AttentionBlock(nn.Module):
    """Wan2.1 single-head spatial self-attention block at bottleneck resolution."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.norm = RMS_norm(dim, images=True)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        b, c, t, h, w = x.size()
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.norm(x)
        q, k, v = (
            self.to_qkv(x)
            .reshape(b * t, 1, c * 3, -1)
            .permute(0, 1, 3, 2)
            .contiguous()
            .chunk(3, dim=-1)
        )
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
        x = self.proj(x)
        x = x.view(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        return x + identity


class Encoder3d(nn.Module):
    """Wan2.1 3D causal encoder (dim=96, mult=[1,2,4,4], 2 res blocks/stage)."""

    def __init__(
        self,
        dim: int = 96,
        z_dim: int = 32,
        dim_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temperal_downsample: tuple[bool, ...] = (False, True, True),
    ):
        super().__init__()
        dims = [dim * m for m in [1, *dim_mult]]
        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)

        downsamples: list[nn.Module] = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(num_res_blocks):
                downsamples.append(ResidualBlock(in_dim, out_dim))
                in_dim = out_dim
            if i != len(dim_mult) - 1:
                mode = "downsample3d" if temperal_downsample[i] else "downsample2d"
                downsamples.append(Resample(out_dim, mode=mode))
        self.downsamples = nn.Sequential(*downsamples)

        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim),
        )
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        if feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                        cache_x,
                    ],
                    dim=2,
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        for layer in self.downsamples:
            x = layer(x, feat_cache, feat_idx)

        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [
                            feat_cache[idx][:, :, -1, :, :]
                            .unsqueeze(2)
                            .to(cache_x.device),
                            cache_x,
                        ],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


class WanVAE_(nn.Module):
    """Encoder-only Wan2.1 VAE core matching Cosmos-Policy action-inference contract."""

    def __init__(
        self,
        dim: int = 96,
        z_dim: int = 16,
        dim_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temperal_downsample: tuple[bool, ...] = (False, True, True),
        temporal_window: int = 16,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.temporal_window = temporal_window
        self.encoder = Encoder3d(
            dim=dim,
            z_dim=z_dim * 2,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            temperal_downsample=temperal_downsample,
        )
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self._enc_conv_num = sum(
            1
            for m in self.encoder.modules()
            if isinstance(m, CausalConv3d) and m.kernel_size[0] > 1
        )
        self._enc_feat_map: list | None = None
        self._enc_conv_idx: list[int] = [0]

    def clear_cache(self):
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._enc_conv_num

    def encode(
        self, x: torch.Tensor, scale: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        self.clear_cache()
        t = x.shape[2]
        chunks = [x[:, :, :1]] + [
            x[:, :, start : start + self.temporal_window]
            for start in range(1, t, self.temporal_window)
        ]
        outs = []
        for chunk in chunks:
            self._enc_conv_idx = [0]
            outs.append(
                self.encoder(
                    chunk,
                    feat_cache=self._enc_feat_map,
                    feat_idx=self._enc_conv_idx,
                )
            )
        out = torch.cat(outs, dim=2)
        mu, _ = self.conv1(out).chunk(2, dim=1)
        mu = (mu - scale[0]) * scale[1]
        self.clear_cache()
        return mu


WanVAE_.__module__ = "cosmos_policy.tokenizers.wan2pt1"


class SyntheticWanTokenizer:
    """Thin tokenizer wrapper matching Cosmos-Policy's Wan2.1 tokenizer interface."""

    keep_encoder_cache = False
    temporal_compression_factor = 4

    def __init__(self, *, device: str, dtype: torch.dtype):
        core = WanVAE_().eval().to(device=device, dtype=dtype)
        mean = torch.zeros(1, 16, 1, 1, 1, device=device, dtype=dtype)
        std = torch.ones(1, 16, 1, 1, 1, device=device, dtype=dtype)
        self._scale = (mean, 1.0 / std)
        self.model = SimpleNamespace(
            model=core,
            is_parallel=False,
            video_mean=mean,
            video_std=std,
        )

    def get_pixel_num_frames(self, num_latent_frames: int) -> int:
        return 1 + self.temporal_compression_factor * (num_latent_frames - 1)

    def encode(self, state: torch.Tensor) -> torch.Tensor:
        return self.model.model.encode(state, self._scale)
