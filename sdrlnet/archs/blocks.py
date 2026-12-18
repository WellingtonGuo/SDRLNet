"""Shared building blocks of the spatial and spectral diffusion branches."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def conv(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride, 1)


def norm(channels):
    groups = math.gcd(channels, 8)
    if channels == groups:
        groups = max(1, groups // 2)
    return nn.GroupNorm(groups, channels, eps=1e-6)


def zero_conv(channels):
    layer = nn.Conv2d(channels, channels, 1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        frequencies = torch.linspace(0, -math.log(10000), width // 2).exp()
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * 4), nn.SiLU(), nn.Linear(width * 4, width * 4)
        )

    def forward(self, step):
        angles = self.frequencies[None] * step
        return self.mlp(torch.cat((angles.sin(), angles.cos()), dim=-1))


class ResBlock(nn.Module):
    """Pre-normalized residual block with optional time conditioning."""

    def __init__(self, cin, cout, time_dim=None):
        super().__init__()
        self.first = nn.Sequential(norm(cin), nn.SiLU(), conv(cin, cout))
        self.embedding = nn.Linear(time_dim, cout) if time_dim else None
        self.second = nn.Sequential(norm(cout), nn.SiLU(), conv(cout, cout))
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)

    def forward(self, x, time=None):
        hidden = self.first(x)
        if self.embedding is not None:
            hidden = hidden + self.embedding(time)[:, :, None, None]
        return self.skip(x) + self.second(hidden)


class CrossAttention(nn.Module):
    """Full-resolution query tokens attend to pooled conditioning tokens."""

    def __init__(self, channels, context_dim, heads, grid):
        super().__init__()
        self.heads = heads
        self.grid = grid
        self.query = nn.Sequential(norm(channels), nn.Conv2d(channels, channels, 1))
        self.kv = nn.Conv2d(context_dim, channels * 2, 1)
        self.out = nn.Conv2d(channels, channels, 1)

    def tokens(self, x):
        b, c, h, w = x.shape
        return x.reshape(b, self.heads, c // self.heads, h * w).transpose(2, 3)

    def forward(self, x, context):
        grid = tuple(min(s, self.grid) for s in context.shape[-2:])
        memory = F.adaptive_avg_pool2d(context, grid)
        key, value = self.kv(memory).chunk(2, dim=1)
        attended = F.scaled_dot_product_attention(
            self.tokens(self.query(x)), self.tokens(key), self.tokens(value)
        )
        return x + self.out(attended.transpose(2, 3).reshape_as(x))


class ResidualModulationAdapter(nn.Module):
    """Spatial correction followed by spectral channel recalibration."""

    def __init__(self, c):
        super().__init__()
        self.spatial_projection = conv(1, c)
        self.spectral_projection = conv(4, c)
        self.correction = nn.Sequential(
            conv(2 * c, c), norm(c), nn.SiLU(), conv(c, c), norm(c), nn.SiLU()
        )
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * c, c // 4, 1),
            nn.SiLU(),
            nn.Conv2d(c // 4, c, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, residuals):
        spatial, spectral = residuals
        size = x.shape[-2:]
        detail = self.spatial_projection(resize(spatial, size))
        corrected = x + self.correction(torch.cat((x, detail), dim=1))
        bands = self.spectral_projection(resize(spectral, size))
        weights = self.channel_attention(torch.cat((corrected, bands), dim=1))
        return corrected * (1 + weights)


class FeatureStage(nn.Module):
    def __init__(self, cin, cout, time_dim, context_dim, heads, grid, modulate=False):
        super().__init__()
        self.first = ResBlock(cin, cout, time_dim)
        self.second = ResBlock(cout, cout, time_dim)
        self.adapter = ResidualModulationAdapter(cout) if modulate else None
        self.attention = CrossAttention(cout, context_dim, heads, grid)

    def forward(self, x, time, context, residuals=None):
        x = self.second(self.first(x, time), time)
        if self.adapter is not None and residuals is not None:
            x = self.adapter(x, residuals)
        return self.attention(x, context)
