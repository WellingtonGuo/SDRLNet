"""Multi-scale structural control and residual-conditioned spectral fusion."""

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import FeatureStage, conv, norm, resize, zero_conv


class ResidualConsistency(nn.Module):
    def forward(self, reconstruction, lr, guidance, m2p):
        spatial = guidance - m2p(reconstruction)
        spectral = F.avg_pool2d(reconstruction, 4) - lr
        return spatial, spectral


class PyramidEncoder(nn.Module):
    def __init__(self, latent, widths, stage_args, modulate):
        super().__init__()
        self.stem = conv(latent, widths[0])
        self.levels = nn.ModuleList()
        self.downsample = nn.ModuleList()
        for i, c in enumerate(widths):
            next_width = widths[min(i + 1, len(widths) - 1)]
            self.levels.append(FeatureStage(c, c, *stage_args, modulate=modulate))
            self.downsample.append(conv(c, next_width, 2))
        self.middle = FeatureStage(widths[-1], widths[-1], *stage_args)

    def forward(self, latent, time, context, residuals=None):
        x = self.stem(latent)
        skips = []
        for stage, down in zip(self.levels, self.downsample):
            x = stage(x, time, context, residuals)
            skips.append(x)
            x = down(x)
        return self.middle(x, time, context), skips


class FusionUNet(nn.Module):
    def __init__(self, width, multipliers, latent, heads, grid, rcm, decouple):
        super().__init__()
        widths = [width * multiple for multiple in multipliers]
        args = (width * 4, latent, heads, grid)
        self.spectral = PyramidEncoder(latent, widths, args, rcm)
        self.spatial = None
        if decouple:
            self.spatial = PyramidEncoder(latent, widths, args, False)
            self.bridge = zero_conv(widths[-1])
            self.controls = nn.ModuleList(zero_conv(c) for c in widths)
        self.decoders = nn.ModuleList()
        incoming = widths[-1]
        for c in reversed(widths):
            self.decoders.append(FeatureStage(incoming + c, c, *args))
            incoming = c
        self.output = nn.Sequential(norm(incoming), nn.SiLU(), conv(incoming, latent))

    def forward(self, state, time, context, pan, residuals):
        x, skips = self.spectral(state, time, context, residuals)
        if self.spatial is not None:
            middle, hints = self.spatial(pan, time, context)
            x = x + self.bridge(middle)
        for level, decoder in enumerate(self.decoders):
            i = len(skips) - 1 - level
            up = resize(x, skips[i].shape[-2:])
            x = decoder(torch.cat((up, skips[i]), dim=1), time, context)
            if self.spatial is not None:
                x = x + self.controls[i](hints[i])
        return self.output(x)
