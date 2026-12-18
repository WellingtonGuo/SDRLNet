"""MSI aggregation, regional noise estimation and pseudo-PAN SR."""

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import ResBlock, conv, resize
from .vae import ImageVAE


class M2P(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(4))
        self.residual = nn.Sequential(
            conv(4, width),
            nn.SiLU(),
            ResBlock(width, width),
            ResBlock(width, width),
            conv(width, 1),
        )

    def forward(self, msi):
        weights = self.logits.softmax(0).view(1, 4, 1, 1)
        base = (msi * weights).sum(dim=1, keepdim=True)
        return base + self.residual(msi)


class RegionalComplexity(nn.Module):
    """Min-max normalization is independent for every image and descriptor."""

    def __init__(self, bins=16, window=7):
        super().__init__()
        if bins < 2 or window < 1 or window % 2 == 0:
            raise ValueError("Use at least two bins and an odd positive window")
        self.bins = bins
        self.window = window
        kernel = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        self.register_buffer("sobel", torch.stack((kernel, kernel.T))[:, None])

    @staticmethod
    def normalize(x):
        low = x.amin((-2, -1), keepdim=True)
        high = x.amax((-2, -1), keepdim=True)
        return (x - low) / (high - low).clamp_min(1e-6)

    def entropy(self, x):
        labels = (x.clamp(0, 1) * (self.bins - 1)).round()
        entropy = torch.zeros_like(x)
        # Accumulate bins in chunks to avoid a dense full-image histogram.
        for indices in torch.arange(self.bins, device=x.device).split(8):
            indicator = (labels == indices[None, :, None, None]).float()
            prob = F.avg_pool2d(
                indicator, self.window, 1, self.window // 2, count_include_pad=False
            )
            entropy -= (prob * prob.clamp_min(1e-8).log2()).sum(1, keepdim=True)
        return entropy

    @torch.no_grad()
    def forward(self, pan, size):
        padded = F.pad(pan.float(), (1, 1, 1, 1), mode="replicate")
        gradient = F.conv2d(padded, self.sobel).norm(dim=1, keepdim=True)
        complexity = (self.normalize(gradient) + self.normalize(self.entropy(pan.float()))) / 2
        return F.adaptive_avg_pool2d(complexity, size)


class PANDenoiser(nn.Module):
    """Time-conditioned U-Net for the initial latent PAN perturbation."""

    def __init__(self, latent, w, time_dim):
        super().__init__()
        self.inward = nn.ModuleList()
        self.down = nn.ModuleList()
        self.outward = nn.ModuleList()
        self.stem = conv(latent, w)
        for c in (w, 2 * w):
            self.inward.append(ResBlock(c, c, time_dim))
            self.down.append(conv(c, 2 * c, 2))
        self.middle = ResBlock(4 * w, 4 * w, time_dim)
        for c in (2 * w, w):
            self.outward.append(ResBlock(3 * c, c, time_dim))
        self.prediction = conv(w, latent)

    def forward(self, z, time):
        x = self.stem(z)
        skips = []
        for encoder, down in zip(self.inward, self.down):
            x = encoder(x, time)
            skips.append(x)
            x = down(x)
        x = self.middle(x, time)
        for decoder, skip in zip(self.outward, reversed(skips)):
            x = resize(x, skip.shape[-2:])
            x = decoder(torch.cat((skip, x), dim=1), time)
        return z + self.prediction(x)


class SpatialSRBlock(nn.Module):
    def __init__(self, width, latent, rce, bins, window, noise):
        super().__init__()
        self.codec = ImageVAE(1, width // 2, latent)
        self.rce = RegionalComplexity(bins, window) if rce else None
        self.denoiser = PANDenoiser(latent, width, width * 4)
        self.noise = noise

    def forward(self, base, time, vae_noise, initial_noise):
        posterior = self.codec.encode(base)
        intensity = self.rce(base, posterior.mean.shape[-2:]) if self.rce is not None else 1.0
        latent = posterior.sample(intensity * vae_noise)
        noisy = latent + self.noise * intensity * initial_noise
        latent = self.denoiser(noisy, time)
        return self.codec.decode(latent, base), posterior.kl()
