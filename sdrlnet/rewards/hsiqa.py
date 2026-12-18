"""Four-band adaptation of Yang et al., Remote Sensing 9 (2017), 305.

Estimate spatial and spectral statistics per non-overlapping block.
Fit a pristine PCA/MVG model once, then average local Mahalanobis distances.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def log_gabor_bank(size, scales, orientations):
    axis = torch.fft.fftfreq(size)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    radius = torch.hypot(x, y).clamp_min(1e-6)
    theta = torch.atan2(y, x)
    bank = []
    for level in range(scales):
        center = 1 / (3 * 2**level)
        radial = torch.exp(-0.5 * (torch.log(radius / center) / math.log(0.55)).square())
        radial[0, 0] = 0
        for index in range(orientations):
            offset = theta - index * math.pi / orientations
            angle = offset.cos().abs().clamp(0, 1).acos()
            spread = math.pi / (1.5 * orientations)
            bank.append(radial * torch.exp(-0.5 * (angle / spread).square()))
    return torch.stack(bank)


class BlockDescriptors(nn.Module):
    def __init__(self, block=64, scales=3, orientations=4, bands=(0, 1, 2, 3)):
        super().__init__()
        if block < 8 or not bands or min(bands) < 0 or max(bands) >= 4:
            raise ValueError("Invalid spatial descriptor configuration")
        self.block = block
        self.bands = list(bands)
        self.register_buffer("filters", log_gabor_bank(block, scales, orientations))
        coordinates = torch.arange(-3, 4) / (7 / 6)
        kernel = torch.softmax(-0.5 * coordinates.square(), dim=0)
        self.register_buffer("kernel", torch.outer(kernel, kernel)[None, None])
        shapes = torch.linspace(0.2, 10, 2048)
        ratio = (
            2 * torch.lgamma(2 / shapes) - torch.lgamma(1 / shapes) - torch.lgamma(3 / shapes)
        ).exp()
        self.register_buffer("shapes", shapes)
        self.register_buffer("ratios", ratio)
        # For a Weibull law E[X]^2/E[X^2] increases monotonically with k.
        self.register_buffer(
            "weibull", (2 * torch.lgamma(1 + 1 / shapes) - torch.lgamma(1 + 2 / shapes)).exp()
        )

    def fit_distribution(self, x, magnitude=False):
        x = x.flatten(2)
        first = x.abs().mean(-1)
        second = x.square().mean(-1).clamp_min(1e-12)
        ratio = (first.square() / second).contiguous()
        lookup = self.weibull if magnitude else self.ratios
        index = torch.searchsorted(lookup, ratio).clamp_max(len(lookup) - 1)
        shape = self.shapes[index]
        if magnitude:
            scale = first / torch.lgamma(1 + 1 / shape).exp()
        else:
            scale = (
                second.sqrt() * (0.5 * (torch.lgamma(1 / shape) - torch.lgamma(3 / shape))).exp()
            )
        return torch.cat((shape, scale), dim=1)

    @staticmethod
    def spectral_normalization(x):
        def average(t):
            padded = F.pad(t.unsqueeze(1), (0, 0, 0, 0, 1, 1), mode="replicate")
            return F.avg_pool3d(padded, (3, 1, 1), stride=1).squeeze(1)

        mean = average(x)
        std = (average(x.square()) - mean.square()).clamp_min(0).sqrt()
        return (x - mean) / (std + 1 / 255)

    def spatial_normalization(self, pan):
        def smooth(x):
            return F.conv2d(F.pad(x, (3,) * 4, mode="reflect"), self.kernel)

        mean = smooth(pan)
        std = (smooth(pan.square()) - mean.square()).clamp_min(0).sqrt()
        return (pan - mean) / (std + 1 / 255)

    def describe(self, x):
        spectral = self.spectral_normalization(x).flatten(1).unsqueeze(1)
        pan = x[:, self.bands].mean(1, keepdim=True)
        normalized = self.spatial_normalization(pan)
        response = torch.fft.ifft2(torch.fft.fft2(pan) * self.filters).real
        dy, dx = torch.gradient(response, dim=(-2, -1))
        return torch.cat(
            (
                self.fit_distribution(spectral),
                self.fit_distribution(normalized),
                self.fit_distribution(response),
                self.fit_distribution(dx),
                self.fit_distribution(dy),
                self.fit_distribution(torch.hypot(dx, dy), magnitude=True),
            ),
            dim=1,
        )

    def forward(self, x):
        b, c, h, w = x.shape
        if c != 4:
            raise ValueError("Expected RGB-NIR blocks")
        n = self.block
        x = F.pad(x.float(), (0, -w % n, 0, -h % n), mode="replicate")
        patches = x.unfold(2, n, n).unfold(3, n, n)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, c, n, n)
        descriptors = torch.cat([self.describe(part) for part in patches.split(32)])
        return descriptors.reshape(b, -1, descriptors.shape[-1])


class PristineStatistics:
    """Streaming first and second moments in float64, independent of corpus size."""

    def __init__(self):
        self.count = 0
        self.total = None
        self.product = None

    def add(self, descriptors):
        samples = descriptors.flatten(0, 1).double().cpu()
        if not torch.isfinite(samples).all():
            raise ValueError("Nonfinite training descriptors")
        if self.count == 0:
            self.total = samples.sum(0)
            self.product = samples.T @ samples
        else:
            self.total += samples.sum(0)
            self.product += samples.T @ samples
        self.count += len(samples)

    def fit(self, dimensions):
        if self.count <= dimensions or dimensions < 1:
            raise ValueError("Use more training blocks than PCA dimensions")
        mean = self.total / self.count
        covariance = (self.product - self.count * torch.outer(mean, mean)) / (self.count - 1)
        if dimensions > len(mean):
            raise ValueError("PCA dimensions exceed descriptor size")
        eigenvalues, vectors = torch.linalg.eigh(covariance)
        projection = vectors[:, -dimensions:]
        return {
            "center": mean,
            "projection": projection,
            "covariance": eigenvalues[-dimensions:].clamp_min(0).diag(),
            "block_count": self.count,
        }


class NRHSIQA(nn.Module):
    def __init__(self, path, ridge=1e-6):
        super().__init__()
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.extract = BlockDescriptors(**state["descriptor"])
        self.ridge = ridge
        for name in ("center", "projection", "covariance"):
            self.register_buffer(name, state[name].double())

    def forward(self, image):
        samples = (self.extract(image).double() - self.center) @ self.projection
        centered = samples - samples.mean(1, keepdim=True)
        covariance = centered.transpose(1, 2) @ centered / max(1, samples.size(1) - 1)
        average = (self.covariance + covariance) * 0.5
        regularized = average + self.ridge * torch.eye(
            average.size(-1), dtype=average.dtype, device=average.device
        )
        solution = torch.linalg.solve(regularized, samples.transpose(1, 2))
        quadratic = (samples * solution.transpose(1, 2)).sum(-1)
        return quadratic.clamp_min(0).sqrt().mean(1).float()
