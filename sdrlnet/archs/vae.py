"""Fourfold latent compression for PAN and RGB-NIR images."""

from dataclasses import dataclass

from torch import Tensor, nn

from .blocks import ResBlock, conv, norm


@dataclass
class Posterior:
    mean: Tensor
    log_variance: Tensor

    def sample(self, noise):
        return self.mean + noise * (0.5 * self.log_variance).exp()

    def kl(self):
        return 0.5 * (self.mean.square() + self.log_variance.exp() - 1 - self.log_variance).mean()


class ImageVAE(nn.Module):
    """Separate instances adapt the input and output layers to each modality."""

    def __init__(self, bands, width, latent):
        super().__init__()
        w = width
        self.encoder = nn.Sequential(
            conv(bands, w),
            ResBlock(w, w),
            conv(w, 2 * w, 2),
            ResBlock(2 * w, 2 * w),
            conv(2 * w, 2 * w, 2),
            ResBlock(2 * w, 2 * w),
            norm(2 * w),
            nn.SiLU(),
            conv(2 * w, 2 * latent),
        )
        self.decoder = nn.Sequential(
            conv(latent, 2 * w),
            ResBlock(2 * w, 2 * w),
            conv(2 * w, 8 * w),
            nn.PixelShuffle(2),
            ResBlock(2 * w, w),
            conv(w, 4 * w),
            nn.PixelShuffle(2),
            ResBlock(w, w),
            norm(w),
            nn.SiLU(),
            conv(w, bands),
        )

    def encode(self, image):
        mean, logvar = self.encoder(2 * image - 1).chunk(2, dim=1)
        return Posterior(mean, logvar.clamp(-12, 4))

    def decode(self, latent, base):
        correction = self.decoder(latent)
        return base + correction[..., : base.shape[-2], : base.shape[-1]]
