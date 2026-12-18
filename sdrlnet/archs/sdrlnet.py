"""SDRLNet and the common interface for sampling and policy replay."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from sdrlnet.diffusion.schedule import NoiseSchedule

from .blocks import TimeEmbedding
from .fusion import FusionUNet, ResidualConsistency
from .spatial import M2P, SpatialSRBlock
from .vae import ImageVAE


@dataclass
class Condition:
    base: torch.Tensor
    pan: torch.Tensor
    spatial: torch.Tensor
    spectral: torch.Tensor
    kl: torch.Tensor


@dataclass
class Step:
    index: int
    state: torch.Tensor
    action: torch.Tensor
    old_mean: torch.Tensor


@dataclass
class Reconstruction:
    sr: torch.Tensor
    pan: torch.Tensor
    kl: torch.Tensor
    noise: tuple
    trajectory: list


class SDRLNet(nn.Module):
    """The same weights define the reference, sampling and trainable policies."""

    def __init__(
        self,
        width=32,
        latent=8,
        multipliers=(1, 2, 4, 4),
        heads=4,
        grid=8,
        steps=20,
        noise=0.2,
        sigma=0.015,
        schedule="cosine",
        scale=4,
        rce=True,
        rcm=True,
        decouple=True,
        bins=16,
        window=7,
        gradient_checkpointing=True,
        pan_mode="learned",
        srb=True,
    ):
        super().__init__()
        if scale != 4 or width < 8 or width % 4 or not multipliers:
            raise ValueError("Require 4x SR, width divisible by four and >= 8")
        if heads < 1 or any(width * m % heads or m < 1 for m in multipliers):
            raise ValueError("Invalid channel multipliers or attention heads")
        if pan_mode not in ("learned", "mean", "rgb"):
            raise ValueError(pan_mode)
        self.steps = steps
        self.scale = scale
        self.latent = latent
        self.pan_mode = pan_mode
        self.decouple = decouple
        self.gradient_checkpointing = gradient_checkpointing
        self.schedule = NoiseSchedule(steps, noise, sigma, schedule)
        self.m2p = M2P(width).requires_grad_(False)
        self.time = TimeEmbedding(width)
        self.msi = ImageVAE(4, width // 2, latent)
        self.srb = (
            SpatialSRBlock(width, latent, rce, bins, window, noise) if decouple and srb else None
        )
        if decouple and not srb:
            self.pan_encoder = ImageVAE(1, width // 2, latent).encoder
        self.rcm = ResidualConsistency() if rcm else None
        self.unet = FusionUNet(width, multipliers, latent, heads, grid, rcm, decouple)

    def pseudo_pan(self, image):
        if self.pan_mode == "mean":
            return image.mean(1, keepdim=True)
        if self.pan_mode == "rgb":
            return image[:, :3].mean(1, keepdim=True)
        return self.m2p(image)

    def make_noise(self, lr, sample):
        shape = (lr.size(0), self.latent, *lr.shape[-2:])
        fn = torch.randn if sample else torch.zeros
        return tuple(fn(shape, device=lr.device, dtype=lr.dtype) for _ in range(4))

    def condition(self, lr, noise):
        def up(image):
            return F.interpolate(image, scale_factor=4, mode="bicubic", align_corners=False)

        base = up(lr)
        pan = up(self.pseudo_pan(lr))
        spectral = self.msi.encode(base)
        kl = spectral.kl()
        spatial = None
        if self.srb is not None:
            pan, pan_kl = self.srb(pan, self.time(self.steps), noise[0], noise[1])
            spatial = self.srb.codec.encode(pan).mean
            kl = kl + pan_kl
        elif self.decouple:
            spatial = self.pan_encoder(2 * pan - 1).chunk(2, dim=1)[0]
        return Condition(base, pan, spatial, spectral.sample(noise[2]), kl)

    def predict(self, state, step, lr, cond):
        # z_t is the previous action. Reconstruct its residuals with the
        # current decoder so gradients also reach the decoder during replay.
        residuals = None
        if self.rcm is not None:
            if step == self.steps:
                residuals = torch.zeros_like(cond.pan), torch.zeros_like(lr)
            else:
                estimate = self.msi.decode(state, cond.base)
                residuals = self.rcm(estimate, lr, cond.pan, self.pseudo_pan)
                if not self.decouple:
                    residuals = torch.zeros_like(cond.pan), residuals[1]
        epsilon = self.unet(state, self.time(step), cond.spectral, cond.spatial, residuals)
        return self.schedule[step].mean(state, epsilon.float())

    def forward(self, lr, sample=True, record=False, replay=None, noise=None):
        """Use replay for a single conditional mean, otherwise return a full rollout."""
        if noise is None:
            noise = self.make_noise(lr, sample)
        cond = self.condition(lr, noise)
        if replay is not None:
            return self.predict(replay.state, replay.index, lr, cond)
        state = self.schedule.inject(cond.spectral, noise[3])
        trajectory = []
        for step in range(self.steps, 0, -1):
            if self.gradient_checkpointing and torch.is_grad_enabled() and self.training:
                mean = checkpoint(self.predict, state, step, lr, cond, use_reentrant=False)
            else:
                mean = self.predict(state, step, lr, cond)
            action = mean
            if sample:
                action = mean + self.schedule[step].std * torch.randn_like(mean)
            if record:
                trajectory.append(Step(step, state.detach(), action.detach(), mean.detach()))
            state = action
        sr = self.msi.decode(state, cond.base)
        return Reconstruction(sr, cond.pan, cond.kl, noise, trajectory)
