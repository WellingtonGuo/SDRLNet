"""Seeded synthetic LR degradation for aligned reference pretraining."""

import torch
from torch.nn import functional as F


def uniform(bounds, generator):
    low, high = bounds
    if low < 0 or low > high:
        raise ValueError(f"Invalid range {bounds}")
    return low + (high - low) * torch.rand((), generator=generator).item()


def degrade(
    gt, generator, blur=(0.6, 1.6), noise=(0.0, 0.01), kernel=11, quantization=0, mode="bicubic"
):
    if kernel < 1 or kernel % 2 == 0:
        raise ValueError("Use a positive odd kernel size")
    x = gt.unsqueeze(0)
    sigma = uniform(blur, generator)
    if sigma > 0:
        radius = kernel // 2
        axis = torch.arange(-radius, radius + 1, dtype=gt.dtype)
        weights = torch.softmax(-axis.square() / (2 * sigma**2), dim=0)
        filt = torch.outer(weights, weights).expand(gt.size(0), 1, kernel, kernel)
        x = F.conv2d(F.pad(x, (radius,) * 4, mode="replicate"), filt, groups=gt.size(0))
    if mode == "area":
        lr = F.avg_pool2d(x, 4)[0]
    elif mode in ("bicubic", "bilinear"):
        lr = F.interpolate(x, scale_factor=0.25, mode=mode, align_corners=False, antialias=True)[0]
    else:
        raise ValueError(mode)
    std = uniform(noise, generator)
    lr = (lr + std * torch.randn(lr.shape, generator=generator)).clamp(0, 1)
    if quantization > 0:
        lr = (lr * quantization).round() / quantization
    return lr
