"""Group-normalized rewards for single-image multispectral reconstruction."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .hsiqa import NRHSIQA
from .satmae import SatMAE


def normalize(scores):
    if scores.ndim != 2:
        raise ValueError("Expected a batch by group matrix")
    deviation = scores.std(1, unbiased=False, keepdim=True)
    return (scores - scores.mean(1, keepdim=True)) / (deviation + 1e-6)


def contrast(a, b, temperature, max_pairs=256):
    """Symmetric InfoNCE over corresponding locations within each image."""
    if a.ndim != 4 or a.shape != b.shape or temperature <= 0:
        raise ValueError("Expected aligned BCHW features and a positive temperature")
    a, b = a.flatten(2), b.flatten(2)
    n = min(a.size(-1), max_pairs)
    if n < 2:
        raise ValueError("Contrastive scoring needs at least two spatial locations")
    idx = torch.linspace(0, a.size(-1) - 1, n, device=a.device).round().long()
    features = F.normalize(torch.cat([a[:, :, idx], b[:, :, idx]], 2).float(), dim=1)
    logits = features.transpose(1, 2) @ features / temperature
    rows = torch.arange(2 * n, device=a.device)
    logits[:, rows, rows] = -torch.inf
    return logits.log_softmax(-1)[:, rows, (rows + n) % (2 * n)].mean(1)


@dataclass
class RewardBatch:
    raw: dict
    total: torch.Tensor
    advantage: torch.Tensor


def load_metric(name, spec, device):
    cfg = dict(spec)
    kind = cfg.pop("type")
    if kind == "torchscript":
        module = torch.jit.load(cfg["path"], map_location=device)
    elif kind == "pyiqa":
        import pyiqa

        module = pyiqa.create_metric(name, device=device, **cfg)
    elif kind == "nr_hsiqa" and name == "nr_hsiqa":
        module = NRHSIQA(**cfg)
    elif kind == "satmae" and name == "satmae":
        module = SatMAE(**cfg)
    else:
        raise ValueError(f"Unsupported metric {name} with type {kind}")
    module.to(device).eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


class Reward:
    def __init__(
        self, backend, temperature, device, weights=None, max_pairs=256, metric_batch=1, **specs
    ):
        self.weights = (
            weights
            if weights is not None
            else dict.fromkeys(("iqa", "spatial", "spectral", "decomposition"), 1.0)
        )
        if not self.weights or min(self.weights.values()) < 0 or sum(self.weights.values()) <= 0:
            raise ValueError("Provide nonnegative weights with positive sum")
        if backend not in ("paper", "local"):
            raise ValueError(backend)
        self.local = backend == "local"
        self.temperature = temperature
        self.max_pairs = max_pairs
        self.metric_batch = metric_batch
        self.modules = {}
        if not self.local:
            needed = []
            if self.weights.get("iqa"):
                needed.extend(["maniqa", "nr_hsiqa"])
            if self.weights.get("spectral"):
                needed.append("satmae")
            for name in needed:
                self.modules[name] = load_metric(name, specs[name], device)

    def measure(self, name, x):
        parts = []
        for batch in x.split(self.metric_batch):
            out = self.modules[name](batch.contiguous())
            if name != "satmae":
                out = out.reshape(batch.size(0))
            parts.append(out.float())
        return torch.cat(parts)

    def quality(self, sr, lr):
        if not self.local:
            clipped = sr.clamp(0, 1)
            return self.measure("maniqa", clipped[:, :3]), -self.measure("nr_hsiqa", clipped)
        up = F.interpolate(lr, size=sr.shape[-2:], mode="bicubic", align_corners=False)
        gradient = sum(
            -(sr.diff(dim=d).abs() - up.diff(dim=d).abs()).abs().flatten(1).mean(1)
            for d in (-2, -1)
        )
        cosine = F.cosine_similarity(F.avg_pool2d(sr, 4), lr, dim=1)
        return gradient, -cosine.clamp(-1, 1).acos().mean((1, 2))

    def features(self, image):
        if self.local:
            patches = F.unfold(image, 3, padding=1)
            return patches.reshape(image.size(0), -1, *image.shape[-2:])
        return self.measure("satmae", image)

    @torch.no_grad()
    def __call__(self, net, lr, sr, pan, group):
        def matrix(x):
            return x.reshape(-1, group).float()

        def penalty(error):
            return matrix(-error.square().flatten(1).mean(1))

        scores = {}
        if self.weights.get("iqa"):
            visual, spectral = self.quality(sr, lr)
            scores["iqa"] = (normalize(matrix(visual)) + normalize(matrix(spectral))) / 2
        if self.weights.get("spatial"):
            scores["spatial"] = penalty(F.avg_pool2d(pan, net.scale) - net.pseudo_pan(lr))
        if self.weights.get("spectral"):
            a = self.features(lr[::group]).repeat_interleave(group, 0)
            b = self.features(F.avg_pool2d(sr, net.scale))
            scores["spectral"] = matrix(contrast(a, b, self.temperature, self.max_pairs))
        if self.weights.get("decomposition"):
            scores["decomposition"] = penalty(net.pseudo_pan(sr) - pan)
        total = sum(w * normalize(scores[k]) for k, w in self.weights.items() if w) / sum(
            self.weights.values()
        )
        if not torch.isfinite(total).all():
            raise FloatingPointError("Reward model produced nonfinite scores")
        return RewardBatch(scores, total, normalize(total).flatten())
