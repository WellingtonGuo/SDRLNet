"""Whole-scene and overlapping tiled multispectral inference."""

import csv
from pathlib import Path

import numpy as np
import tifffile
import torch

from sdrlnet.data.msi import MSIDataset
from sdrlnet.models.metrics import metrics
from sdrlnet.rewards.composite import load_metric


def starts(length, tile, overlap):
    positions = list(range(0, max(length - tile, 0), tile - overlap))
    return positions + [max(0, length - tile)]


def blending_window(h, w, device):
    def axis(n):
        return torch.hann_window(n + 2, periodic=False, device=device)[1:-1].clamp_min(1e-3)

    return torch.outer(axis(h), axis(w))


@torch.no_grad()
def reconstruct(net, lr, sample=False, tile=0, overlap=16):
    h, w = lr.shape[-2:]
    if not tile or max(h, w) <= tile:
        return net(lr, sample=sample).sr
    if not 0 <= overlap < tile:
        raise ValueError("Require 0 <= overlap < tile")
    scale = net.scale
    result = lr.new_zeros(lr.shape[0], 4, h * scale, w * scale)
    weight = lr.new_zeros(1, 1, h * scale, w * scale)
    for y in starts(h, tile, overlap):
        for x in starts(w, tile, overlap):
            patch = lr[..., y : y + tile, x : x + tile]
            prediction = net(patch, sample=sample).sr
            ph, pw = prediction.shape[-2:]
            window = blending_window(ph, pw, lr.device)
            ys, xs = slice(y * scale, y * scale + ph), slice(x * scale, x * scale + pw)
            result[..., ys, xs] += prediction * window
            weight[..., ys, xs] += window
    return result / weight.clamp_min(1e-8)


def save_image(root, name, image, fmt):
    array = image.permute(1, 2, 0).cpu().float().numpy()
    if fmt == "npy":
        np.save(root / (name + ".npy"), array)
    elif fmt == "tiff":
        tifffile.imwrite(
            root / (name + ".tif"),
            array,
            photometric="rgb",
            extrasamples=["unspecified"],
            metadata={"axes": "YXS"},
        )
    else:
        raise ValueError(fmt)


@torch.no_grad()
def evaluate(net, data, device, config, root=None, m2p=False):
    dataset = MSIDataset(**data, stage="m2p" if m2p else "test")
    models = {
        key: load_metric(key, spec, device) for key, spec in config.get("metrics", {}).items()
    }
    rows = []
    if root is not None:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
    for item in dataset:
        lr = item["lq"][None].to(device)
        if m2p:
            prediction = net(lr)
        else:
            prediction = reconstruct(
                net,
                lr,
                config.get("sample", False),
                config.get("tile", 0),
                config.get("overlap", 16),
            )
        prediction = prediction.clamp(0, 1)
        row = {"image": item["name"]}
        if "gt" in item:
            gt = item["gt"].to(device)
            if m2p:
                row["mae"] = (prediction[0] - gt).abs().mean().item()
            else:
                scores = metrics(prediction[0], gt).tolist()
                row.update(dict(zip(("psnr", "ssim", "sam"), scores)))
        for name, metric in models.items():
            image = prediction if name == "nr_hsiqa" else prediction[:, :3]
            row[name] = metric(image.contiguous()).item()
        if root is not None and config.get("save_img", True):
            save_image(root, item["name"], prediction[0], config.get("format", "npy"))
        rows.append(row)
    summary = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0] if k != "image"}
    if root is not None:
        with (root / "metrics.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            writer.writerow({"image": "mean", **summary})
    return summary
