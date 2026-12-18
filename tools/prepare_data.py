"""Split source scenes before patch extraction and export aligned NPY pairs."""

import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from sdrlnet.data.msi import MSIDataset, image_files
from sdrlnet.models.inference import starts
from sdrlnet.utils.options import options


def export_array(folder, name, tensor):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open("xb") as handle:
        np.save(handle, tensor.permute(1, 2, 0).numpy())


def split(opt):
    files = image_files(opt["root"])
    groups = {}
    for file in files:
        separator = opt.get("scene_separator")
        key = file.stem.split(separator)[0] if separator else file.stem
        groups.setdefault(key, []).append(file.name)
    names = sorted(groups)
    random.Random(opt["manual_seed"]).shuffle(names)
    boundary = round(len(names) * opt["fraction"])
    if not 0 < boundary < len(names):
        raise ValueError("Empty split, check scene_separator and fraction")
    folder = Path(opt["output"])
    folder.mkdir(parents=True, exist_ok=True)
    for tag, keys in (("train", names[:boundary]), ("test", names[boundary:])):
        subset = [name for key in keys for name in groups[key]]
        (folder / (tag + ".txt")).write_text("\n".join(subset), encoding="utf8")
        print(tag, len(keys), len(subset))


def patches(opt):
    dataset = MSIDataset(**opt["dataset"])
    root = Path(opt["output"])
    size = opt["size"]
    overlap = size - opt["stride"]
    if not 0 <= overlap < size:
        raise ValueError("Patch stride must be in [1, size]")
    for i, item in enumerate(dataset):
        h, w = item["lq"].shape[-2:]
        if min(h, w) < size:
            raise ValueError(f"Image {item['name']} smaller than patch")
        for y in starts(h, size, overlap):
            for x in starts(w, size, overlap):
                name = f"{i:07d}_{y}_{x}.npy"
                export_array(root / "LR", name, item["lq"][:, y : y + size, x : x + size])
                if "gt" in item:
                    pan = dataset.stage == "m2p"
                    r = 1 if pan else 4
                    gt = item["gt"][:, y * r : (y + size) * r, x * r : (x + size) * r]
                    export_array(root / ("PAN" if pan else "HR"), name, gt)


def mosaic(opt):
    """Join four registered tiles, ordered top-left, top-right, bottom-left, bottom-right."""
    from sdrlnet.data.msi import read

    root = Path(opt["output"])
    lines = Path(opt["groups"]).read_text(encoding="utf8").splitlines()
    for i, line in enumerate(lines):
        names = line.split()
        if len(names) != 4:
            raise ValueError("Each mosaic line requires four adjacent file names")
        for modality, bands in (("LR", 4), ("PAN", 1)):
            cfg = dict(opt[modality])
            folder = Path(cfg.pop("root"))
            tiles = [read(folder / name, bands, **cfg) for name in names]
            rows = [torch.cat(tiles[j : j + 2], dim=-1) for j in (0, 2)]
            image = torch.cat(rows, dim=-2)
            if bands == 4:
                shape = image.shape[-2:]
            else:
                if image.shape[-2:] != tuple(4 * s for s in shape):
                    raise ValueError(f"PAN and MSI grids disagree on line {i + 1}")
                image = F.avg_pool2d(image, 4)
            export_array(root / modality, f"{i:07d}.npy", image)


if __name__ == "__main__":
    cfg = options()
    {"split": split, "patches": patches, "mosaic": mosaic}[cfg["operation"]](cfg)
