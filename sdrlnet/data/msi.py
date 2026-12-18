"""MSI datasets with synchronized crops, flips, rotations and spectral ordering."""

from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .degradation import degrade


def image_files(root, manifest=None):
    root = Path(root)
    extensions = (".npy", ".tif", ".tiff")
    if manifest:
        lines = Path(manifest).read_text(encoding="utf-8-sig").splitlines()
        files = [root / name.strip() for name in lines if name.strip()]
    else:
        files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not files:
        raise ValueError(f"No images in {root}")
    for file in files:
        if not file.is_file() or file.suffix.lower() not in extensions:
            raise FileNotFoundError(file)
        if not file.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Manifest entry outside data root {file}")
    return files


def read(path, bands, divisor, indices=None, layout="auto", offset=0.0):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        arr = np.load(path, allow_pickle=False)
    else:
        arr = tifffile.imread(path)
    if arr.ndim == 2 and bands == 1:
        arr = arr[None]
    elif arr.ndim != 3:
        raise ValueError(f"Expected a single multiband image in {path}")
    elif layout == "hwc" or (
        layout == "auto"
        and (arr.shape[-1] == bands or (indices is not None and arr.shape[-1] < arr.shape[0]))
    ):
        arr = np.moveaxis(arr, -1, 0)
    elif layout not in ("auto", "chw"):
        raise ValueError(f"Unknown layout {layout}")
    if indices is not None:
        arr = arr[indices]
    if arr.shape[0] != bands or not np.isfinite(arr).all() or divisor <= 0:
        raise ValueError(f"Check channel layout, finite values and divisor for {path}")
    tensor = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    return (tensor - offset) / divisor


def crop(x, y, left, size, scale=1):
    return x[:, y * scale : (y + size) * scale, left * scale : (left + size) * scale]


def transform(x, hflip, vflip, transpose):
    if hflip:
        x = x.flip(-1)
    if vflip:
        x = x.flip(-2)
    if transpose:
        x = x.transpose(-1, -2)
    return x.contiguous()


class MSIDataset(Dataset):
    def __init__(
        self,
        dataroot_lq=None,
        dataroot_gt=None,
        divisor=1,
        gt_divisor=None,
        lq_size=None,
        stage="test",
        manifest=None,
        layout="auto",
        indices=None,
        gt_indices=None,
        gt_layout=None,
        offset=0.0,
        gt_offset=None,
        use_hflip=False,
        use_rot=False,
        degradation=None,
        seed=42,
        filename_tmpl="{}",
    ):
        self.stage = stage
        self.gt = dataroot_gt
        self.size = lq_size
        self.seed = seed
        self.epoch = 0
        self.flip = use_hflip
        self.rotate = use_rot
        self.degradation = degradation
        if degradation is not None and (stage != "reference" or dataroot_lq):
            raise ValueError("Synthetic degradation requires HR-only reference training")
        if stage == "grpo" and dataroot_gt:
            raise ValueError("GRPO consumes only low-resolution observations")
        if stage in ("reference", "m2p") and not dataroot_gt:
            raise ValueError("Paired training requires dataroot_gt")
        root = dataroot_gt if degradation is not None else dataroot_lq
        self.files = image_files(root, manifest)
        self.lq_options = {
            "divisor": divisor,
            "layout": layout,
            "indices": indices,
            "offset": offset,
        }
        self.gt_options = {
            "divisor": divisor if gt_divisor is None else gt_divisor,
            "offset": offset if gt_offset is None else gt_offset,
            "indices": gt_indices,
            "layout": gt_layout or layout,
        }
        self.template = filename_tmpl

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        if i < 0 or i >= len(self):
            raise IndexError(i)
        rng = torch.Generator().manual_seed(self.seed + self.epoch * len(self) + i)
        path = self.files[i]
        pan = self.stage == "m2p"
        ratio = 1 if pan else 4
        gt = None
        if self.degradation is not None:
            gt = read(path, 4, **self.gt_options)
            h, w = (dim // 4 for dim in gt.shape[-2:])
            gt = gt[:, : 4 * h, : 4 * w]
            lr = degrade(gt, rng, **self.degradation)
        else:
            lr = read(path, 4, **self.lq_options)
            h, w = lr.shape[-2:]
            if self.gt:
                name = self.template.format(path.stem) + path.suffix
                gt = read(Path(self.gt) / name, 1 if pan else 4, **self.gt_options)
                if pan and gt.shape[-2:] == (4 * h, 4 * w):
                    gt = F.avg_pool2d(gt, 4)
                if gt.shape[-2:] != (ratio * h, ratio * w):
                    raise ValueError(f"Target size mismatch for {path}")
        if self.size:
            if min(h, w) < self.size:
                raise ValueError(f"{path} is smaller than lq_size={self.size}")
            top, left = [torch.randint(d - self.size + 1, (), generator=rng).item() for d in (h, w)]
            lr = crop(lr, top, left, self.size)
            if gt is not None:
                gt = crop(gt, top, left, self.size, ratio)
        draws = torch.rand(3, generator=rng).tolist()
        flags = (
            self.flip and draws[0] < 0.5,
            self.rotate and draws[1] < 0.5,
            self.rotate and draws[2] < 0.5,
        )
        batch = {"name": path.name, "lq": transform(lr, *flags)}
        if gt is not None:
            batch["gt"] = transform(gt, *flags)
        return batch
