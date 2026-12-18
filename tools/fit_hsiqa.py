"""Fit a four-band NR-HSIQA reference using the training split only."""

import random
from pathlib import Path

import torch

from sdrlnet.data.msi import image_files, read
from sdrlnet.engine.checkpoint import save_atomic
from sdrlnet.rewards.hsiqa import BlockDescriptors, PristineStatistics
from sdrlnet.utils.options import options


@torch.no_grad()
def fit(opt):
    rng = random.Random(opt["manual_seed"])
    device = opt["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = BlockDescriptors(**opt["descriptor"]).to(device).eval()
    statistics = PristineStatistics()
    selected = []
    for source in opt["sources"]:
        cfg = dict(source)
        root = cfg.pop("root")
        files = image_files(root, cfg.pop("manifest", None))
        count = cfg.pop("count")
        if len(files) < count:
            raise ValueError(f"Need {count} unique training images in {root}")
        for index, path in enumerate(rng.sample(files, count), 1):
            image = read(path, 4, **cfg).to(device).clamp(0, 1)
            statistics.add(extractor(image[None]))
            selected.append(str(path))
            if index % 100 == 0:
                print(root, index, count, flush=True)
    target = Path(opt["output"])
    target.parent.mkdir(parents=True, exist_ok=True)
    state = statistics.fit(opt["dimensions"])
    state["descriptor"] = opt["descriptor"]
    save_atomic(state, target)
    target.with_suffix(".txt").write_text("\n".join(selected), encoding="utf8")
    print(f"Fitted {state['block_count']} blocks from {len(selected)} images")


if __name__ == "__main__":
    fit(options())
