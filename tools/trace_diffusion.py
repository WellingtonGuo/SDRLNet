"""Export intermediate PAN, MSI and residual arrays from one diffusion trajectory."""

import csv
from pathlib import Path

import torch
from torch.nn import functional as F

from sdrlnet.archs.fusion import ResidualConsistency
from sdrlnet.data.msi import MSIDataset
from sdrlnet.engine.runtime import Runtime
from sdrlnet.models.inference import save_image
from sdrlnet.models.runner import setup
from sdrlnet.utils.options import options


@torch.no_grad()
def trace(opt):
    runtime = Runtime(opt)
    try:
        if runtime.world > 1 or opt["stage"] != "test":
            raise ValueError("Trace requires a single evaluation process")
        net = setup(opt, runtime.device).eval()
        config = opt["trace"]
        dataset = MSIDataset(**opt["datasets"]["test"])
        item = dataset[config["index"]]
        lr = item["lq"].unsqueeze(0).to(runtime.device)
        root = Path(opt["path"]["results_root"]) / opt["name"] / item["name"]
        root.mkdir(parents=True, exist_ok=True)
        output = net(lr, record=True, sample=opt["val"]["sample"])
        base = F.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False)
        pseudo = net.pseudo_pan(lr)
        save_image(root, "lr", lr[0], "npy")
        save_image(root, "pseudo_pan", pseudo[0], "npy")
        save_image(root, "sr_pan", output.pan[0], "npy")
        if net.srb is not None and net.srb.rce is not None:
            up = F.interpolate(pseudo, scale_factor=4, mode="bicubic", align_corners=False)
            intensity = net.srb.rce(up, lr.shape[-2:])
            save_image(root, "noise_map", intensity[0], "npy")
        consistency = ResidualConsistency()
        rows = []
        for step in output.trajectory:
            sr = net.msi.decode(step.action, base)
            spatial, spectral = consistency(sr, lr, output.pan, net.pseudo_pan)
            rows.append(
                {
                    "t": step.index,
                    "sigma": net.schedule[step.index].std,
                    "spatial_mae": spatial.abs().mean().item(),
                    "spectral_mae": spectral.abs().mean().item(),
                    "latent_rms": step.action.square().mean().sqrt().item(),
                }
            )
            if not config["steps"] or step.index in config["steps"]:
                for key, array in (
                    ("sr", sr),
                    ("projected_pan", net.pseudo_pan(sr)),
                    ("spatial", spatial),
                    ("spectral", spectral),
                ):
                    save_image(root, f"t{step.index:03d}_{key}", array[0], "npy")
        with (root / "residuals.csv").open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(root)
    finally:
        runtime.close()


if __name__ == "__main__":
    trace(options())
