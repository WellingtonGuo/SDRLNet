"""Synthetic end-to-end tests. All outputs are isolated in a temporary directory."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from sdrlnet.models.runner import infer, train
from sdrlnet.utils.options import load_options


class Pipeline(unittest.TestCase):
    def test_training_and_inference(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            lr = np.random.default_rng(1).random((17, 19, 4), dtype=np.float32)
            hr = lr.repeat(4, 0).repeat(4, 1)
            for name, arr in zip(["LR", "PAN", "HR"], [lr, hr.mean(2), hr]):
                (root / name).mkdir()
                np.save(root / name / "a.npy", arr)
            prev = None
            for stage in ["m2p", "reference", "grpo", "test"]:
                mode = "test" if stage == "test" else "train"
                opt = load_options(f"options/{mode}/{stage}.yml")
                opt["device"] = "cpu"
                opt["network_g"]["width"] = 8
                if stage != "m2p":
                    opt["network_g"].update(steps=2, multipliers=[1, 2], latent=4)
                opt["path"].update(experiments_root=d, results_root=d, pretrain_network_g=prev)
                data = opt["datasets"][mode]
                data.update(dataroot_lq=str(root / "LR"), lq_size=None)
                if stage != "grpo":
                    data["dataroot_gt"] = str(root / ("PAN" if stage == "m2p" else "HR"))
                folder = root / opt["name"]
                if mode == "test":
                    infer(opt)
                    out = np.load(folder / "a.npy.npy")
                    self.assertEqual(out.shape, hr.shape)
                    self.assertTrue(np.isfinite(out).all())
                    self.assertTrue((folder / "metrics.csv").exists())
                    break
                data["num_worker_per_gpu"] = 0
                opt["train"]["total_iter"] = 2
                opt["logger"]["save_checkpoint_freq"] = 1
                if stage == "grpo":
                    opt["reward"]["backend"] = "local"
                train(opt)
                latest = str(folder / "net_g_latest.pth")
                if stage == "reference":
                    before = torch.load(latest, weights_only=True)["params"]
                    opt["path"]["resume_state"] = str(folder / "net_g_1.pth")
                    train(opt)
                    after = torch.load(latest, weights_only=True)["params"]
                    for key, value in before.items():
                        torch.testing.assert_close(value, after[key])
                if stage == "grpo":
                    old, new = [torch.load(f, weights_only=True)["params"] for f in (prev, latest)]
                    for key in old:
                        if key.startswith("m2p."):
                            self.assertTrue(torch.equal(old[key], new[key]))
                    for prefix in ["unet.output.", "srb.denoiser.", "msi.decoder."]:
                        self.assertTrue(
                            any(
                                not torch.equal(old[k], new[k]) for k in old if k.startswith(prefix)
                            )
                        )
                prev = latest
