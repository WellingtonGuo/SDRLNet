import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from sdrlnet.data.msi import MSIDataset, read
from sdrlnet.models.inference import starts
from sdrlnet.utils.options import load_options


class DataTests(unittest.TestCase):
    def test_aligned_transforms(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ["lr", "gt"]:
                (root / name).mkdir()
            source = np.arange(12 * 14 * 4, dtype=np.float32).reshape(12, 14, 4)
            np.save(root / "lr/x.npy", source)
            np.save(root / "gt/x.npy", source.repeat(4, 0).repeat(4, 1))
            ds = MSIDataset(
                root / "lr",
                root / "gt",
                divisor=1000,
                lq_size=8,
                use_hflip=True,
                use_rot=True,
                stage="reference",
            )
            for epoch in range(5):
                ds.epoch = epoch
                item = ds[0]
                torch.testing.assert_close(item["lq"], item["gt"][:, ::4, ::4])
            ordered = read(root / "lr/x.npy", 4, 1.0, indices=[2, 1, 0, 3])
            self.assertEqual(ordered[0, 0, 0].item(), 2)

    def test_tiled_coverage(self):
        for n in [7, 10, 12, 24, 34, 128]:
            canvas = torch.zeros(n)
            for pos in starts(n, 10, 3):
                canvas[pos : pos + 10] += 1
            self.assertTrue(torch.all(canvas > 0))

    def test_inheritance(self):
        cfg = load_options("options/train/grpo_local.yml")
        self.assertEqual(cfg["reward"]["backend"], "local")
        self.assertEqual(cfg["train"]["grpo"]["group_size"], 4)
        self.assertEqual(cfg["reward"]["weights"]["spatial"], 1)
