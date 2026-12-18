import tempfile
import unittest
from pathlib import Path

import torch

from sdrlnet.rewards.hsiqa import NRHSIQA, BlockDescriptors, PristineStatistics
from sdrlnet.rewards.satmae import select_projection


class RewardTests(unittest.TestCase):
    def test_reference_fit(self):
        config = {"block": 16, "scales": 2, "orientations": 2}
        data = torch.rand(4, 4, 32, 32)
        extractor = BlockDescriptors(**config)
        stats = PristineStatistics()
        for item in data:
            stats.add(extractor(item[None]))
        state = stats.fit(5)
        self.assertEqual(state["block_count"], 16)
        state["descriptor"] = config
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.pth"
            torch.save(state, path)
            score = NRHSIQA(path)(data)
            self.assertEqual(score.shape, (4,))
            self.assertTrue(torch.isfinite(score).all())
            self.assertTrue((score >= 0).all())

    def test_multispectral_projection(self):
        weight = torch.rand(16, 4, 8, 8)
        checkpoint = {
            "channel_embed": torch.rand(1, 3, 4),
            "patch_embed.0.proj.weight": weight,
            "patch_embed.0.proj.bias": torch.zeros(16),
            "pos_embed": torch.rand(1, 17, 12),
        }
        adapted, _, pos = select_projection(checkpoint, 0, [2, 1, 0, 3])
        torch.testing.assert_close(adapted[:, 0], weight[:, 2])
        self.assertEqual(pos.shape, (1, 16, 16))
