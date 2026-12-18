import unittest

import torch

from sdrlnet.archs.sdrlnet import SDRLNet
from sdrlnet.archs.spatial import RegionalComplexity
from sdrlnet.diffusion.schedule import NoiseSchedule, gaussian_kl, gaussian_ratio
from sdrlnet.models.grpo import objective
from sdrlnet.rewards.composite import contrast, normalize


class PolicyTests(unittest.TestCase):
    def test_relative_scores(self):
        scores = torch.tensor([[1.0, 2.0], [9.0, 9.0]])
        torch.testing.assert_close(normalize(scores), torch.tensor([[-1.0, 1.0], [0.0, 0.0]]))
        self.assertGreater(
            contrast(
                torch.eye(4).reshape(1, 4, 2, 2), torch.eye(4).reshape(1, 4, 2, 2), 0.1
            ).item(),
            -0.01,
        )

    def test_density(self):
        old = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        new = old + 0.1
        action = old - 0.2
        std = 0.5
        normal = torch.distributions.Normal
        actual = gaussian_ratio(new, old, action, std)
        expected = (
            (normal(new, std).log_prob(action) - normal(old, std).log_prob(action)).sum(1).exp()
        )
        torch.testing.assert_close(actual, expected)
        expected_kl = torch.distributions.kl_divergence(normal(new, std), normal(old, std)).sum(1)
        torch.testing.assert_close(gaussian_kl(new, old, std), expected_kl)
        loss, diagnostics = objective(old, old, old, action, torch.ones(2), std, 0.1, 0.004)
        self.assertEqual(loss.item(), -1.0)
        self.assertEqual(diagnostics["clip_fraction"].item(), 0.0)

    def test_schedule_and_constant_pan(self):
        schedule = NoiseSchedule(20, 0.2, 0.015, "cosine")
        for t in range(1, 21):
            self.assertGreater(schedule[t].std, 0)
            self.assertLess(schedule[t].signal, schedule[t].previous_signal)
        pan = torch.ones(2, 1, 64, 64)
        complexity = RegionalComplexity()(pan, (16, 16))
        self.assertEqual(complexity.abs().max().item(), 0.0)

    @torch.no_grad()
    def test_replay(self):
        model = SDRLNet(width=8, latent=4, steps=3, multipliers=[1, 2]).eval()
        inputs = torch.rand(2, 4, 15, 17)
        sample = model(inputs, record=True)
        self.assertEqual(sample.sr.shape, (2, 4, 60, 68))
        for step in sample.trajectory:
            mean = model(inputs, noise=sample.noise, replay=step)
            torch.testing.assert_close(mean, step.old_mean)
        deterministic = model(inputs, sample=False).sr
        torch.testing.assert_close(deterministic, model(inputs, sample=False).sr)
