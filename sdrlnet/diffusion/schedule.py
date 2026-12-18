"""Variance-preserving noise injection and Gaussian reverse transitions."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Transition:
    signal: float
    noise: float
    previous_signal: float
    direction: float
    std: float

    def mean(self, state, predicted_noise):
        clean = (state - self.noise * predicted_noise) / self.signal
        return self.previous_signal * clean + self.direction * predicted_noise


class NoiseSchedule:
    """DDIM-style reverse means with a positive terminal policy variance."""

    def __init__(self, steps, noise, sigma, schedule):
        if steps < 1 or not 0 < noise < 1 or sigma <= 0:
            raise ValueError("Require steps >= 1, 0 < noise < 1 and sigma > 0")
        self.steps = steps
        self.transitions = {}
        for t in range(1, steps + 1):

            def magnitude(index):
                fraction = index / steps
                if schedule == "cosine":
                    return noise * math.sin(math.pi * fraction / 2)
                if schedule == "linear":
                    return noise * fraction
                raise ValueError(f"Unknown schedule {schedule}")

            current, previous = magnitude(t), magnitude(t - 1)
            signal = math.sqrt(1 - current**2)
            prev_signal = math.sqrt(1 - previous**2)
            std = min(sigma, previous * 0.95) if t > 1 else min(sigma, current)
            direction = math.sqrt(max(0.0, previous**2 - std**2))
            self.transitions[t] = Transition(signal, current, prev_signal, direction, std)

    def inject(self, clean, noise):
        first = self.transitions[self.steps]
        return first.signal * clean + first.noise * noise

    def __getitem__(self, step):
        return self.transitions[step]


def gaussian_ratio(mean, old_mean, action, std):
    """Calculate the joint density ratio without subtracting large log densities."""
    delta = mean.float() - old_mean.float()
    residual = action.float() - old_mean.float()
    terms = delta * (residual - 0.5 * delta)
    log_ratio = terms.flatten(1).sum(1) / (std**2)
    return torch.exp(log_ratio.clamp(-30, 30))


def gaussian_kl(mean, reference, std):
    distance = (mean.float() - reference.float()).square()
    return distance.flatten(1).sum(1) / (2 * std**2)
