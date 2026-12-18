"""On-policy sampling, frozen-reference comparison and clipped GRPO updates."""

from contextlib import nullcontext

import torch

from sdrlnet.diffusion.schedule import gaussian_kl, gaussian_ratio


def objective(mean, old, ref, action, advantage, sigma, clip, weight):
    ratio = gaussian_ratio(mean, old, action, sigma)
    relative_entropy = gaussian_kl(mean, ref, sigma)
    clipped = ratio.clamp(1 - clip, 1 + clip)
    gain = torch.minimum(ratio * advantage, clipped * advantage)
    loss = (weight * relative_entropy - gain).mean()
    diagnostics = {
        "loss": loss.detach(),
        "policy": -gain.detach().mean(),
        "kl": relative_entropy.detach().mean(),
        "ratio": ratio.detach().mean(),
        "clip_fraction": (clipped != ratio).float().mean(),
    }
    return loss, diagnostics


class GRPO:
    """Share old samples across optimizer epochs, never across rollout groups."""

    def __init__(self, reference, reward, group_size, clip, lambda_ref, epochs, replay_batch=1):
        if group_size < 2 or epochs < 1 or replay_batch < 1:
            raise ValueError("Invalid group, epoch or replay batch size")
        if not 0 < clip < 1 or lambda_ref < 0:
            raise ValueError("Invalid clipping or reference coefficient")
        self.reference = reference.requires_grad_(False).eval()
        self.reward = reward
        self.group = group_size
        self.clip = clip
        self.coefficient = lambda_ref
        self.epochs = epochs
        self.batch = replay_batch

    @torch.no_grad()
    def rollout(self, network, inputs):
        images = inputs.repeat_interleave(self.group, dim=0)
        # Match the convolution batch shape used at replay. A small numerical
        # difference in a mean can matter for a high-dimensional joint density.
        samples = [network(chunk, record=True) for chunk in images.split(self.batch)]
        sr = torch.cat([sample.sr for sample in samples])
        pan = torch.cat([sample.pan for sample in samples])
        scores = self.reward(network, images, sr, pan, self.group)
        logs = {"reward/" + k: v.mean() for k, v in scores.raw.items()}
        logs["reward/group_std"] = scores.total.std(1, unbiased=False).mean()
        logs["reward/adv_abs"] = scores.advantage.abs().mean()
        return images, samples, scores.advantage, logs

    def optimize(self, network, model, inputs, optimizer, grad_clip):
        # Group statistics are computed before slicing trajectories for backward.
        images, samples, advantage, logs = self.rollout(network, inputs)
        count = images.size(0)
        for _ in range(self.epochs):
            optimizer.zero_grad(set_to_none=True)
            for start, sample in zip(range(0, count, self.batch), samples):
                stop = min(count, start + self.batch)
                selection = slice(start, stop)
                lr = images[selection]
                noise = sample.noise
                with torch.no_grad():
                    anchor = self.reference.condition(lr, noise)
                for item in sample.trajectory:
                    with torch.no_grad():
                        reference = self.reference.predict(item.state, item.index, lr, anchor)
                    sync = stop == count and item.index == 1
                    context = (
                        nullcontext() if sync or not hasattr(model, "no_sync") else model.no_sync()
                    )
                    with context:
                        mean = model(lr, replay=item, noise=noise)
                        loss, diagnostics = objective(
                            mean,
                            item.old_mean,
                            reference,
                            item.action,
                            advantage[selection],
                            network.schedule[item.index].std,
                            self.clip,
                            self.coefficient,
                        )
                        factor = (stop - start) / (count * network.steps)
                        (factor * loss).backward()
                    for key, value in diagnostics.items():
                        logs[key] = logs.get(key, 0.0) + value * factor / self.epochs
            logs["grad_norm"] = torch.nn.utils.clip_grad_norm_(
                network.parameters(), grad_clip, error_if_nonfinite=True
            )
            optimizer.step()
        return logs
