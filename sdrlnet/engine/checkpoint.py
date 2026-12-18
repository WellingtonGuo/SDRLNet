"""Atomic snapshots, EMA and resumable optimizer state."""

import copy
from pathlib import Path

import torch


def save_atomic(state, path):
    path = Path(path)
    partial = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, partial)
    partial.replace(path)


class MovingAverage:
    def __init__(self, network, decay):
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = decay
        self.network = copy.deepcopy(network).eval().requires_grad_(False) if decay else None

    @torch.no_grad()
    def update(self, source):
        if self.network is None:
            return
        for shadow, param in zip(self.network.parameters(), source.parameters()):
            shadow.lerp_(param, 1 - self.decay)
        for shadow, buf in zip(self.network.buffers(), source.buffers()):
            shadow.copy_(buf)


class Checkpoints:
    def __init__(self, root, opt, runtime, network, ema, optimizer, scheduler):
        self.root = root
        self.opt = opt
        self.runtime = runtime
        self.network = network
        self.ema = ema
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.best = float("-inf")

    def weights(self):
        state = {
            "params": self.network.state_dict(),
            "network_g": self.opt["network_g"],
            "stage": self.opt["stage"],
        }
        if self.ema.network is not None:
            state["params_ema"] = self.ema.network.state_dict()
        return state

    def save(self, step):
        random_states = self.runtime.random_states()
        if self.runtime.primary:
            weights = self.weights()
            state = dict(
                weights,
                optimizer=self.optimizer.state_dict(),
                scheduler=self.scheduler.state_dict(),
                random_states=random_states,
                best=self.best,
                iter=step,
                train=self.opt["train"],
                pretrain=self.opt["path"]["pretrain_network_g"],
            )
            save_atomic(state, self.root / f"net_g_{step}.pth")
            save_atomic(weights, self.root / "net_g_latest.pth")
        self.runtime.synchronize()

    def consider(self, value):
        if value > self.best:
            self.best = value
            save_atomic(self.weights(), self.root / "net_g_best.pth")

    def resume(self):
        path = self.opt["path"].get("resume_state")
        if not path:
            return 0
        state = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("stage", "network_g", "train"):
            if state[key] != self.opt[key]:
                raise ValueError(f"Incompatible {key} when resuming")
        if state["pretrain"] != self.opt["path"]["pretrain_network_g"]:
            raise ValueError("Keep the original initialization checkpoint for resume")
        self.network.load_state_dict(state["params"])
        if self.ema.network is not None:
            self.ema.network.load_state_dict(state["params_ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.best = state["best"]
        self.runtime.restore_random(state["random_states"])
        return state["iter"]
