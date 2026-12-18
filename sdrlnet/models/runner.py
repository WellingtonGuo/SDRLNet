"""Experiment entry points shared by train.py and test.py."""

import copy
from pathlib import Path

import torch
from torch.nn import functional as F

from sdrlnet.archs.sdrlnet import SDRLNet
from sdrlnet.archs.spatial import M2P
from sdrlnet.data.loader import batches
from sdrlnet.engine.checkpoint import Checkpoints, MovingAverage
from sdrlnet.engine.logging import Experiment
from sdrlnet.engine.runtime import Runtime
from sdrlnet.models.grpo import GRPO
from sdrlnet.models.inference import evaluate
from sdrlnet.rewards.composite import Reward


def setup(opt, device):
    stage = opt["stage"]
    cfg = opt["network_g"]
    network = M2P(cfg["width"]) if stage == "m2p" else SDRLNet(**cfg)
    source = opt["path"].get("pretrain_network_g")
    if source:
        target = network.m2p if stage == "reference" else network
        weights = torch.load(source, map_location="cpu", weights_only=True)
        key = opt["path"].get("param_key_g", "params")
        target.load_state_dict(weights[key], strict=True)
    elif stage != "m2p":
        raise ValueError(f"{stage} requires path.pretrain_network_g")
    return network.to(device)


def supervised_step(model, stage, inputs, targets, optimizer, cfg):
    optimizer.zero_grad(set_to_none=True)
    if stage == "m2p":
        prediction = model(inputs)
        kl = inputs.new_zeros(())
    else:
        output = model(inputs)
        prediction = output.sr
        kl = output.kl
    reconstruction = F.l1_loss(prediction, targets)
    loss = reconstruction + cfg.get("vae_kl", 0.0) * kl
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), cfg["grad_clip"], error_if_nonfinite=True
    )
    optimizer.step()
    return {
        "loss": loss.detach(),
        "l1": reconstruction.detach(),
        "vae_kl": kl.detach(),
        "grad_norm": norm,
    }


def validate(opt, runtime, network, ema, snapshots, experiment, step):
    runtime.synchronize()
    if runtime.primary:
        candidate = ema.network if ema.network is not None else network
        training = candidate.training
        candidate.eval()
        # Validation must not advance the training noise stream.
        devices = [runtime.device.index] if runtime.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            values = evaluate(
                candidate,
                opt["datasets"]["val"],
                runtime.device,
                opt["val"],
                m2p=opt["stage"] == "m2p",
            )
        candidate.train(training)
        experiment.write(step, {"val/" + k: v for k, v in values.items()})
        metric = opt["val"].get("best_metric", "psnr")
        if metric in values:
            sign = -1 if metric in ("mae", "sam", "nr_hsiqa") else 1
            snapshots.consider(sign * values[metric])
    runtime.synchronize()


def train(opt):
    stage = opt["stage"]
    if stage not in ("m2p", "reference", "grpo"):
        raise ValueError(stage)
    runtime = Runtime(opt)
    experiment = None
    try:
        cfg = opt["train"]
        root = Path(opt["path"]["experiments_root"]) / opt["name"]
        network = setup(opt, runtime.device)
        model = runtime.wrap(network)
        if stage == "grpo":
            reference = copy.deepcopy(network)
            reward = Reward(device=runtime.device, **opt["reward"])
            policy = GRPO(reference, reward, **cfg["grpo"])
        parameters = [p for p in network.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, **cfg["optim_g"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, cfg["total_iter"], eta_min=cfg["eta_min"]
        )
        ema = MovingAverage(network, cfg["ema_decay"])
        snapshots = Checkpoints(root, opt, runtime, network, ema, optimizer, scheduler)
        if runtime.primary:
            experiment = Experiment(root, opt)
            print(f"Trainable parameters {sum(p.numel() for p in parameters):,}")
        torch.manual_seed(runtime.seed + runtime.rank)
        step = snapshots.resume()
        loader = batches(opt["datasets"]["train"], stage, runtime, step)
        while step < cfg["total_iter"]:
            item = next(loader)
            inputs = item["lq"].to(runtime.device, non_blocking=True)
            lr = optimizer.param_groups[0]["lr"]
            if stage == "grpo":
                logs = policy.optimize(network, model, inputs, optimizer, cfg["grad_clip"])
            else:
                targets = item["gt"].to(runtime.device, non_blocking=True)
                logs = supervised_step(model, stage, inputs, targets, optimizer, cfg)
            scheduler.step()
            ema.update(network)
            step += 1
            last = step == cfg["total_iter"]
            if step == 1 or last or step % opt["logger"]["print_freq"] == 0:
                logs = runtime.average(logs)
                if runtime.primary:
                    experiment.write(step, {"lr": lr, **logs})
            if "val" in opt["datasets"] and (last or step % opt["val"]["val_freq"] == 0):
                validate(opt, runtime, network, ema, snapshots, experiment, step)
            if last or step % opt["logger"]["save_checkpoint_freq"] == 0:
                snapshots.save(step)
    finally:
        if experiment is not None:
            experiment.close()
        runtime.close()


def infer(opt):
    if opt["stage"] != "test":
        raise ValueError("Select a test configuration")
    runtime = Runtime(opt)
    try:
        if runtime.world != 1:
            raise ValueError("Use a single evaluation process")
        net = setup(opt, runtime.device).eval()
        root = Path(opt["path"]["results_root"]) / opt["name"]
        summary = evaluate(net, opt["datasets"]["test"], runtime.device, opt["val"], root)
        print(f"Results saved in {root}", summary)
        return summary
    finally:
        runtime.close()
