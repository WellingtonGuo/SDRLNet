"""Distributed input sharding with iteration-based resume."""

import torch
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler

from .msi import MSIDataset


def batches(options, stage, runtime, step):
    cfg = dict(options)
    workers = cfg.pop("num_worker_per_gpu")
    batch_size = cfg.pop("batch_size_per_gpu")
    sources = cfg.pop("sources", [{}])
    datasets = []
    for i, source in enumerate(sources):
        kwargs = {**cfg, **source}
        kwargs.setdefault("seed", runtime.seed + i * 100003)
        datasets.append(MSIDataset(stage=stage, **kwargs))
    dataset = ConcatDataset(datasets)
    sampler = DistributedSampler(
        dataset, runtime.world, runtime.rank, shuffle=True, seed=runtime.seed, drop_last=False
    )
    generator = torch.Generator().manual_seed(runtime.seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        pin_memory=runtime.device.type == "cuda",
        generator=generator,
        drop_last=True,
    )
    if not len(loader):
        raise ValueError("Dataset too small for the configured batch size")
    epoch, offset = divmod(step, len(loader))
    while True:
        sampler.set_epoch(epoch)
        for source in datasets:
            source.epoch = epoch
        for index, batch in enumerate(loader):
            if index >= offset:
                yield batch
        epoch += 1
        offset = 0
