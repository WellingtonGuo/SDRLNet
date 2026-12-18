import os
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


class Runtime:
    """Single-process CPU/CUDA or one torchrun worker per device."""

    def __init__(self, opt):
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.primary = self.rank == 0
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.seed = opt["manual_seed"]
        device = opt["device"]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if self.world > 1 or self.device.index is None:
                self.device = torch.device("cuda", self.local_rank)
            torch.cuda.set_device(self.device)
        if self.world > 1:
            backend = "nccl" if self.device.type == "cuda" and dist.is_nccl_available() else "gloo"
            dist.init_process_group(backend, timeout=timedelta(hours=2))
        torch.manual_seed(self.seed)

    def wrap(self, network):
        if self.world == 1:
            return network
        devices = [self.device.index] if self.device.type == "cuda" else None
        return DistributedDataParallel(
            network, device_ids=devices, broadcast_buffers=False, find_unused_parameters=True
        )

    def average(self, logs):
        keys = sorted(logs)
        values = torch.stack([logs[k].detach().float() for k in keys])
        if self.world > 1:
            dist.all_reduce(values)
            values /= self.world
        return dict(zip(keys, values.cpu().tolist()))

    def synchronize(self):
        if self.world > 1:
            dist.barrier()

    def random_states(self):
        state = {"cpu": torch.get_rng_state()}
        if self.device.type == "cuda":
            state["cuda"] = torch.cuda.get_rng_state(self.device)
        if self.world == 1:
            return [state]
        states = [None] * self.world
        dist.all_gather_object(states, state)
        return states

    def restore_random(self, states):
        if len(states) != self.world:
            raise ValueError("Resume with the same worker count")
        state = states[self.rank]
        torch.set_rng_state(state["cpu"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], self.device)

    def close(self):
        if self.world > 1:
            dist.destroy_process_group()
