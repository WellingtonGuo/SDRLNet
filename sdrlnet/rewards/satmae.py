"""Frozen SatMAE patch encoder supporting single and grouped projections.

For grouped checkpoints use the group containing the three visible bands
and near infrared. Preserve its learned channel and spatial embeddings.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, d = x.shape
        packed = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(b, n, d))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class EncoderBlock(nn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = FeedForward(dim, hidden)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


def select_projection(state, group, indices):
    grouped = "channel_embed" in state
    prefix = f"patch_embed.{group}.proj" if grouped else "patch_embed.proj"
    weight, bias = state[prefix + ".weight"], state[prefix + ".bias"]
    if indices is not None:
        if len(indices) != 4:
            raise ValueError("Provide four projection indices in RGB-NIR order")
        weight = weight[:, indices]
    elif weight.size(1) == 3:
        weight = 0.75 * torch.cat((weight, weight.mean(1, keepdim=True)), dim=1)
    if weight.size(1) != 4:
        raise ValueError("Multiband patch projection requires four band_indices")
    position = state["pos_embed"][:, 1:]
    if grouped:
        channel = state["channel_embed"][:, group : group + 1]
        position = torch.cat((position, channel.expand(-1, position.size(1), -1)), dim=2)
    return weight, bias, position


class SatMAE(nn.Module):
    def __init__(
        self,
        path,
        image_size=224,
        heads=None,
        group=0,
        band_indices=None,
        mean=(0.485, 0.456, 0.406, 0.45),
        std=(0.229, 0.224, 0.225, 0.225),
    ):
        super().__init__()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        weights = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
        state = {k.removeprefix("module.").removeprefix("encoder."): v for k, v in weights.items()}
        weight, bias, position = select_projection(state, group, band_indices)
        dim, _, patch, other = weight.shape
        heads = heads or dim // 64
        if patch != other or image_size % patch or not heads or dim % heads:
            raise ValueError("Invalid patch size, image size or head count")
        self.size = image_size
        self.grid = image_size // patch
        self.register_buffer("center", torch.tensor(mean).view(1, 4, 1, 1))
        self.register_buffer("scale", torch.tensor(std).view(1, 4, 1, 1))
        self.register_buffer("position", self.interpolate(position.float()))
        self.register_buffer("cls_token", state["cls_token"].float())
        self.projection = nn.Conv2d(4, dim, patch, stride=patch)
        self.projection.load_state_dict({"weight": weight, "bias": bias})
        depth = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
        hidden = state["blocks.0.mlp.fc1.weight"].size(0)
        self.blocks = nn.Sequential(*(EncoderBlock(dim, heads, hidden) for _ in range(depth)))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        for name, module in (("blocks", self.blocks), ("norm", self.norm)):
            module.load_state_dict({key: state[f"{name}.{key}"] for key in module.state_dict()})
        self.eval().requires_grad_(False)

    def interpolate(self, position):
        grid = math.isqrt(position.size(1))
        if grid**2 != position.size(1):
            raise ValueError("Expected square patch grid")
        patches = position.transpose(1, 2).reshape(1, -1, grid, grid)
        patches = F.interpolate(
            patches, (self.grid, self.grid), mode="bicubic", align_corners=False
        )
        return patches.flatten(2).transpose(1, 2)

    def forward(self, msi):
        x = F.interpolate(msi, (self.size, self.size), mode="bicubic", align_corners=False)
        patches = self.projection((x - self.center) / self.scale)
        tokens = patches.flatten(2).transpose(1, 2) + self.position
        cls = self.cls_token.expand(x.size(0), -1, -1)
        encoded = self.norm(self.blocks(torch.cat((cls, tokens), dim=1)))
        return encoded[:, 1:].transpose(1, 2).reshape_as(patches)
