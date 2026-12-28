"""One temporal transformer, with a one-way readout for partially labelled joints."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .program import CONDITION

BODY_DIM = 24 * 6
STATE = 73 * 6
EXTRA_DIM = STATE - BODY_DIM
OPTIONAL = 41


@dataclass(frozen=True)
class Config:
    width: int = 384
    depth: int = 10
    head: int = 64
    patch: int = 2
    expansion: int = 4
    moving_frames: bool = False

    def __post_init__(self):
        if (
            self.width % self.head
            or self.head % 2
            or min(self.patch, self.depth, self.width) < 1
        ):
            raise ValueError("Invalid attention or temporal patch dimensions")


def standardize(c, stats):
    x = ((c - stats["cm"]) / stats["cs"]).clamp(-8, 8)
    # Zero is an absent optional track. A rotation is present even when
    # some of its individual components happen to be exactly zero.
    b = c[..., 41:53].unflatten(-1, (4, 3)).abs().sum(-1, keepdim=True) > 0
    f = c[..., 53:].unflatten(-1, (5, 6)).abs().sum(-1, keepdim=True) > 0
    return torch.cat(
        [
            x[..., :41],
            (x[..., 41:53].unflatten(-1, (4, 3)) * b).flatten(-2),
            (x[..., 53:].unflatten(-1, (5, 6)) * f).flatten(-2),
        ],
        dim=-1,
    )


def context(c, valid):
    """Order-independent statistics of this program, reused across all windows."""
    w = valid.unsqueeze(-1).to(c.dtype)
    w = w / w.sum(1, keepdim=True).clamp(min=1)
    mean = (c * w).sum(1)
    var = (c.square() * w).sum(1) - mean.square()
    return torch.cat([mean, var.clamp(min=1e-5).sqrt()], 1)


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.head = cfg.head
        self.scale_shift = nn.Parameter(torch.randn(6, d) / math.sqrt(d))
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.Linear(d, d * cfg.expansion),
            nn.GELU(approximate="tanh"),
            nn.Linear(d * cfg.expansion, d),
        )
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)

    def forward(self, x, mod, cos, sin, mask):
        b, n, d = x.shape
        sa, ba, ga, sf, bf, gf = (mod + self.scale_shift.to(x.dtype)).chunk(6, dim=1)
        q, k, v = (
            self.qkv(self.norm(x) * (1 + sa) + ba)
            .reshape(b, n, 3, -1, self.head)
            .unbind(2)
        )
        q = F.rms_norm(q.transpose(1, 2), (self.head,), eps=1e-6)
        k = F.rms_norm(k.transpose(1, 2), (self.head,), eps=1e-6)
        a = F.scaled_dot_product_attention(
            rotate(q, cos, sin), rotate(k, cos, sin), v.transpose(1, 2), attn_mask=mask
        )
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, d)) * ga
        return x + self.ff(self.norm(x) * (1 + sf) + bf) * gf


class MotionFlow(nn.Module):
    """Predict x1 on the straight path (1-t)*noise+t*data.

    Body prediction has no edge from the extra-joint input. Missing hand data
    therefore cannot leak the provenance of examples into the body model.
    """

    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        d, p = cfg.width, cfg.patch
        self.input = nn.Linear(p * (BODY_DIM + CONDITION + 2), d)
        self.time = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.pool = nn.Linear(2 * CONDITION, d)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(d)
        self.body = nn.Linear(d, p * BODY_DIM)
        self.extra_input = nn.Linear(p * EXTRA_DIM, d)
        self.extra_block = Block(cfg)
        self.extra = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, p * EXTRA_DIM))
        self.register_buffer(
            "freq", 10000.0 ** (-torch.arange(0, cfg.head, 2).float() / cfg.head)
        )
        self.register_buffer(
            "tfreq", 1000 * 10000.0 ** (-torch.arange(64).float() / 64)
        )
        for layer in (self.body, self.extra[-1]):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.mod[1].weight, std=0.01)
        # Nonzero initial gates allow signal through all blocks on step one.
        for block in [*self.blocks, self.extra_block]:
            with torch.no_grad():
                block.scale_shift[[2, 5]] += 0.2

    def forward(self, z, t, c, valid, known, pooled=None, *, reference=None):
        # z [B,T,438], t [B], c [B,T,83], valid and known [B,T].
        batch, frames = valid.shape
        p = self.cfg.patch
        if frames % p != 0:
            raise ValueError("Pad temporal length to a patch multiple")
        n = frames // p
        status = torch.stack((valid, known), -1).float()
        obs = torch.cat((z[..., :BODY_DIM], c, status), dim=-1)
        x = self.input((obs * valid.unsqueeze(-1)).reshape(batch, n, -1))
        phase = t[:, None].float() * self.tfreq
        te = self.time(torch.cat([phase.cos(), phase.sin()], -1))
        pooled = context(c, valid) if pooled is None else pooled
        mod = self.mod(te + self.pool(pooled)).reshape(batch, 6, -1)
        theta = torch.arange(n, device=x.device)[:, None] * self.freq
        cos, sin = theta.cos().to(x.dtype), theta.sin().to(x.dtype)
        mask = valid.reshape(batch, 1, 1, n, p).any(-1)
        for block in self.blocks:
            x = block(x, mod, cos, sin, mask)
        x = self.norm(x)
        body = self.body(x).reshape(batch, frames, BODY_DIM)
        fingers = (z[..., BODY_DIM:STATE] * valid.unsqueeze(-1)).reshape(batch, n, -1)
        h = self.extra_block(x + self.extra_input(fingers), mod, cos, sin, mask)
        extra = self.extra(h).reshape(batch, frames, EXTRA_DIM)
        if reference is None:
            return torch.cat((body, extra), -1).float()
        # A second local readout can evolve on its own flow path. Neither
        # readout feeds its inputs back into the body transformer.
        z_ref = (z[..., STATE:] * valid.unsqueeze(-1)).reshape(batch, n, -1)
        ref = reference["extra_block"](
            x + reference["extra_input"](z_ref), mod, cos, sin, mask
        )
        base = reference["extra"](ref).reshape(batch, frames, EXTRA_DIM)
        return torch.cat((body, extra, base), -1).float()
