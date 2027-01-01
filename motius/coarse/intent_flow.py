"""Experimental 441-D flow. Incompatible with rc1 checkpoints."""

from __future__ import annotations

import torch
from torch import nn

from .flow import Block, Config


class IntentFlow(nn.Module):
    """Joint attention on sparse intent times and a dense noisy motion.

    Times are zero-based frame numbers, including for explicit user events.
    Negative times pad the sparse stream. No track validity or lock channel
    is taken from the author. The optional digit state never feeds the body.
    """

    def __init__(self, cfg=None):
        cfg = Config() if cfg is None else cfg
        super().__init__()
        d, p = cfg.width, cfg.patch
        self.cfg = cfg
        self.motion = nn.Linear(148 * p, d)
        self.sketch = nn.Linear(21, d)
        self.time = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, 6 * d))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.depth))
        self.output = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, p * 147))
        self.hand = nn.Linear(p * 294, d)
        self.detail = Block(cfg)
        self.digits = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, p * 294))
        self.register_buffer(
            "freq", 10000.0 ** (-torch.arange(0, cfg.head, 2).float() / cfg.head)
        )
        self.register_buffer(
            "tfreq", 1000 * 10000.0 ** (-torch.arange(64).float() / 64)
        )
        with torch.no_grad():
            for b in [*self.blocks, self.detail]:
                b.scale_shift[[2, 5]] += 0.2

    def forward(self, z, t, c, clock, valid):
        b, n = valid.shape
        p = self.cfg.patch
        if (
            n % p
            or z.shape != (b, n, 441)
            or t.shape != (b,)
            or valid.dtype != torch.bool
            or clock.ndim != 2
            or clock.size(0) != b
            or c.shape != (*clock.shape, 21)
        ):
            raise ValueError("Incompatible flow dimensions")
        count = n // p
        active = valid.unsqueeze(-1)
        keep = valid.reshape(b, count, p).any(-1)
        seen = clock >= 0
        times = torch.arange(count, device=z.device).float().expand(b, -1)
        # Keep absolute event times on the same scale as motion patches.
        theta = torch.cat([times, clock.clamp_min(0) / p], -1)[..., None] * self.freq
        sin, cos = theta.sin(), theta.cos()
        phase = t[:, None].float() * self.tfreq
        mod = self.time(torch.cat([phase.cos(), phase.sin()], 1)).reshape(b, 6, -1)
        body = torch.cat([z[..., :147].masked_fill(~active, 0), active.to(z.dtype)], -1)
        x = self.motion(body.reshape(b, count, -1))
        control = self.sketch(c.masked_fill(~seen[..., None], 0))
        x = torch.cat([x, control], 1)
        mask = torch.cat([keep, seen], 1)[:, None, None, :]
        for block in self.blocks:
            x = block(x, mod, cos[:, None].to(x.dtype), sin[:, None].to(x.dtype), mask)
        x = x[:, :count]
        hand = self.hand(z[..., 147:].masked_fill(~active, 0).reshape(b, count, -1))
        # Motion positions are identical for all items in the detail branch.
        h = self.detail(
            x + hand,
            mod,
            cos[0, :count].to(x.dtype),
            sin[0, :count].to(x.dtype),
            keep[:, None, None, :],
        )
        result = torch.cat(
            [self.output(x).reshape(b, n, 147), self.digits(h).reshape(b, n, 294)], -1
        )
        return result.float().masked_fill(~active, 0)


def flow_loss(net, target, c, clock, valid, full, *, t, noise):
    """Straight-path x1 loss with an integrated displacement term in metres.

    Input uses m/s and metres. Future normalization must invert these units
    before accumulation. full is ground-truth digit availability, never a
    conditioning feature. Only trailing padding is supported.
    """
    if (
        full.shape != valid.shape
        or full.dtype != torch.bool
        or noise.shape != target.shape
    ):
        raise ValueError("Invalid supervision or noise")
    mask = valid[..., None]
    digits = (valid & full)[..., None]
    clean = target.masked_fill(~mask, 0).clone()
    clean[..., 147:] = clean[..., 147:].masked_fill(~digits, 0)
    z = torch.lerp(noise, clean, t[:, None, None])
    pred = net(z, t, c, clock, valid)
    error = pred - clean

    def mse(a, m):
        return a.masked_fill(~m, 0).square().sum() / (a.size(-1) * m.sum().clamp_min(1))

    velocity = error[..., :2].masked_fill(~mask, 0).clone()
    velocity[:, 0] = 0
    displacement = velocity.cumsum(1) / 30.0
    return (
        mse(error[..., :3], mask)
        + mse(displacement, mask)
        + mse(error[..., 3:147], mask)
        + mse(error[..., 147:], digits)
    )


@torch.no_grad()
def sample(net, noise, c, clock, valid, *, steps=8):
    """Integrate the same x1 flow used in training."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("Expected positive steps")
    z = noise
    for i in range(steps):
        t = z.new_full((len(z),), i / steps)
        x = net(z, t, c, clock, valid)
        z = z + (x - z) / (steps - i)
    return z.masked_fill(~valid[..., None], 0)
