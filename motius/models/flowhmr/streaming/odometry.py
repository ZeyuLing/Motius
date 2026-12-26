"""Heading-equivariant causal support velocity fusion. No floor model or reference map."""

import torch
from torch import nn
from torch.nn import functional as F


def shift(x, n):
    n = min(n, x.shape[1])
    return torch.cat([x[:, :1].expand(-1, n, *x.shape[2:]), x[:, :-n]], 1)


def horizontal(x):
    return x[..., ::2]


def observe(x):
    # x [B,T,22,3], metres at 30 Hz, world Y up. Axes are relative to current hips.
    hip = horizontal((x[:, :, 1] - x[:, :, 2]) + 0.12 * (x[:, :, 16] - x[:, :, 17]))
    r = F.normalize(hip, dim=-1)
    M = torch.stack([r, torch.stack([-r[..., 1], r[..., 0]], -1)], -1)
    rel = x - x[:, :, :1]
    p = rel[:, :, [1, 2, 4, 5, 7, 8, 10, 11, 12, 16, 17, 20, 21]]
    pelvis = x[:, :, :1]
    vals = [(horizontal(p) @ M).flatten(-2) * 2, p[..., 1] * 2, pelvis[..., 1]]
    lower = p[:, :, :8]
    for n in (1, 3, 7):
        vel = (lower - shift(lower, n)) * (30 / n)
        feat = torch.cat([(horizontal(vel) @ M).flatten(-2), vel[..., 1]], -1)
        root = horizontal(pelvis - shift(pelvis, n)) * (30 / n)
        vals.extend([feat, (root @ M).squeeze(-2)])
    feet = horizontal(lower[:, :, 4:])
    supports = -(feet - shift(feet, 1)) * 30
    raw = horizontal(pelvis - shift(pelvis, 1)) * 30
    options = torch.cat([raw, supports], -2)
    # Bound horizontal speed without biasing the heading.
    options = options * (6 / options.norm(dim=-1, keepdim=True).clamp_min(6))
    vals.append((raw - supports).norm(dim=-1))
    feat = torch.cat(vals, -1).clamp(-6.0, 6.0)
    return feat, options, M


class SupportVelocity(nn.Module):
    def __init__(self, dim=122, width=96):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(dim, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width)
        )
        self.gru = nn.GRU(width, width, 2, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 7))

    def forward(self, feature, options, M, state=None):
        h, state = self.gru(self.embed(feature.float()), state)
        y = self.out(h)
        weights = torch.softmax(y[..., :5], -1)
        delta = ((0.65 * y[..., 5:].tanh()).unsqueeze(-2) @ M.transpose(-2, -1)).squeeze(-2)
        velocity = (options * weights[..., None]).sum(-2) + delta
        return velocity, weights, state


def integrate(v):
    return F.pad(v[:, 1:].cumsum(1) / 30, (0, 0, 1, 0))


class OnlineOdometry:
    def __init__(self, net):
        self.net = net.eval()
        self.reset()

    def reset(self):
        self.h = None
        self.history = None
        self.sum = None

    @torch.no_grad()
    def step(self, x):
        if x.ndim != 4 or x.shape[1:] != (1, 22, 3):
            raise ValueError("Expected one 22-joint pose per stream")
        if self.history is not None and len(x) != len(self.history):
            raise ValueError("Reset before changing batch size")
        first = self.history is None
        if first:
            self.history = x.expand(-1, 8, -1, -1).clone()
            self.sum = torch.zeros_like(x[:, :, :1, ::2])
        else:
            self.history = torch.cat([self.history[:, 1:], x], 1)
        feat, opt, M = observe(self.history)
        v, _, self.h = self.net(feat[:, -1:], opt[:, -1:], M[:, -1:], self.h)
        if not first:
            self.sum = self.sum + v[:, :, None] / 30
        out = x.clone()
        out[..., ::2] += self.sum - x[:, :, :1, ::2]
        return out
