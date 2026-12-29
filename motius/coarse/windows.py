"""Two natural windows of an authored performance, coupled in real clip time."""

from __future__ import annotations

import torch

from .compact import rows
from .objective import masked


def partner(start, last, displacement):
    """Uniform starts remain uniform when reflected in consecutive blocks."""
    left = (start // (displacement + 1)) * (displacement + 1)
    right = torch.minimum(last, left + displacement)
    return left + right - start


def align(x, index):
    return x.gather(1, index.reshape(index.shape + (1,) * (x.ndim - 2)).expand_as(x))


class WindowPairs:
    """One bank, two legal starts, one noise field over their shared frames.

    A short motion gets another draw from the short population. Both marginals
    are the original author's distribution, even in the absence of long motions.
    """

    def __init__(self, bank, frames, overlap):
        if bank is None or bank.other is not None or not 0 < overlap < frames:
            raise ValueError("Use one draft bank and a partial overlap")
        self.bank = bank
        self.frames = frames
        self.displacement = frames - overlap
        self.short = torch.nonzero(bank.sizes <= frames).flatten()

    def draw(self, batch, frames, *, ground):
        if frames != self.frames or batch < 2 or batch % 2:
            raise ValueError("Provide an even batch at the configured duration")
        b = self.bank
        device = b.x.device
        row = torch.randint(len(b.sizes), (batch // 2,), device=device)
        x, valid, t = b.at(row, frames, ground=ground)
        start = t[:, :1]
        last = (b.sizes[row, None] - frames).clamp_min(0)
        dest = partner(start, last, self.displacement)
        other = row
        if self.short.numel():
            alt = self.short[torch.randint(len(self.short), row.shape, device=device)]
            other = torch.where(last[:, 0] == 0, alt, row)
        times = dest + torch.arange(frames, device=device)
        size = b.sizes[other, None]
        select = b.start[other, None] + torch.minimum(times, size - 1)
        y = rows(b.x, select)
        if ground:
            y = torch.cat([y, b.ground[select]], -1)
        # Absolute times on the right mapped to positions in the left.
        ix = times - start
        active = (ix >= 0) & (ix < frames) & (start != dest)
        return (
            torch.cat((x, y)),
            torch.cat((valid, times < size)),
            (ix.clamp(0, frames - 1), active),
        )


def common_noise(z, t, mapping):
    index, active = mapping
    a, b = z.chunk(2)
    left, right = t.chunk(2)
    return torch.cat(
        [a, torch.where(active[..., None], align(a, index), b)]
    ), torch.cat([left, torch.where(active.any(1), left, right)])


def shared_pose(positions, world, mapping):
    index, active = mapping

    def error(v):
        a, b = v.chunk(2)
        return align(a, index) - b

    def mean(x, m, eps):
        d = (x.square().sum(-1) + eps**2).sqrt() - eps
        return masked(d.mean(-1), m)

    delta = error(positions)
    rotation = error(world).flatten(-2)
    v = active[:, 1:] & active[:, :-1]
    return (
        mean(delta, active, 0.002)
        + 0.8 * mean(delta.diff(dim=1), v, 0.001)
        + 0.035 * mean(rotation, active, 0.01)
    )
