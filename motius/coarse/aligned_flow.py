"""A local decoder for sparse intent, shared by paired and unpaired batches."""

import torch
from torch import nn

from .intent_flow import IntentFlow


def align(c, clock, length):
    """Piecewise linear features; padding is a suffix, first key at zero."""
    b, k = clock.shape
    index = torch.arange(length, device=c.device).expand(b, -1).contiguous()
    knots = clock.masked_fill(clock < 0, length + 1)
    hi = torch.searchsorted(knots, index)
    hi = torch.minimum(hi, ((clock >= 0).sum(1, keepdim=True) - 1).clamp_min(0))
    lo = (hi - 1).clamp_min(0)
    i = torch.arange(b, device=c.device)[:, None]
    t = knots[i, lo]
    alpha = ((index - t) / (knots[i, hi] - t).clamp_min(1)).clamp(0, 1)
    x = c.masked_fill((clock < 0)[..., None], 0)
    return torch.lerp(x[i, lo], x[i, hi], alpha[..., None].to(x.dtype))


class AlignedFlow(IntentFlow):
    """Predict a learned residual from local features, then share predictions
    across neighboring frames before each solver step. No copied root path.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        d = cfg.width
        self.adapter = nn.Sequential(
            nn.Linear(21 + 147, d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, 147),
        )
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        axis = torch.arange(-4, 5, dtype=torch.float32)
        self.register_buffer("window", (-0.5 * (axis / 1.35) ** 2).softmax(0))

    def forward(self, z, t, c, clock, valid):
        pred = super().forward(z, t, c, clock, valid)
        local = align(c, clock, z.size(1))
        y = pred[..., :147]
        y = y + self.adapter(torch.cat((local, y), -1))
        active = valid[..., None]

        def blur(a):
            b, n, d = a.shape
            f = a.transpose(1, 2).reshape(b * d, 1, n)
            return (
                torch.nn.functional.conv1d(f, self.window[None, None], padding=4)
                .reshape(b, d, n)
                .transpose(1, 2)
            )

        y = blur(y.masked_fill(~active, 0)) / blur(active.float()).clamp_min(0.01)
        return torch.cat([y.masked_fill(~active, 0), pred[..., 147:]], -1).float()
