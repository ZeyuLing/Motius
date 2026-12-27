"""A training objective for motion outside the prescribed wrist, ankle and trunk curves.

Estimate the third differences shared by nearby joints on real, paired motion.
A fast prescribed swing should be allowed to propagate through the elbow and
shoulder. Penalizing the entire third difference would suppress that response.
All vectors use the same hip-relative coordinate system as the flow's FK.
"""

from __future__ import annotations

import torch
from torch import distributed as dist

from .objective import masked

# The four endpoints and trunk axes enter the regression only as predictors.
FREE = (1, 2, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14, 17, 19, 21, 23)


def valid_stencil(valid):
    return valid.unfold(1, 4, 1).all(-1)


def axes(z):
    return torch.cat((z[..., :6], z[..., 24:30]), -1)


def controls(axis, tips):
    # Scale to the order of a limb length, retaining all three components.
    return torch.cat((0.25 * axis.unflatten(-1, (4, 3)), tips), -2)


class Coherence:
    """Robust linear regression shared across XYZ. No changes to the model or sampler."""

    def __init__(self, fk):
        self.fk = fk
        self.free = fk.tips.new_tensor(FREE)
        self.table = None

    def restore(self, table):
        if (
            not isinstance(table, torch.Tensor)
            or table.shape != (len(FREE), 8)
            or table.dtype != torch.float32
            or not torch.isfinite(table).all()
        ):
            raise ValueError(
                "Expected a finite motion coherence table in the checkpoint"
            )
        self.table = table.detach().to(self.free.device).clone()
        return self

    @torch.no_grad()
    def fit(self, bank, *, steps=48, batch=128, frames=128, seed=2085):
        if min(steps, batch) < 1 or frames < 4:
            raise ValueError("Need complete four-frame training stencils")
        device = self.free.device
        gpu = device.type == "cuda"
        rank = dist.get_rank() if dist.is_initialized() else 0
        # Sum over the three coordinate axes, so a constant rotation of the
        # entire batch leaves the solution unchanged.
        moment = torch.zeros(8, 8 + len(FREE), dtype=torch.float64, device=device)
        with torch.random.fork_rng(devices=[device] if gpu else []):
            torch.random.default_generator.manual_seed(seed + rank)
            if gpu:
                torch.cuda.manual_seed(seed + rank)
            for _ in range(steps):
                _, y, valid, _, _ = bank.sample(batch, frames)
                x = self.fk(y)
                obs = controls(axes(y), x.index_select(-2, self.fk.tips))
                seq = torch.cat((obs, x.index_select(-2, self.free)), -2)
                d = seq.diff(n=3, dim=1)
                # Bound the contribution of cuts and extremely fast plays.
                scale = 1.0 / (0.012**2 + d.square().sum(-1).mean(-1))
                w = valid_stencil(valid) * scale
                g = (
                    (d[..., :8, :] * w[..., None, None])
                    .transpose(-1, -2)
                    .reshape(-1, 8)
                )
                moment += g.T @ d.transpose(-1, -2).reshape(-1, moment.shape[1])
        if dist.is_initialized():
            dist.all_reduce(moment)
        if not torch.isfinite(moment).all() or moment[:, :8].trace() <= 0:
            raise ValueError("No valid moving stencils for calibration")
        gram = moment[:, :8]
        ridge = gram.trace() * 0.001 / 8
        self.table = (
            torch.linalg.solve(
                gram + ridge * torch.eye(8, device=device), moment[:, 8:]
            )
            .T.float()
            .contiguous()
        )
        return self

    def cost(self, positions, c, valid):
        if self.table is None:
            raise ValueError("Fit coherence on paired training crops first")
        if positions.shape[1] < 4:
            return positions.sum() * 0.0
        obs = controls(c[..., 5:17], c[..., 17:29].unflatten(-1, (4, 3)))
        # Never backpropagate into a target or discourage motion in a channel
        # explicitly authored by the user. Detailed stencils are supervised
        # by the caller's bend and orientation objectives instead.
        allowed = valid & (c[..., 41:].abs().sum(-1) == 0)
        residual = positions.index_select(-2, self.free) - self.table @ obs.detach()
        d = residual.diff(n=3, dim=1)
        robust = (d.square().sum(-1) + 0.002**2).sqrt() - 0.002
        return masked(robust.mean(-1), valid_stencil(allowed))
