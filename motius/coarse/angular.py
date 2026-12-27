"""A training-only angular prior measured on paired motion.

Estimate upper quantiles of local joint speed and of the change in that
speed's rotation matrix, conditional on displacement of the corresponding
program tracks. Compare the denoised pose to these envelopes on *unpaired*
programs. There are no learned parameters, test-time inputs or sampling
passes. Deliberately fast limb cues use a different empirical population
from near-static holds.
"""

from __future__ import annotations

import torch

from .objective import masked, project6


def dynamics(world, parents):
    """[B,T,24,3,3] globals -> [B,T-2,23,2] local rotation chord distances.

    Root yaw cancels. One channel measures the average step size. The other
    measures changes of the relative rotation, including reversals.
    """
    parent = world.index_select(-3, parents[1:])
    local = parent.transpose(-1, -2) @ world[..., 1:, :, :]
    step = local[:, :-1].transpose(-1, -2) @ local[:, 1:]

    def length(x):
        return (x.square().sum((-1, -2)) * 0.5 + 1.0e-10).sqrt()

    speed = length(local.diff(dim=1))
    return torch.stack(
        ((speed[:, 1:] + speed[:, :-1]) * 0.5, length(step.diff(dim=1))), -1
    )


class Envelope:
    bins = 16
    resolution = 500
    samples = 1001

    def __init__(self, parents):
        self.parents = parents
        # 0 = trunk frames; 1,2,3,4 = left/right wrist, left/right ankle.
        self.limbs = parents.new_tensor([0] * 7 + [2] * 4 + [1] * 4 + [4] * 4 + [3] * 4)
        self.order = torch.arange(23, device=parents.device)
        self.by_joint = self.order[:, None] * self.bins * 2 + parents.new_tensor([0, 1])
        self.table = None

    def groups(self, c):
        # The two rotation columns act like virtual endpoints on a short bone.
        frames = c[..., 5:17].unflatten(-1, (4, 3)) * 0.25
        controls = c[..., 17:29].unflatten(-1, (4, 3))
        length = torch.cat((frames, controls), -2).diff(dim=1).norm(dim=-1)
        speed = torch.maximum(length[:, 1:], length[:, :-1])
        scale = torch.cat((speed[..., :4].amax(-1, keepdim=True), speed[..., 4:]), -1)
        # Increasing, half-octave bins. Quantiles use the same function at fit and train time.
        groups = (2 * torch.log2(scale / 0.002 + 1.0)).long().clamp_max(self.bins - 1)
        return groups.index_select(-1, self.limbs)

    @torch.no_grad()
    def fit(self, bank, *, quantile=0.99, steps=64, batch=128, frames=128, seed=915):
        """Use training crops only, once before optimization. Preserve the run's RNG."""
        if not 0.5 < quantile < 1 or steps < 1 or batch < 1 or frames < 3:
            raise ValueError("Invalid angular calibration")
        device = self.parents.device
        gpu = device.type == "cuda"
        counts = torch.zeros(
            23 * self.bins * 2 * self.samples, device=device, dtype=torch.int64
        )
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        with torch.random.fork_rng(devices=[device] if gpu else []):
            # Seed only the generators forked on this rank.
            torch.random.default_generator.manual_seed(seed + rank)
            if gpu:
                torch.cuda.manual_seed(seed + rank)
            for _ in range(steps):
                c, y, valid, _, _ = bank.sample(batch, frames)
                world = project6(y[..., :144].unflatten(-1, (24, 6)))
                value = dynamics(world, self.parents)
                index = self.by_joint + 2 * self.groups(c)[..., None]
                col = (self.resolution * value).long().clamp(0, self.samples - 1)
                rows = (index * self.samples + col).flatten()
                valid = valid.unfold(1, 3, 1).all(-1)
                counts.scatter_add_(
                    0, rows, valid[..., None, None].expand_as(col).reshape(-1).long()
                )
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(counts)
        hist = counts.reshape(23, self.bins, 2, self.samples)
        cdf = hist.cumsum(-1)
        total = cdf[..., -1]
        if not torch.any(total > 0):
            raise ValueError("No valid training windows")
        # Pool neighboring bins until rare events have enough support.
        # Keep the empirical thresholds monotone to avoid tightening on a faster action.
        for radius in (1, 2, 4, 8, 16):
            index = torch.arange(self.bins, device=device)
            near = (index[:, None] - index).abs() <= radius
            dense = near.float() @ hist.float().flatten(-2)
            dense = dense.reshape_as(hist).cumsum(-1)
            rare = cdf[..., -1:] < 256
            cdf = torch.where(rare, dense, cdf)
        lookup = (cdf < quantile * cdf[..., -1:]).sum(-1)
        self.table = (lookup.cummax(1).values.float() + 1.0) / self.resolution
        return self

    def cost(self, world, c, valid):
        if self.table is None:
            raise ValueError("Fit the empirical envelope first")
        bins = self.groups(c)
        ceiling = self.table[self.order, bins]
        excess = (dynamics(world, self.parents) - ceiling).relu()
        return masked(excess.square().sum(-1).mean(-1), valid.unfold(1, 3, 1).all(-1))
