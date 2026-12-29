"""Coupled weak supervision from two executions of the same upper-body tracks."""

import numpy as np
import torch

from .compact import rows
from .objective import masked


class UpperPairs:
    """One common timeline, two leg programs, identical root-relative arm controls.

    Each pair shares a crop, Gaussian noise and integration time. The two paths
    subsequently evolve under their own conditioning. No edit flag, embedding or
    additional network input is used at inference time.
    """

    def __init__(self, bank):
        if bank is None or bank.other is None or bank.fraction != 0.5:
            raise ValueError("Expected two equally sized halves of a draft batch")
        other = bank.other
        if not np.array_equal(bank.keys, other.keys) or not torch.equal(
            bank.sizes, other.sizes
        ):
            raise ValueError("Paired drafts require identical ordered keys and clocks")
        # In the actor's heading frame, remove the pelvis translation from
        # wrist velocities. Absolute velocities can change under locomotion.
        for first in range(0, len(bank.x), 65536):
            s = slice(first, first + 65536)

            def upper(x):
                return torch.cat(
                    (
                        x[:, 5:23],
                        x[:, 29:35] - x[:, 1:4].repeat(1, 2),
                        x[:, 41:47],
                        x[:, 53:71],
                    ),
                    -1,
                )

            if not torch.allclose(
                upper(rows(bank.x, s)), upper(rows(other.x, s)), rtol=0.0, atol=2.0e-5
            ):
                raise ValueError(
                    "Inconsistent torso or arm controls on paired timelines"
                )
        self.bank = bank

    def sample(self, batch, frames, *, ground=False):
        if batch < 2 or batch % 2:
            raise ValueError("Upper-body pairs require a positive even batch")
        n = batch // 2
        bank = self.bank
        device = bank.x.device
        row = torch.randint(len(bank.sizes), (n,), device=device)
        x, valid, times = bank.at(row, frames, ground=ground)
        return self.join(x, valid, row, times, ground=ground)

    def join(self, x, valid, row, times, *, ground=False):
        """Replay the same draft crop in the alternate lower-body execution."""
        other = self.bank.other
        idx = other.start[row, None] + torch.minimum(times, other.sizes[row, None] - 1)
        y = rows(other.x, idx)
        if ground:
            if other.ground is None:
                raise ValueError("Missing ground targets in the second draft bank")
            y = torch.cat((y, other.ground[idx]), dim=-1)
        return torch.cat((x, y)), torch.cat((valid, valid))


def share(z, t):
    a, b = z[: len(z) // 2], t[: len(t) // 2]
    return torch.cat((a, a)), torch.cat((b, b))


def upper_cost(positions, world, valid):
    """Regularize only the common torso and arm motion, in heading space."""
    n = positions.shape[0] // 2
    active = valid[:n] & valid[n:]

    def distance(v, gate, eps):
        d = (v.square().sum(-1) + eps**2).sqrt() - eps
        return masked(d.mean(-1), gate)

    delta = positions[:n, :, 1:16] - positions[n:, :, 1:16]
    rotation = world[:n, :, 1:16] - world[n:, :, 1:16]
    pose = distance(delta, active, 0.002)
    motion = distance(delta.diff(dim=1), active[:, 1:] & active[:, :-1], 0.001)
    angle = distance(rotation.flatten(-2), active, 0.01)
    return pose + 0.8 * motion + 0.035 * angle
