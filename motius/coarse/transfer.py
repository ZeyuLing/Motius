"""Use a paired motion only on the unobserved freedoms of agreeing limbs.

The clock, reference and reliability weights exist in the training loss only.
A generated program always runs through the unchanged coarse interface. No
source wrist or ankle position is used as the target of an independent draft.
"""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F

from .objective import masked, project6
from .program import CONDITION


class Phases:
    """Read the strictly monotone mapping produced by coarse.join.

    Locate each source on the owning rank and sample its real body rotations
    directly from the paired frame bank. The device-resident overhead per
    program is a clock and two integer indices.
    """

    def __init__(self, path, bank, drafts, source_sha, draft_sha):
        device = drafts.x.device
        with np.load(path, allow_pickle=False) as z:
            stamp = json.loads(z["provenance"].item())
            if (
                stamp["source"] != source_sha
                or stamp["drafts"] != draft_sha
                or stamp["split"] != "train"
            ):
                raise ValueError("Phase archive does not describe these training pairs")
            keys, sizes, lengths, phase = (
                z["keys"],
                z["sizes"],
                z["lengths"],
                z["phase"],
            )
        if (
            not np.array_equal(keys, drafts.keys)
            or not np.array_equal(sizes, drafts.sizes.cpu().numpy())
            or lengths.shape != sizes.shape
            or np.any(lengths < 2)
            or phase.shape != (len(keys), stamp["count"])
            or phase.shape[1] < 3
            or not np.isfinite(phase).all()
            or (np.diff(phase, axis=-1) <= 0).any()
            or np.any(phase[:, 0] != 0)
            or np.any(phase[:, -1] != phase.shape[1] - 1)
        ):
            raise ValueError("Missing, permuted or nonmonotone phase data")
        indices = {k: i for i, k in enumerate(bank.keys)}
        src = np.array([indices.get(k, -1) for k in keys])
        self.rows = torch.as_tensor(np.flatnonzero(src >= 0), device=device)
        if not len(self.rows) or (not bank.sharded and len(self.rows) != len(keys)):
            raise ValueError(
                "No matching training clips on this rank or invalid source split"
            )
        self.sources = bank.table[torch.as_tensor(src.clip(min=0), device=device), :2]
        if not torch.equal(
            self.sources[self.rows, 1],
            torch.as_tensor(lengths, device=device)[self.rows],
        ):
            raise ValueError("Changed motion boundaries")
        self.grid = torch.as_tensor(phase, device=device, dtype=torch.float32)
        self.bank = bank
        self.drafts = drafts

    def aligned(self, row, times):
        size = self.drafts.sizes[row, None]
        idx = torch.minimum(times, size - 1)
        n = self.grid.shape[1] - 1
        col = (idx.float() * n / (size - 1)).clamp(0.0, float(n))
        lo = col.long().clamp(max=n - 1)
        v = self.grid[row[:, None], lo]
        w = self.grid[row[:, None], lo + 1]
        start, length = self.sources[row].unbind(-1)
        phase = (torch.lerp(v, w, col - lo) / n).clamp(0, 1)
        pos = phase * (length[:, None] - 1)
        j = torch.minimum(pos.long(), length[:, None] - 2)
        first = start[:, None] + j
        x = self.bank.x[first, 0].float()
        y = self.bank.x[first + 1, 0].float()
        return torch.lerp(x, y, (pos - j)[..., None])

    def sample(self, batch, frames, *, ground=False):
        drafts = self.drafts
        count = drafts.primary_count(batch)
        row = self.rows[
            torch.randint(len(self.rows), (count,), device=self.rows.device)
        ]
        c, mask, times = drafts.at(row, frames, ground=ground)
        truth = self.aligned(row, times)
        if count != batch:
            x, keep = drafts.other.batch(batch - count, frames, ground=ground)
            c, mask = torch.cat((c, x)), torch.cat((mask, keep))
        return c, mask, truth


def length(x):
    return (x.square().sum(-1) + 1.0e-10).sqrt()


def normalize(x):
    return F.normalize(x, dim=-1, eps=1.0e-5)


def dot(x, y):
    return (x * y).sum(-1, keepdim=True)


def projected(x, y):
    return x - dot(x, y) * y


def residual_loss(positions, world, c, active, source, fk):
    """Transfer elbow/knee swivel and distal attitude in each moving frame.

    Rotate the source around its observed anchor to follow the draft's new
    reach direction. Source swing planes survive small edits. Degenerate
    straight limbs, antipodal turns and unmatched gestures lose their weight.
    This term supplies neither a target reach nor a target flexion angle.
    """
    n = len(source)
    positions, world, c, active = positions[:n], world[:n], c[:n], active[:n]
    tips = fk.tips
    bends = tips - 1
    bases = tips - 2
    with torch.no_grad():
        original = source[..., CONDITION:]
        before = project6(original.unflatten(-1, (24, 6)))
        x = fk(original)
        torso = project6(c[..., 5:17].unflatten(-1, (2, 6)))
        # Hands follow the chest. Legs follow the pelvis.
        d = torch.stack(
            (
                torso[..., 1, :, :] @ before[..., 4, :, :].transpose(-2, -1),
                torso[..., 0, :, :] @ before[..., 0, :, :].transpose(-2, -1),
            ),
            dim=-3,
        )
        rot = d.repeat_interleave(2, dim=-3)

        def rotate(y):
            return (rot * y.unsqueeze(-2)).sum(-1)

        a = x.index_select(-2, bases)
        b = x.index_select(-2, bends)
        w = x.index_select(-2, tips)
        reach = rotate(w - a)
        target = c[..., 17:29].unflatten(-1, (4, 3))
        vec = target - positions.index_select(-2, bases).detach()
        old, new = normalize(reach), normalize(vec)
        change = length(reach - vec)
        oldpole = projected(rotate(b - a), old)
        # Parallel transport along the shortest great-circle arc.
        den = 1.0 + dot(old, new)
        pole = normalize(
            oldpole - dot(oldpole, new) * (old + new) / den.clamp(min=0.05)
        )
        axis = rot @ before.index_select(-3, tips)
        # A bounded scale in metres. Loss remains small when only a tiny
        # portion of a batch is related, even on a mismatched population.
        mass = (1.0 - (change / 0.155).square()).clamp(0.0, 1.0).square()
        mass *= ((den.squeeze(-1) - 0.1) / 0.3).clamp(0.0, 1.0)
        height = abs(c[..., 0] - source[..., 0])
        mass *= (1.0 - (height / 0.16).square()).clamp(0.0, 1.0)[..., None]
        mass *= active[..., None]
        mass *= c[..., 53:].unflatten(-1, (5, 6))[..., 1:, :].abs().sum(-1) == 0
        weight = mass * ((length(oldpole) - 0.015) / 0.065).clamp(0.0, 1.0)
        weight *= c[..., 41:53].unflatten(-1, (4, 3)).abs().sum(-1) == 0
    arm = positions.index_select(-2, bends) - positions.index_select(-2, bases)
    pred = projected(arm, new)
    # Soften the normalization near full extension.
    diff = pred / length(pred).clamp(min=0.025)[..., None] - pole
    phase = diff.square().sum(-1) * weight
    angle = (world.index_select(-3, tips) - axis).square().sum((-2, -1)) * mass
    loss = masked((0.034 * phase + 0.014 * angle).mean(-1), active)
    support = masked(mass.mean(-1), active)
    return loss, support
