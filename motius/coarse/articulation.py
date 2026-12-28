"""Learn how much the head, hands and feet turn, without frame correspondence.

The writer and the recording are different performances of one caption.
Only finite differences within each performance are compared. No measured
pose, phase or action descriptor is exposed to the flow during inference.
"""

import numpy as np
import torch

from .kinematics import FACING
from .objective import masked, project6
from .program import CONDITION

LAGS = (1, 5, 12)


def amplitude(ends, valid):
    """Log mean chord magnitudes per effector, measured in the heading frame.

    Left and right multiplication by fixed rotations leave this statistic
    unchanged. Do not average across articulations or compare signed angles.
    """
    x = ends.flatten(-2)
    metrics, masks = [], []
    for lag in LAGS:
        active = valid[:, lag:] & valid[:, :-lag]
        delta = x[:, lag:] - x[:, :-lag]
        # A chord divided by sqrt(2) equals twice the sine of the half-angle.
        power = (0.5 * delta.square().sum(-1) + 1.0e-8).sqrt()
        length = active.sum(1)
        avg = (power * active[..., None]).sum(1) / length.clamp(min=1)[:, None]
        metrics.append((avg + 0.015 * lag**0.5).log())
        masks.append(length >= 2)
    return torch.stack(metrics, 1), torch.stack(masks, 1)


class References:
    def __init__(self, bank, drafts, *, shuffle=False):
        if bank is None or drafts is None:
            raise ValueError("Articulation needs measured and written performances")
        lookup = {key: i for i, key in enumerate(bank.keys)}
        if len(lookup) != len(bank.keys):
            raise ValueError("Duplicate measured keys")
        self.drafts = drafts
        self.frames = bank.x
        self.joints = torch.tensor(FACING, device=bank.x.device)
        self.mapping = []
        groups = [drafts] if drafts.other is None else [drafts, drafts.other]
        for source in groups:
            if bank.x.device != source.x.device or bank.x.shape[-1] != CONDITION + 144:
                raise ValueError("Incompatible training banks")
            idx = np.array([lookup.get(k, -1) for k in source.keys])
            rows = np.flatnonzero(idx >= 0)
            if not len(rows) or (len(rows) != len(idx) and not bank.sharded):
                raise ValueError("Missing training references on this rank")
            src = idx[rows]
            if shuffle:
                # Deterministic within-domain derangement. Leave the RNG for
                # the paired flow objective and its negative control identical.
                labels = (
                    bank.table[torch.as_tensor(src, device=bank.table.device), 3]
                    .cpu()
                    .numpy()
                )
                rng = np.random.default_rng(90105)
                for domain in np.unique(labels):
                    order = rng.permutation(np.flatnonzero(labels == domain))
                    if len(order) < 2:
                        raise ValueError(
                            "Shuffling needs two reference clips per domain on this rank"
                        )
                    src[order] = src[np.roll(order, 1)]
            device = source.x.device
            self.mapping.append(
                (
                    torch.as_tensor(rows, device=device),
                    bank.table[torch.as_tensor(src, device=device), :2],
                )
            )

    @torch.no_grad()
    def sample(self, batch, frames, *, ground=False, pairs=None):
        if pairs is not None and (
            pairs.bank is not self.drafts or batch < 2 or batch % 2
        ):
            raise ValueError("Coupled references require an even paired batch")
        # The two executions use the same row and fractional crop, even
        # in the within-domain shuffle control. This also preserves the
        # random number stream of the unmodified edit objective.
        count = self.drafts.primary_count(batch)
        groups = [(self.drafts, count)]
        if count < batch and pairs is None:
            groups.append((self.drafts.other, batch - count))
        results = []
        for (bank, n), (rows, table) in zip(groups, self.mapping, strict=True):
            i = torch.randint(len(rows), (n,), device=rows.device)
            row = rows[i]
            c, mask, times = bank.at(row, frames, ground=ground)
            start, size = table[i].unbind(-1)
            # Use the same fractional crop location when both performances
            # exceed the context. Otherwise cover the full shorter take and
            # center the reference crop. Always keep the native frame rate.
            extent = (bank.sizes[row] - frames).clamp(min=0)
            pos = (times[:, 0].float() + 0.5) / (extent + 1)
            offset = (pos * (size - frames + 1).clamp(min=1)).long()
            steps = offset[:, None] + torch.arange(frames, device=rows.device)
            valid = steps < size[:, None]
            index = start[:, None] + torch.minimum(steps, size[:, None] - 1)
            measured = self.frames[index, 0, CONDITION:].float().unflatten(-1, (24, 6))
            ends = project6(measured.index_select(2, self.joints))
            ref, available = amplitude(ends, valid)
            if pairs is not None:
                c, mask = pairs.join(c, mask, row, times, ground=ground)
                return c, mask, torch.cat((ref, ref)), torch.cat((available, available))
            results.append((c, mask, ref, available))
        return tuple(torch.cat(columns) for columns in zip(*results, strict=True))

    def cost(self, world, c, valid, ref, available, *, paired=False):
        # A rotation of an end does not change any of the four controlled
        # joint centers. Explicit orientation tracks also take precedence.
        value, observed = amplitude(world.index_select(2, self.joints), valid)
        authored = (c[..., 53:].unflatten(-1, (5, 6)).abs().sum(-1) > 0) & valid[
            ..., None
        ]
        use = (available & observed)[..., None] & ~authored.any(1)[:, None, :]
        if paired:
            # The first half may edit locomotion. Compare the unmodified
            # second execution to the recorded feet, and both executions to
            # the recorded upper-body rhythm. Never teach an edited ankle
            # that its activity must match the unedited version.
            n = len(c) // 2
            legs = c[..., 23:29].unflatten(-1, (2, 3))
            diff = (legs[:n] - legs[n:]).abs().amax(-1)
            changed = ((diff > 2.0e-5) & valid[:n, :, None]).any(1)
            keep = torch.cat((~changed, torch.ones_like(changed)))
            use = torch.cat((use[..., :3], use[..., 3:] & keep[:, None]), dim=-1)
        return masked(((value - ref.detach()).square() + 0.04).sqrt() - 0.2, use)
