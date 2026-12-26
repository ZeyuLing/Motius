"""Use rendered text programs without fabricating a corresponding fine motion.

Supervise observable coordinates on the actual forward distribution. Preserve
the paired model on the free axes with an immutable reference prediction.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from .adapt import level_for_sampling, prepare_draft
from .flow import BODY_DIM, STATE, standardize
from .objective import masked, project6
from .pack import file_hash
from .program import CONDITION, Program, condition
from .space import change_state, moving


def collect(programs, destination, hip_drop=0.0):
    tracks, keys, sizes = [], [], []
    for key, prog in programs:
        if prog.frames < 3:
            raise ValueError("Need three frames to train on dynamics")
        c, _ = level_for_sampling(prepare_draft(prog, hip_drop))
        tracks.append(condition(c))
        keys.append(key)
        sizes.append(prog.frames)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Empty or duplicate author samples")
    destination = Path(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    temp = destination.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(f, keys=keys, sizes=sizes, observations=np.concatenate(tracks))
    temp.replace(destination)
    print(destination, len(keys), sum(sizes), file_hash(destination), flush=True)


class DraftBank:
    def __init__(self, path, device):
        with np.load(path, allow_pickle=False) as z:
            sizes, x, keys = z["sizes"], z["observations"], z["keys"]
        if (
            x.shape != (sizes.sum(), CONDITION)
            or not np.isfinite(x).all()
            or sizes.min() < 3
            or len(set(keys)) != len(sizes)
        ):
            raise ValueError("Malformed draft dataset")
        self.x = torch.as_tensor(x, device=device)
        self.sizes = torch.as_tensor(sizes, device=device, dtype=torch.long)
        self.start = self.sizes.cumsum(0) - self.sizes
        self.trunk = torch.tensor([0, 4], device=device)
        self.bends = torch.tensor([14, 10, 21, 17], device=device)
        self.axes = torch.tensor([7, 15, 11, 22, 18], device=device)

    def batch(self, batch, frames):
        device = self.x.device
        row = torch.randint(len(self.sizes), (batch,), device=device)
        sizes = self.sizes[row, None]
        start = (
            (sizes - frames + 1).clamp(min=1) * torch.rand(batch, 1, device=device)
        ).long()
        times = start + torch.arange(frames, device=device)
        valid = times < sizes
        return self.x[self.start[row, None] + torch.minimum(times, sizes - 1)], valid


def l2(x, eps=0.001):
    return (x.square().sum(-1) + eps**2).sqrt()


def consistency(model, teacher, drafts, stats, fk, batch, frames):
    """One noisy observation update. The reference supplies no wrist or ankle labels."""
    c, valid = drafts.batch(batch, frames)
    device = c.device
    with torch.no_grad():
        x, basis = moving(c, teacher.cfg.moving_frames)
        u = standardize(x, stats)
        z = torch.randn(batch, frames, STATE, device=device)
        known = torch.zeros_like(valid)
        t = torch.rand(batch, device=device).square() * 0.8
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            start = teacher(z, torch.zeros_like(t), u, valid, known)
            zt = torch.lerp(z, start, t[:, None, None])
            ref = teacher(zt, t, u, valid, known)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
        pred = model(zt, t, u, valid, known)

    state = pred[..., :BODY_DIM] * stats["std"][:BODY_DIM] + stats["mean"][:BODY_DIM]
    state = change_state(state, basis, inverse=True)
    world = project6(state.unflatten(-1, (24, 6)))
    positions = fk(state)
    delta = positions.index_select(-2, fk.tips) - c[..., 17:29].unflatten(-1, (4, 3))
    # Robust distances keep unreachable drafts from dominating the update.
    point = masked(l2(delta).mean(-1), valid)
    speed = masked(l2(delta.diff(dim=1)).mean(-1), valid[:, 1:])
    acc = masked(l2(delta.diff(dim=1, n=2)).mean(-1), valid[:, 2:])
    trunk = project6(c[..., 5:17].unflatten(-1, (2, 6)))
    err = world.index_select(-3, drafts.trunk) - trunk
    axis = masked(l2(err.flatten(-3)).mul(0.5), valid)
    bend = c[..., 41:53].unflatten(-1, (4, 3))
    specified = valid[..., None] & (bend.abs().sum(-1) > 0)
    elbow = masked(l2(positions.index_select(-2, drafts.bends) - bend), specified)
    optional = c[..., 53:].unflatten(-1, (5, 6))
    given = valid[..., None] & (optional.abs().sum(-1) > 0)
    face = world.index_select(-3, drafts.axes) - project6(optional)
    orient = masked(l2(face.flatten(-2)), given)
    # Normalized rotation-change cost on unobserved freedoms. The checkpoint
    # is a soft regularizer and never becomes the ground truth of a draft.
    prior = masked((pred - ref).square().mean(-1), valid)
    dist = point + 0.105 * axis + 0.25 * elbow + 0.02 * orient
    total = dist + 1.3 * speed + 0.8 * acc + 0.48 * prior
    return total, torch.stack([total, point, speed, axis, prior]).detach()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("programs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--keys", type=Path)
    parser.add_argument("--hip-drop", type=float, default=0.0)
    args = parser.parse_args()
    loader = gzip.open if args.programs.suffix == ".gz" else open
    with loader(args.programs, "rt") as f:
        samples = json.load(f)
    keys = json.loads(args.keys.read_text()) if args.keys else sorted(samples)
    collect(
        ((k, Program.from_dict(samples[k])) for k in keys), args.output, args.hip_drop
    )
