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

from .api import compile_program, execution
from .compact import LAYOUT, rows
from .flow import BODY_DIM, OPTIONAL, STATE, standardize
from .objective import masked, project6
from .pack import file_hash
from .plane import floor_targets
from .program import CONDITION, condition
from .space import change_state, moving


def collect(programs, destination, hip_drop=0.0, *, rig=None, literal=False):
    tracks, keys, sizes, planes = [], [], [], []
    for key, prog in programs:
        if prog.frames < 3:
            raise ValueError("Need three frames to train on dynamics")
        curves, c, inverse = execution(
            prog, rig, authored=True, hip_drop=hip_drop, literal=literal
        )
        tracks.append(condition(c))
        planes.append(floor_targets(curves, c, inverse))
        keys.append(key)
        sizes.append(prog.frames)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Empty or duplicate author samples")
    destination = Path(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    temp = destination.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(
            f,
            keys=keys,
            sizes=sizes,
            observations=np.concatenate(tracks),
            ground=np.concatenate(planes),
        )
    temp.replace(destination)
    print(destination, len(keys), sum(sizes), file_hash(destination), flush=True)


class DraftBank:
    def __init__(self, path, device, secondary=None, fraction=0.5):
        if secondary and not 0 < fraction < 1:
            raise ValueError("Expected a mixing fraction in (0, 1)")
        self.other = DraftBank(secondary, device) if secondary else None
        self.fraction = fraction
        with np.load(path, allow_pickle=False) as z:
            if "split" in z and z["split"].item() != "train":
                raise ValueError("Draft supervision must come from the train split")
            compact = "shared" in z
            sizes, keys = z["sizes"], z["keys"]
            targets = z.get("ground", None)
            if compact:
                x = z["shared"]
                if (
                    "observations" in z
                    or str(z.get("layout")) != LAYOUT
                    or "split" not in z
                    or targets is None
                    or x.dtype != np.float32
                ):
                    raise ValueError("Invalid compact draft archive")
            else:
                x = z["observations"]
        self.ground = None
        if targets is not None:
            if (
                targets.shape != (len(x), 4)
                or not np.isfinite(targets).all()
                or not np.allclose(np.linalg.norm(targets[:, 1:], axis=1), 1, atol=1e-5)
            ):
                raise ValueError("Invalid ground target")
            self.ground = torch.as_tensor(targets, dtype=torch.float32, device=device)
        if (
            sizes.ndim != 1
            or not len(sizes)
            or sizes.dtype.kind not in "iu"
            or keys.shape != sizes.shape
            or x.shape != (sizes.sum(), OPTIONAL if compact else CONDITION)
            or not np.isfinite(x).all()
            or sizes.min() < 3
            or len(set(keys)) != len(sizes)
        ):
            raise ValueError("Malformed draft dataset")
        self.keys = keys
        self.x = torch.as_tensor(x, device=device)
        self.sizes = torch.as_tensor(sizes, device=device, dtype=torch.long)
        self.start = self.sizes.cumsum(0) - self.sizes
        self.trunk = torch.tensor([0, 4], device=device)
        self.bends = torch.tensor([14, 10, 21, 17], device=device)
        self.axes = torch.tensor([7, 15, 11, 22, 18], device=device)

    def batch(self, batch, frames, *, ground=False):
        """Balance two populations without changing the total number of drafts."""
        n = batch - self.primary_count(batch)
        if n == 0:
            return self._sample(batch, frames, ground=ground)
        x, mask = self._sample(batch - n, frames, ground=ground)
        y, active = self.other._sample(n, frames, ground=ground)
        return torch.cat((x, y)), torch.cat((mask, active))

    def primary_count(self, batch):
        if self.other is None:
            return batch
        n = round(batch * self.fraction)
        if not 0 < n < batch:
            raise ValueError("Each author must have at least one draw in a batch")
        return batch - n

    def _sample(self, batch, frames, *, ground=False):
        device = self.x.device
        row = torch.randint(len(self.sizes), (batch,), device=device)
        return self.at(row, frames, ground=ground)[:2]

    def at(self, row, frames, *, ground=False):
        batch, device = len(row), row.device
        sizes = self.sizes[row, None]
        start = (
            (sizes - frames + 1).clamp(min=1) * torch.rand(batch, 1, device=device)
        ).long()
        times = start + torch.arange(frames, device=device)
        valid = times < sizes
        idx = self.start[row, None] + torch.minimum(times, sizes - 1)
        x = rows(self.x, idx)
        if ground:
            if self.ground is None:
                raise ValueError("Rebuild the draft bank with ground targets")
            x = torch.cat((x, self.ground[idx]), dim=-1)
        return x, valid, times


def l2(x, eps=0.001):
    return (x.square().sum(-1) + eps**2).sqrt()


def consistency(
    model,
    teacher,
    drafts,
    stats,
    fk,
    batch,
    frames,
    alignment=None,
    transfer=1.0,
    envelope=None,
    angular=0.0,
    roll_steps=0,
    ground=0.0,
    coherence=None,
    coherence_weight=0.0,
    pairs=None,
    upper_weight=0.0,
    activity=None,
    activity_weight=0.0,
):
    """Train on draft observations and optional clip statistics, without frame labels."""
    from .windows import WindowPairs, common_noise, shared_pose

    timing = None
    if isinstance(pairs, WindowPairs):
        if pairs.bank is not drafts or alignment is not None or activity is not None:
            raise ValueError("Incompatible overlap bank")
        c, valid, timing = pairs.draw(batch, frames, ground=bool(ground))
    elif activity is not None:
        if alignment is not None or activity.drafts is not drafts:
            raise ValueError("Rotation statistics need the same unaligned draft bank")
        c, valid, patterns, available = activity.sample(
            batch, frames, ground=bool(ground), pairs=pairs
        )
    elif pairs is not None:
        if alignment is not None or pairs.bank is not drafts:
            raise ValueError("Paired edits need the same draft bank without alignment")
        c, valid = pairs.sample(batch, frames, ground=bool(ground))
    elif alignment is None:
        c, valid = drafts.batch(batch, frames, ground=bool(ground))
    else:
        c, valid, source = alignment.sample(batch, frames, ground=bool(ground))
    if ground:
        c, plane = c.split((CONDITION, 4), dim=-1)
    device = c.device
    with torch.no_grad():
        x, basis = moving(c, teacher.cfg.moving_frames)
        u = standardize(x, stats)
        z = torch.randn(batch, frames, STATE, device=device)
        known = torch.zeros_like(valid)
        t = torch.rand(batch, device=device).square() * 0.8
        if timing is not None:
            z, t = common_noise(z, t, timing)
        elif pairs is not None:
            from .couple import share

            z, t = share(z, t)
        if roll_steps:
            from .replay import trajectory

            # The frozen reference regularizes the same state seen by the student.
            live = getattr(model, "module", model)
            zt, _ = trajectory(live, z, u, valid, t, roll_steps)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            if not roll_steps:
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
    details = []
    if alignment is not None:
        from .transfer import residual_loss

        cost, coverage = residual_loss(positions, world, c, valid, source, fk)
        total = total + transfer * cost
        details = [cost, coverage]
    if envelope is not None:
        cost = envelope.cost(world, c, valid)
        total = total + angular * cost
        details.append(cost)
    if ground:
        from .plane import penetration

        loss = penetration(positions, plane, valid)
        total = total + ground * loss
        details.append(loss)
    if coherence_weight:
        if coherence is None:
            raise ValueError("Missing calibration for motion coherence")
        loss = coherence.cost(positions, c, valid)
        total = total + coherence_weight * loss
        details.append(loss)
    if pairs is not None:
        from .couple import upper_cost

        cost = (
            upper_cost(positions, world, valid)
            if timing is None
            else shared_pose(positions, world, timing)
        )
        total = total + upper_weight * cost
        details.append(cost)
    if activity is not None:
        loss = activity.cost(
            world, c, valid, patterns, available, paired=pairs is not None
        )
        total = total + activity_weight * loss
        details.append(loss)
    return total, torch.stack([total, point, speed, axis, prior, *details]).detach()


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("programs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--keys", type=Path)
    parser.add_argument("--hip-drop", type=float, default=0.0)
    parser.add_argument("--literal-wrists", action="store_true")
    parser.add_argument(
        "--rig", type=Path, help="Rig JSON for reach-v1 programs and flat palm supports"
    )
    args = parser.parse_args()
    from .kinematics import Rig

    rig = Rig(**json.loads(args.rig.read_text())) if args.rig else None
    loader = gzip.open if args.programs.suffix == ".gz" else open
    with loader(args.programs, "rt") as f:
        samples = json.load(f)
    keys = json.loads(args.keys.read_text()) if args.keys else sorted(samples)
    collect(
        ((k, compile_program(samples[k], rig=rig)) for k in keys),
        args.output,
        args.hip_drop,
        rig=rig,
        literal=args.literal_wrists,
    )


if __name__ == "__main__":
    cli()
