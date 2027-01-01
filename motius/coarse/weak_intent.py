"""Unpaired coarse supervision in metres, radians and seconds.

Only explicitly supplied interactions have world targets. No actor motion
from the caption's original recording is consumed here.
"""

import torch
from torch import nn

from .kinematics import FPS, REST
from .objective import Positions, project6


def norm(x):
    return torch.linalg.vector_norm(x, dim=-1)


def avg(x, m):
    w = m.expand_as(x)
    return (x * w).sum() / w.sum().clamp_min(1)


def hinge(x, band):
    d = (x - band).relu()
    return d.square() / (d + 0.05)


def axes(angle, i):
    c, s = angle.cos(), angle.sin()
    z = torch.zeros_like(c)
    a = torch.stack([c, -s, z, s, c, z, z, z, torch.ones_like(c)], -1).unflatten(
        -1, (3, 3)
    )
    return torch.roll(a, (i - 2, i - 2), (-1, -2))


class Objective(nn.Module):
    """Match sparse intent, not a framewise imitation target.

    pred [B,T,441] is the unscaled sample in its initial heading frame.
    raw [B,K,21] uses original sketch values before conditioning clipping.
    clock [B,K] and valid [B,T] have trailing padding. Optional contacts
    are (batch,frame,body joint,xyz), with xyz [N,3] in scene coordinates
    after subtracting initial xz and undoing initial yaw. Flat ground only.
    """

    def __init__(self, offsets):
        super().__init__()
        self.fk = Positions(offsets)
        self.register_buffer("rest", torch.tensor(REST))

    def forward(self, pred, raw, clock, valid, *, mode="joint", contacts=None):
        if (
            mode not in ("content", "joint", "rhythm")
            or pred.shape != (*valid.shape, 441)
            or raw.shape != (*clock.shape, 21)
            or pred.size(0) != raw.size(0)
            or valid.dtype != torch.bool
            or clock.dtype != torch.long
        ):
            raise ValueError("Incompatible unpaired batch")
        s = pred.float().masked_fill(~valid[..., None], 0)
        i = torch.arange(len(s), device=s.device)[:, None]
        t = clock.clamp_min(0)
        m = (clock >= 0) & valid[i, t]
        raw = raw.float().masked_fill(~m[..., None], 0)
        step = s[..., :2] / FPS
        xz = step.cumsum(1) - step[:, :1]
        root = torch.stack((xz[..., 0], s[..., 2], xz[..., 1]), -1)
        body = self.fk(s[..., 3:147])
        world = body + root[:, :, None]
        tips = body.index_select(2, self.fk.tips)[i, t]
        yaw, pitch, twist, tilt, lean, roll = raw[..., 3:9].unbind(-1)
        facing = axes(yaw, 1)
        ref = raw[..., 9:].unflatten(-1, (4, 3)) @ facing.transpose(-1, -2)
        dt = torch.diff(t, dim=1, prepend=t[:, :1]).clamp_min(0) / FPS
        path = (raw[..., :2] * dt[..., None]).cumsum(1)
        travel = avg(hinge(norm(xz[i, t] - path), 0.10), m)
        height = avg(hinge((s[i, t, 2] - raw[..., 2]).abs(), 0.045), m)
        pose = avg(hinge(norm(tips - ref), 0.065), m[..., None])
        base = facing @ axes(-roll, 2) @ axes(tilt, 0) @ self.rest
        chest = axes(yaw + twist, 1) @ axes(-lean, 2) @ axes(pitch, 0) @ self.rest
        goal = torch.stack((base, chest), 2)
        rotation = project6(s[i, t, 3:147].unflatten(-1, (24, 6))[:, :, [0, 4]])
        orient = avg(
            hinge(norm((rotation - goal).flatten(-2)) * 0.7071, 0.10), m[..., None]
        )
        terms = dict(pose=pose, travel=travel, height=height, orient=orient)
        loss = 0.42 * pose + 0.18 * travel + 0.38 * height + 0.09 * orient
        if contacts is not None:
            b, f, j, xyz = contacts
            if not (
                valid[b, f].all()
                and (b >= 0).all()
                and (j >= 0).all()
                and (f >= 0).all()
                and xyz.shape == (len(b), 3)
                and len(b)
            ):
                raise ValueError("Invalid event")
            touch = norm(world[b, f, j] - xyz).mean()
            terms["touch"] = touch
            loss = loss + 0.30 * touch
        if mode == "content":
            return loss, terms
        # Compare chords in the body frame, giving isolated beats an equal
        # vote independent of spacing. No dense velocity labels.
        pairs = m[:, 1:] & m[:, :-1]
        a, b = tips.diff(dim=1), ref.diff(dim=1)
        beat = avg(hinge(norm(a - b), 0.04), pairs[..., None])
        span = avg(norm((tips - tips[:, :1]) - (ref - ref[:, :1])), m[..., None])
        terms.update(beat=beat, span=span)
        loss = loss + 0.27 * beat + 0.09 * span
        if mode == "rhythm":
            return loss, terms
        feet = world[:, :, [18, 19, 22, 23]]
        y = feet[..., 1]
        depth = avg((-y).relu(), valid[..., None])
        # Detach support probabilities so lifting the feet cannot decrease
        # the loss through its gate.
        stance = torch.sigmoid((0.085 - y.detach()) / 0.018)
        good = valid[:, 1:] & valid[:, :-1]
        speed = norm(feet.diff(dim=1)) * FPS
        slip = avg(
            (speed - 0.08).relu() * stance[:, 1:] * stance[:, :-1], good[..., None]
        )
        # Bound rapid changes of acceleration without penalizing speed.
        delta = norm(world.diff(n=3, dim=1))
        jerk = avg((delta - 0.005).relu(), (valid[:, 3:] & valid[:, :-3])[..., None])
        terms.update(depth=depth, slip=slip, jerk=jerk)
        return loss + 0.7 * depth + 0.035 * slip + 0.65 * jerk, terms


def unpaired_loss(
    net, objective, noise, c, raw, clock, valid, *, steps=4, mode="joint", contacts=None
):
    """Use the inference solver, truncating backprop at its last step.

    Combine with a concurrent supervised flow_loss on a separate batch.
    c is standardized (possibly clipped), raw is the metric sketch.
    """
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("Expected positive steps")
    with torch.no_grad():
        state = noise
        for i in range(steps - 1):
            pred = net(state, noise.new_full((len(state),), i / steps), c, clock, valid)
            state = state + (pred - state) / (steps - i)
    pred = net(
        state, noise.new_full((len(state),), (steps - 1) / steps), c, clock, valid
    )
    return objective(pred, raw, clock, valid, mode=mode, contacts=contacts)
