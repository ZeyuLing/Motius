"""Flow matching with partial supervision and differentiable body kinematics."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .flow import BODY_DIM, standardize
from .kinematics import PARENT, TIPS
from .space import change_state, moving, random_gravity


def project6(z):
    a, b = z.chunk(2, dim=-1)
    a = F.normalize(a, dim=-1, eps=1e-4)
    y = F.normalize(torch.linalg.cross(a, b), dim=-1, eps=1e-4)
    return torch.stack((torch.linalg.cross(y, a), y, a), dim=-1)


class Positions(nn.Module):
    """Global rotations make FK a sum of independent bone vectors."""

    def __init__(self, offsets):
        super().__init__()
        accum = np.eye(24, dtype=np.float32)
        for j in range(1, 24):
            accum[j] += accum[PARENT[j]]
        self.register_buffer("parents", torch.tensor(PARENT.clip(min=0)))
        self.register_buffer("tips", torch.tensor(TIPS))
        offsets = np.array(offsets, copy=True)
        offsets[0] = 0
        self.register_buffer("bones", torch.as_tensor(offsets, dtype=torch.float32))
        self.register_buffer("ancestors", torch.from_numpy(accum))

    def forward(self, z):
        r = project6(z[..., :BODY_DIM].unflatten(-1, (24, 6)))
        segments = (r.index_select(-3, self.parents) * self.bones[:, None, :]).sum(-1)
        return self.ancestors @ segments


def masked(x, valid):
    return (x * valid).sum() / valid.sum().clamp(min=1)


def random_detail(c, probability):
    # Bends and complete orientation tracks are optional program fields.
    b = c.shape[0]
    rv = torch.rand(b, 1, 11, device=c.device)
    keep = (rv[:, :, :1] < probability) & (rv[:, :, 2:] > 0.5 * (rv[:, :, 1:2] < 0.65))
    return torch.cat(
        (
            c[..., :41],
            (c[..., 41:53].unflatten(-1, (4, 3)) * keep[..., :4, None]).flatten(-2),
            (c[..., 53:].unflatten(-1, (5, 6)) * keep[..., 4:, None]).flatten(-2),
        ),
        -1,
    )


def training_inputs(
    batch,
    stats,
    detail=0.4,
    history=0.35,
    augmentation=0.0,
    moving_frames=False,
    gravity_dropout=0.0,
    prefix_noise=0.0,
):
    c, target, valid, full, _tags = batch
    b, length = valid.shape
    c, frames = moving(c, moving_frames)
    target = change_state(target, frames)
    c = random_detail(standardize(c, stats), detail)
    if moving_frames:
        c = random_gravity(c, gravity_dropout)
    if augmentation > 0:
        # Spatial uncertainty is correlated along tracks, not white per frame.
        delta = torch.randn(b, 41, max(2, length // 16), device=c.device)
        delta = F.interpolate(delta, size=length, mode="linear", align_corners=True)
        amp = torch.rand(b, 1, 1, device=c.device).square() * augmentation
        c = torch.cat((c[..., :41] + delta.transpose(1, 2) * amp, c[..., 41:]), -1)
    y = (target - stats["mean"]) / stats["std"]
    y = torch.cat((y[..., :BODY_DIM], y[..., BODY_DIM:] * full[:, None, None]), -1)
    t = torch.rand(b, device=c.device)
    # A prefix is the clean part of the diffusion state, not another source input.
    k = (torch.rand(b, device=c.device) * (length // 3)).long()
    k = torch.where(torch.rand_like(t) < history, k, 0)
    k = torch.minimum(k, valid.sum(1) // 2)
    known = torch.arange(length, device=c.device)[None] < k[:, None]
    noise = torch.randn_like(y)
    z = torch.lerp(noise, y, t[:, None, None])
    if prefix_noise:
        # Partial uncertainty at a generated prefix, measured in normalized pose units.
        amp = torch.rand((b, 1, 1), device=c.device).square() * prefix_noise
        clean = y + amp * torch.randn_like(y)
    else:
        clean = y
    z = torch.where(known[..., None], clean, z)
    return z, t, c, valid, known, y, full, frames


def losses(
    pred,
    prepared,
    stats,
    fk,
    geometry=1.0,
    derivative=1.0,
    spin=0.0,
    acceleration=0.0,
    history=None,
):
    zero_residual = prepared[4]
    if history is not None:
        from .replay import history_loss_inputs

        pred, prepared, zero_residual = history_loss_inputs(pred, prepared, history)
    _, _t, _, valid, known, target, full, frames = prepared
    active = valid & ~known
    # End-point regression equals time-weighted velocity matching on the
    # straight interpolation path. The denominator is never singular at t=1.
    residual = (pred - target).square()
    pose = masked(residual[..., :BODY_DIM].mean(-1), active)
    hand = masked(residual[..., BODY_DIM:].mean(-1), active & full[:, None])
    main = pose + 0.25 * hand
    base = pred.new_zeros(())
    position, speed, tip = base, base, base
    if geometry or derivative or spin or acceleration:
        pp = pred[..., :BODY_DIM] * stats["std"][:BODY_DIM] + stats["mean"][:BODY_DIM]
        gt = target[..., :BODY_DIM] * stats["std"][:BODY_DIM] + stats["mean"][:BODY_DIM]
        pp, gt = (
            change_state(pp, frames, inverse=True),
            change_state(gt, frames, inverse=True),
        )
        diff = fk(pp) - fk(gt)
        distance = (diff.square().sum(-1) + 1e-6).sqrt()
        tip = masked(distance.index_select(-1, fk.tips).mean(-1), active)
        position = masked(distance.mean(-1), active) + 0.5 * tip
        # At a known prefix boundary use the actual clean frame.
        delta = (diff * (~zero_residual)[..., None, None]).diff(dim=1)
        speed = masked((delta.square().sum(-1) + 1e-8).sqrt().mean(-1), active[:, 1:])
        main = main + geometry * position + derivative * speed
        if acceleration:
            diff2 = delta.diff(dim=1)
            main = main + acceleration * masked(
                (diff2.square().sum(-1) + 1e-8).sqrt().mean(-1), active[:, 2:]
            )
        if spin:
            finger = (pred[..., BODY_DIM:] - target[..., BODY_DIM:]) * (~zero_residual)[
                ..., None
            ]
            finger_change = finger.diff(dim=1).abs().mean(-1)
            main = main + 0.08 * spin * masked(
                finger_change, active[:, 1:] & full[:, None]
            )
            angular = ((pp - gt) * (~zero_residual)[..., None]).diff(dim=1)
            main = main + spin * masked(angular.abs().mean(-1), active[:, 1:])
    return main, torch.stack([main, pose, hand, position, speed, tip]).detach()
