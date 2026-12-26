"""Per-frame wrist and finger fusion for an articulated 30 Hz body.

The inputs are already unmirrored. Camera and forearm orientation are
synchronized to the hand measurement. A stream holds two hands, left first.
All angles are in radians. No interpolation over future measurements.
"""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class HandState(NamedTuple):
    pose: Tensor
    previous: Tensor
    velocity: Tensor
    last: Tensor
    trend: Tensor
    speed: Tensor
    age: Tensor
    initialized: Tensor


def _norm(x):
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def _rotation_vector(r):
    """Return a logarithm and the unsigned angle for innovation gating."""
    s = 0.5 * torch.stack(
        (r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]), -1
    )
    c = (r.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1.0) * 0.5
    n = _norm(s)
    angle = torch.atan2(n, c)
    return s * (angle / n.clamp_min(1e-7)), angle


def _exponential(v):
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    skew = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).unflatten(-1, (3, 3))
    a = _norm(v).unsqueeze(-1)
    return (
        torch.eye(3, dtype=v.dtype, device=v.device)
        + torch.sinc(a / torch.pi) * skew
        + 0.5 * torch.sinc(a / (2 * torch.pi)).square() * (skew @ skew)
    )


def _normalize(r):
    a, b = r[..., :2].unbind(-1)
    x = F.normalize(a, dim=-1)
    y = F.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack((x, y, torch.linalg.cross(x, y)), -1)


def _limit(v, angle):
    return v * (angle / _norm(v).clamp_min(1e-6)).clamp_max(1.0)


def _proper(r):
    # Orthogonality also rejects a shear with determinant one.
    a, b, c = r.unbind(-1)
    return (
        torch.isfinite(r).all((-2, -1))
        & (((r.mT @ r) - torch.eye(3, device=r.device, dtype=r.dtype)).abs().amax((-2, -1)) < 0.04)
        & ((torch.linalg.cross(a, b) * c).sum(-1) > 0.96)
    )


class HandFusion(nn.Module):
    """Fuse local MANO finger rotations and camera-space wrists into SMPL-X.

    Supply shape-specific neutral twist axes [2,16,3]. Axis 0 is the
    elbow-to-wrist bone. Each of the next 15 axes points from that finger
    joint to the next joint or fingertip. Wrist swing and twist are restricted
    to 90 degrees, finger twist to 60. A large single-frame change is held
    until a consistent observation arrives. Filter history is per track.
    """

    def __init__(self, axes: Tensor):
        super().__init__()
        if axes.shape != (2, 16, 3) or not torch.isfinite(axes).all() or (_norm(axes) < 1e-7).any():
            raise ValueError("Expected two sets of 16 finite, nonzero twist axes")
        self.register_buffer("axes", F.normalize(axes.float(), dim=-1))
        self.register_buffer("wrist", (torch.arange(16, device=axes.device) == 0).view(1, 1, 16, 1))

    def reset(self, body: Tensor):
        if body.ndim != 4 or body.shape[1:] != (2, 3, 3):
            raise ValueError("Expected two body wrist rotations per sample")
        b = len(body)
        body = torch.where(
            _proper(body.float())[..., None, None], body.float(), torch.eye(3, device=body.device)
        )
        pose = torch.cat(
            (body.float().unsqueeze(2), torch.eye(3, device=body.device).expand(b, 2, 15, 3, 3)), 2
        )
        v = pose.new_zeros(b, 2, 16, 3)
        return HandState(
            pose,
            pose,
            v,
            v,
            v,
            pose.new_zeros(b, 2, 16, 1),
            pose.new_zeros(b, 2, 16, 1),
            torch.zeros_like(v[..., :1], dtype=torch.bool),
        )

    def forward(
        self, hands: Tensor, forearm: Tensor, body: Tensor, confidence: Tensor, state: HandState | None = None
    ):
        """Update one instant and return local rotations, state and acceptance mask.

        hands is [B,2,16,3,3] with a camera wrist and 15 finger rotations.
        forearm is the two camera-space elbow orientations from body FK.
        body is the network's two **local** wrist rotations, used on dropout.
        confidence is [B,2] in [0,1]. A zero denotes no hand observation.
        """
        b = hands.size(0)
        if (
            hands.shape != (b, 2, 16, 3, 3)
            or forearm.shape != (b, 2, 3, 3)
            or body.shape != forearm.shape
            or confidence.shape != (b, 2)
        ):
            raise ValueError("Expected aligned left and right hands, forearms, wrists and confidence")
        if state is None:
            state = self.reset(body)
        if state.pose.shape != hands.shape:
            raise ValueError("Reset hand state before changing the batch size")
        base = body.float()
        base = torch.where(_proper(base)[..., None, None], base, state.pose[:, :, 0])
        local = torch.cat(
            ((forearm.float().mT @ hands[:, :, 0].float()).unsqueeze(2), hands[:, :, 1:].float()), 2
        )
        finite = torch.isfinite(local).all((-2, -1))[..., None]
        local = torch.where(finite[..., None], local, state.pose)
        # Reject singular or reflected rotations before projecting roundoff back to SO(3).
        proper = _proper(local)[..., None]
        measured = _normalize(local)
        cosine_swing = ((measured @ self.axes[..., None]).squeeze(-1) * self.axes).sum(-1, keepdim=True)
        trace = measured.diagonal(dim1=-1, dim2=-2).sum(-1, keepdim=True)
        cosine_twist = (trace - cosine_swing) / (1.0 + cosine_swing).clamp_min(1e-6)
        anatomical = torch.where(self.wrist, (cosine_swing > 0) & (cosine_twist > 0), cosine_twist > 0.5)
        quality = confidence.float().nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).clamp(0, 1)[:, :, None, None]
        good = finite & proper & anatomical & (quality > 0)
        raw, change = _rotation_vector(measured @ state.previous.mT)
        # Single-frame spikes are not admitted. The next observation may
        # agree with the newly seen pose, or return to the tracked pose.
        accepted = good & ((change < torch.pi / 3) | ~state.initialized)
        residual, angle = _rotation_vector(measured @ state.pose.mT)
        accepted = accepted & (angle < torch.pi - 0.0001)
        accepted = accepted | (good & (angle < 0.23))
        # Opposite frame-to-frame increments on nearly stationary fingers should
        # not increase the gain. A sustained reach or pinch should increase it.
        trend = torch.where(accepted, 0.66 * state.trend + 0.34 * _limit(raw, 0.39), 0.5 * state.trend)
        speed = torch.where(accepted, 0.66 * state.speed + 0.34 * change.clamp_max(0.39), 0.50 * state.speed)
        coherent = ((_norm(trend) - 0.31 * speed) / (0.046 + 0.20 * speed)).clamp(0.0, 1.0)
        gain = 0.083 + 0.31 * quality.square() + (0.48 + 0.06 * quality) * coherent
        gain = torch.where(self.wrist, gain * 0.79, gain)
        # Bound rediscovery velocity and prevent a single bad crop from
        # causing an irreversible turn. A lost wrist relaxes to the body.
        rate = torch.where(self.wrist, 0.078 + 0.18 * quality, 0.065 + 0.24 * quality)
        # Limit acceleration when detections are small. Sustained directional
        # motion may move faster than a series of inconsistent frame updates.
        trust = (coherent - 0.45).clamp_min(0) / 0.55
        rate = rate + 0.042 * trust
        move = _limit(gain * residual + (0.32 + 0.15 * coherent) * state.velocity, rate)
        acceleration = 0.017 + 0.093 * quality.square() + 0.015 * trust
        hand_change = _norm(trend[:, :, 1:].mean(2, keepdim=True))
        synchronized = ((hand_change - 0.035) / 0.043).clamp(0.0, 1.0)
        acceleration = acceleration + torch.where(self.wrist, 0.0, 0.038 * synchronized)
        move = state.last + _limit(move - state.last, acceleration)
        correction = _rotation_vector(base @ state.pose[:, :, 0].mT)[0]
        settle = _limit(correction * 0.19, 0.08).unsqueeze(2)
        fallback = torch.where(self.wrist & (state.age >= 3.0), settle, torch.zeros_like(move))
        inc = torch.where(accepted, move, fallback)
        updated = _normalize(_exponential(inc) @ state.pose)
        first = accepted & ~state.initialized
        result = torch.where(first[..., None], measured, updated)
        result = torch.where(
            (self.wrist & ~(accepted | state.initialized))[..., None], base.unsqueeze(2), result
        )
        history = torch.where(good[..., None], measured, state.previous)
        velocity = torch.where(
            accepted & state.initialized, 0.45 * state.velocity + 0.55 * inc, torch.zeros_like(inc)
        )
        trend = torch.where(first, torch.zeros_like(trend), trend)
        speed = torch.where(first, torch.zeros_like(speed), speed)
        age = torch.where(accepted, 0.0, state.age + 1.0)
        return (
            result,
            HandState(
                result,
                history,
                velocity,
                torch.where(first, torch.zeros_like(inc), inc),
                trend,
                speed,
                age,
                state.initialized | accepted,
            ),
            accepted[..., 0],
        )
