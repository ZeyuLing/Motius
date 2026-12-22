"""Differentiable Vicon73 geometry in the moving coarse frame."""

import torch
import torch.nn.functional as F

from control_flow import core, p
from long_motion import EFFECTORS


def relative_positions(state, rig):
    """[B,T,441] and [B,73,3] to [B,T,73,3] in metres relative to the guide."""
    b, n, _ = state.shape
    if state.shape != (b, n, 441) or rig.shape != (b, 73, 3):
        raise ValueError("Expected a Vicon73 state and offsets")
    r = state[..., 3:].float().reshape(b, n, 73, 2, 3)
    x = F.normalize(r[..., 0, :], dim=-1, eps=1e-5)
    z = F.normalize(torch.linalg.cross(x, r[..., 1, :]), dim=-1, eps=1e-5)
    local = torch.stack([x, torch.linalg.cross(z, x), z], -1)
    rotations = [local[:, :, 0]]
    points = [state[..., :3].float() / 2]
    offsets = rig.float()
    for j, parent in enumerate(p[1:], 1):
        g = rotations[parent]
        points.append(points[parent] + (g @ offsets[:, None, j, :, None]).squeeze(-1))
        rotations.append(g @ local[:, :, j])
    return torch.stack(points, 2)


def geometry_loss(estimate, goal, rig, basis, targets, t):
    """Mean absolute body and velocity errors, active contact distances.

    Use only time-aligned pairs. Compute world velocity differences by
    rotating position differences FIRST, without large world translations.
    """
    b, n, _ = estimate.shape
    if (
        basis.shape != (b, n, 3, 3)
        or targets.shape != (b, n, 4, 4)
        or goal.shape != estimate.shape
        or t.shape != (b,)
    ):
        raise ValueError("Expected matching state, frame, target path and time")
    ok = t >= 0.5
    if not ok.any():
        return (estimate.sum() * 0.0,) * 3
    with torch.autocast(device_type=estimate.device.type, enabled=False):
        x = relative_positions(estimate[ok], rig[ok])
        y = relative_positions(goal[ok], rig[ok])
        d = (x[:, :, core] - y[:, :, core]) @ basis[ok].float().transpose(-1, -2)
        pos = d.norm(dim=-1).mean()
        vel = 30 * d.diff(dim=1).norm(dim=-1).mean() if n > 1 else d.sum() * 0.0
        a = targets[ok]
        active = a[..., 3].bool()
        # Select first. Inactive channels may contain invalid data.
        contact = (x[:, :, EFFECTORS, :][active] - a[..., :3][active].float() / 2).norm(
            dim=-1
        ).sum() / active.sum().clamp_min(1)
        return pos, vel, contact
