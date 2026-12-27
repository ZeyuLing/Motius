"""The world floor is a training target, independent of the sampling chart."""

from __future__ import annotations

import numpy as np
import torch

from .kinematics import heading


def floor_targets(controls, staged, inverse):
    """World y = offset + normal @ FK in the sampler's yaw-aligned frame."""
    basis = heading(staged[:, 3])
    if inverse is not None:
        basis = inverse @ basis
    target = np.column_stack((controls[:, 1], basis[:, 1]))
    return target.astype(np.float32)


def penetration(positions, plane, valid, margin=0.002):
    """Smooth unilateral penalty in metres for points below the authored floor.

    The additional mean term handles simultaneous violations. There is no
    target above the clearance margin and no attraction to the plane.
    """
    height = plane[..., :1] + (positions * plane[..., None, 1:]).sum(-1)
    depth = torch.relu(margin - height)
    # Smooth the onset, then keep bounded influence for infeasible sketches.
    d = (depth.square() + 0.004**2).sqrt() - 0.004
    per_frame = d.amax(-1) + d.mean(-1)
    return (per_frame * valid).sum() / valid.sum().clamp(min=1)
