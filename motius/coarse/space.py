"""Optional change of coordinates for non-upright motion. No learned parameters.

The pelvis carries the lower limbs and the chest carries the upper limbs.
This factors out a common 3-D tumble before denoising, including at inversion.
All transforms are recovered from the two rotations in the coarse curves.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def orthogonal(z):
    """Columns of the rest-corrected basis, obtained from (bone Z, bone X)."""
    a, b = z.chunk(2, dim=-1)
    up = F.normalize(a, dim=-1, eps=1e-6)
    front = F.normalize(torch.linalg.cross(up, b), dim=-1, eps=1e-6)
    return torch.stack((torch.linalg.cross(up, front), up, front), dim=-1)


def rotate_parts(parts, v, counts):
    # v [...,K*3], parts are matrices [...,3,3]
    out = []
    start = 0
    for r, n in zip(parts, counts, strict=True):
        a = v[..., start : start + n * 3].unflatten(-1, (n, 3))
        out.append((r.unsqueeze(-3) * a.unsqueeze(-2)).sum(-1).flatten(-2))
        start += n * 3
    return torch.cat(out, dim=-1)


def change_state(state, frames, inverse=False):
    """Change the reference basis of both rotation columns. Preserve finger locals."""
    if frames is None:
        return state
    hip, chest = frames
    if not inverse:
        hip, chest = hip.transpose(-2, -1), chest.transpose(-2, -1)
    # Spine2 through the wrists in the chest frame. Remaining bones in the hip frame.
    main = rotate_parts((hip, chest, hip), state[..., :144], (6, 26, 16))
    return torch.cat((main, state[..., 144:]), -1)


def moving(c, enabled=True):
    if not enabled:
        return c, None
    hip, chest = orthogonal(c[..., 5:11]), orthogonal(c[..., 11:17])
    h, u = hip.transpose(-1, -2), chest.transpose(-1, -2)
    rel = (h.unsqueeze(-1) * chest.unsqueeze(-3)).sum(-2)
    # Chest origin estimate in pelvis space. Using the two observed axes
    # avoids an extra rig input and remains equivariant to a common turn.
    origin = 0.22 * (hip[..., 1] + chest[..., 1])
    origin = torch.cat([origin, origin], -1)
    wrist = c[..., 17:23] - origin
    bends = c[..., 41:47].unflatten(-1, (2, 3))
    provided = bends.abs().sum(-1, keepdim=True) > 0
    elbows = ((bends - origin.unflatten(-1, (2, 3))) * provided).flatten(-2)
    v = c[..., 1:4]
    speed = c[..., 29:41].unflatten(-1, (4, 3)) - v.unsqueeze(-2)
    parts = [u, h]
    core = torch.cat(
        [
            c[..., :1],
            rotate_parts([h], v, [1]),
            c[..., 4:5].clamp(-15, 15),
            hip[..., 1, :],
            chest[..., 1, :],
            rel[..., 1],
            rel[..., 0],
            rotate_parts(parts, torch.cat((wrist, c[..., 23:29]), -1), (2, 2)),
            rotate_parts(parts, speed.flatten(-2), (2, 2)),
            rotate_parts(parts, torch.cat((elbows, c[..., 47:53]), -1), (2, 2)),
            rotate_parts(parts, c[..., 53:], (6, 4)),
        ],
        dim=-1,
    )
    return core, (hip, chest)


def random_gravity(c, probability=0.0):
    """Reduce reliance on absolute attitude. Limb controls and relative trunk stay exact."""
    if not probability:
        return c
    b = c.shape[0]
    use = torch.rand(b, 1, 1, device=c.device) < probability
    # Elements 5:11 are the components of world up in hip and chest frames.
    # Hide this cue on a random subset, never replace the wrist/ankle signal.
    return torch.cat(
        (c[..., :5], c[..., 5:11].masked_fill(use, 0.0), c[..., 11:]), dim=-1
    )
