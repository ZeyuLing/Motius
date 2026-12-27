"""Collision checks for a visible spherical head on a finite shaft.

Lengths are in metres. These are conservative skeletal capsules, not a mesh.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .continuity import matrix
from .interaction import orientation
from .kinematics import norm, shortest_arc, to_global, to_local, unit, vec
from .program import sample_track
from .surface import _choose

# The gripping hands are attached to the cylinder. The proxy omits the
# distal forearms and hands on those sockets.
BODY = (
    (0, 4, 0.094),
    (4, 6, 0.066),
    (6, 8, 0.081),
    (4, 10, 0.044),
    (4, 37, 0.044),
    (10, 11, 0.037),
    (37, 38, 0.037),
    (63, 64, 0.057),
    (64, 65, 0.047),
    (68, 69, 0.057),
    (69, 70, 0.047),
    (65, 67, 0.032),
    (70, 72, 0.032),
)


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _end(x, a, v):
    s = x - a
    t = np.clip(_dot(s, v) / _dot(v, v).clip(1.0e-16), 0.0, 1.0)
    return norm(s - t[..., None] * v)


def segments(a, b, s, t):
    """Exact distance between two (possibly degenerate) finite segments."""
    u, v, w = b - a, t - s, a - s
    uu, vv, uv = _dot(u, u), _dot(v, v), _dot(u, v)
    uw, vw = _dot(u, w), _dot(v, w)
    det = uu * vv - uv * uv
    lam = (uv * vw - vv * uw) / det.clip(1.0e-16)
    mu = (uu * vw - uv * uw) / det.clip(1.0e-16)
    middle = (det > 1.0e-16) & (lam >= 0) & (lam <= 1) & (mu >= 0) & (mu <= 1)
    other = np.minimum(
        np.minimum(_end(a, s, v), _end(b, s, v)),
        np.minimum(_end(s, a, u), _end(t, a, u)),
    )
    return np.where(middle, norm(w + u * lam[..., None] - v * mu[..., None]), other)


def clearance(a, b, base, head, r, h):
    v = segments(a, b, base, head) - r
    return np.minimum(v, _end(head, a, b - a) - h)


def geometry(program, offset=None):
    pins = [k for k in program.bindings if "shaft_length" in k or "head_radius" in k]
    if not pins:
        return None
    n = program.frames
    if len(pins) != 2 or {b["joint"] for b in pins} != {"Lhand", "Rhand"}:
        raise ValueError("Expected a single rigid two-handed carrier")
    t = np.arange(n)
    out = None
    for b in pins:
        if b["start"] != 0 or b["end"] != n - 1 or b.get("space", "world") != "world":
            raise ValueError("The inferred two-hand shaft covers the whole program")
        vals = np.array(
            [b.get(k, 0) for k in ("shaft_length", "head_radius", "cylinder_radius")],
            float,
        )
        if vals.shape != (3,) or not (np.isfinite(vals).all() and np.all(vals > 0)):
            raise ValueError("Invalid handle geometry")
        l, h, r = vals
        base = sample_track(b["track"], t)
        if offset is not None:
            d = np.asarray(offset)
            if d.shape != base.shape or not np.isfinite(d).all():
                raise ValueError("Invalid carrier displacement")
            base = base + d
        head = base + l * orientation(b["carrier"], t)[:, :, 2]
        if out is not None and (
            not np.allclose(base, out[0], atol=1e-6, rtol=0)
            or not np.allclose(head, out[1], atol=1e-6, rtol=0)
            or r != out[2]
            or h != out[3]
        ):
            raise ValueError("Inconsistent handles")
        out = (base, head, r, h)
    return out


def gaps(x, tool):
    base, head, r, h = tool
    a, b, w = np.asarray(BODY).T
    return (
        clearance(
            x[:, a.astype(int)], x[:, b.astype(int)], base[:, None], head[:, None], r, h
        )
        - w
    )


def _swivel(a, b, c, tool, floor):
    base, head, r, h = tool
    # A common rotation about the hip-ankle axis preserves both lengths.
    axis = unit(c - a)

    def cost(theta):
        x = a[:, None] + vec(matrix(theta[..., None] * axis[:, None]), (b - a)[:, None])
        top = clearance(a[:, None], x, base[:, None], head[:, None], r, h) - 0.057
        bottom = clearance(x, c[:, None], base[:, None], head[:, None], r, h) - 0.047
        gap = np.minimum(top, bottom)
        if floor:
            gap = np.minimum(gap, x[..., 1])
        return gap

    n = len(a)
    q = np.zeros(n)
    bad = cost(q[:, None])[:, 0] < 0
    if not bad.any():
        return q
    # Search only near the hazard and reject a large unnatural knee flip.
    theta = np.deg2rad(np.arange(-38, 39, dtype=float))
    feasible = cost(theta[None, :])
    scores = (
        np.maximum(0.007 - feasible, 0) ** 2 * 4e5 + (feasible < 0) * 1000.0 + theta**2
    )
    z = _choose(scores, theta, smooth=19)
    best = z
    if np.min(feasible.max(1)) < 0:
        return q
    # Smooth the extra swivel in both directions. Collisions can move to a
    # neighbouring frame, so test the resulting continuous angle sequence.
    for width in (3.0, 2.0, 1.0, 0.5):
        s = gaussian_filter1d(z, width, mode="nearest")
        if (cost(s[:, None]) >= 0).all():
            best = s
            break
    return best


def avoid(rig, q, root, tool, floor=True):
    """Only adjust a knee if a capsule intersects. Keep all four sockets fixed."""
    x = rig.positions(q, root)
    g = gaps(x, tool)
    if not (g < 0).any():
        return q, 0
    world = to_global(q.astype(float), rig.parents)
    result = q.copy()
    for j, k in [(63, 7), (68, 9)]:
        if not (g[:, k : k + 2] < 0).any():
            continue
        a, b, c = np.moveaxis(x[:, j : j + 3], 1, 0)
        theta = _swivel(a, b, c, tool, floor)
        if not theta.any():
            continue
        turn = matrix(theta[:, None] * unit(c - a))
        rays = unit(x[:, j + 1 : j + 3] - x[:, j : j + 2])
        delta = shortest_arc(rays, vec(turn[:, None], rays))
        world[:, j : j + 2] = delta @ world[:, j : j + 2]
        out = to_local(world, rig.parents)
        active = abs(theta) > 1.0e-8
        result[active, j : j + 3] = out[active, j : j + 3]
    error = gaps(rig.positions(result, root), tool)
    return result, int((error < -0.00001).sum())
