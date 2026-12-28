"""Conservative separation for a rigid segment on a rotating skeleton.

Use linear root interpolation and shortest local rotation arcs. The certificate
covers the same capsule proxies and floor as handheld._path. It says nothing
about a skin mesh, body self-collision or forces on the blade.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .continuity import matrix, orthogonalize, rotvec
from .grasp import BASES
from .handheld import _gaps
from .kinematics import fk, norm, to_global, tr, vec


@dataclass(frozen=True)
class Separation:
    lower: float
    sampled: float
    samples: int
    depth: int


def _speed(delta, travel, rig, wrist, radius):
    """Bound the change of the minimum gap in metres per input frame.

    Add local angular speeds along each chain. An offset of length L
    contributes at most L times its parent's angular speed. A point on a
    segment moves at most as fast as its faster endpoint. Distances are
    1-Lipschitz in each endpoint set and taking the minimum retains that
    bound. Common root translation cancels except for the floor.
    """
    omega = norm(delta)
    v = np.zeros_like(omega)
    size = norm(np.asarray(rig.offsets, float))
    for j, p in enumerate(rig.parents[1:], 1):
        omega[:, j] += omega[:, p]
        v[:, j] = v[:, p] + size[j] * omega[:, p]
    tool = v[:, wrist] + radius * omega[:, wrist]
    body = v.max(1)
    return np.maximum(tool + body, np.maximum(tool, body) + abs(travel[:, 1]))


def _bounds(x0, x1, v, width):
    # Minimize the maximum of the two endpoint Lipschitz cones.
    return np.minimum(np.minimum(x0, x1), 0.5 * (x0 + x1 - v * width))


def clearance(local, root, rig, wrist, axis, grip, forward, tail, envelope):
    """Prove non-intersection on the interpolated clip or reject it.

    Work in double precision after projecting the stored rotations onto
    SO(3). Use a 10 micrometre numerical margin at the capsule boundaries.
    A depth limit bounds work on near tangencies. Unresolved cases fail.
    """
    butt = grip.offset - tail * axis
    tip = grip.offset + forward * axis
    radius = max(norm(butt), norm(tip))
    digit = wrist + BASES[:, None] + np.arange(4)

    def sample(q, r):
        world = to_global(q, rig.parents)
        x = fk(world, rig.offsets, r, rig.parents)
        g = world[:, wrist]
        a = x[:, wrist] + vec(g, butt)
        b = x[:, wrist] + vec(g, tip)
        d = _gaps(x, wrist, a, b, envelope)
        return np.minimum(d, x[:, digit, 1].min((1, 2)) - grip.pad)

    margin = 0.00001
    floor = sampled = np.inf
    deepest = 0
    total = 0
    for block in range(0, len(root) - 1, 64):
        q = orthogonalize(local[block : block + 65])
        r = np.asarray(root[block : block + 65], float)
        val = sample(q, r)
        n = len(q) - 1
        delta = rotvec(tr(q[:-1]) @ q[1:])
        travel = np.diff(r, axis=0)
        v = _speed(delta, travel, rig, wrist, radius)
        ix = np.arange(n)
        a = np.zeros(n)
        x0, x1 = val[:-1], val[1:]
        total += len(val)
        for depth in range(13):
            width = 2.0 ** (-depth)
            deepest = max(deepest, depth)
            if not np.isfinite(val).all() or val.min() < margin:
                raise ValueError(
                    "Tool clearance is too small along the interpolated path"
                )
            sampled = min(sampled, float(val.min()))
            low = _bounds(x0, x1, v[ix], width) - margin
            resolved = low >= 0
            if resolved.any():
                floor = min(floor, float(low[resolved].min()))
            if resolved.all():
                break
            if depth == 12:
                raise ValueError("Could not certify continuous tool clearance")
            u = ~resolved
            a = a[u]
            ix = ix[u]
            mid = a + 0.5 * width
            val = np.empty(len(ix))
            for k in range(0, len(ix), 256):
                t = slice(k, k + 256)
                j = ix[t]
                h = mid[t, None]
                z = q[j] @ matrix(h[:, None, :] * delta[j])
                val[t] = sample(z, r[j] + h * travel[j])
            total += len(val)
            x0, x1 = np.r_[x0[u], val], np.r_[val, x1[u]]
            ix = np.tile(ix, 2)
            a = np.r_[a, mid]
    if not np.isfinite(floor):
        raise ValueError("Missing intervals for tool clearance")
    return Separation(floor, sampled, total, deepest)
