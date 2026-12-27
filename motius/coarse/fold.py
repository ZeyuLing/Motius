"""Resolve shoulder positions where a folded arm has no above-ground elbow."""

import numpy as np
from scipy.ndimage import maximum_filter1d

from .continuity import matrix
from .kinematics import norm, shortest_arc, unit, vec


def capacity(start, target, a, b):
    """Height of the topmost elbow on the IK circle, and reach slack."""
    ray = target - start
    raw = norm(ray)
    vertical = unit(ray)[..., 1]
    d = raw.clip(abs(a - b) + 1.0e-5, a + b - 1.0e-5)
    off = (d * d + a * a - b * b) / (2 * d)
    top = (
        start[..., 1]
        + off * vertical
        + np.sqrt(np.maximum(0, (a * a - off * off) * (1 - vertical * vertical)))
    )
    return top, np.minimum(raw - abs(a - b), a + b - raw)


def unfold(g, x, b, base, target):
    """Move a clavicle only if no swivel can keep the elbow above the floor.

    A wrist just below the shoulder can force the elbow down through
    the floor even when both endpoints clear it. Search for one small
    shoulder adjustment over each such interval. Preserve the target
    and the bone lengths, and reject any loss of existing reach.
    """
    parent = base - 1
    a, d = norm(b[base + 1]), norm(b[base + 2])
    start = x[:, base]
    if min(a, d, norm(b[base])) < 0.001 or np.min(start[:, 1]) > a + 0.001:
        return
    top, reach = capacity(start, target, a, d)
    bad = (top < 0.001) | (start[:, 1] < 0)
    if not bad.any():
        return
    support = maximum_filter1d(bad.astype(np.uint8), 17, mode="constant") > 0
    spans = np.flatnonzero(np.diff(np.r_[False, support, False])).reshape(-1, 2)
    for start_i, end_i in spans:
        ix = slice(start_i, end_i)
        ids = np.flatnonzero(bad[ix])
        axis = x[ix, base] - x[ix, parent]
        y = unit(axis[ids[len(ids) // 2]])
        v = unit(np.cross(y, np.eye(3)[np.argmin(abs(y))]))
        w = np.cross(y, v)
        phase = np.arange(24) * np.pi / 12
        directions = np.cos(phase[:, None]) * v + np.sin(phase[:, None]) * w
        steps = np.deg2rad([0, 3, 6, 9, 12, 15, 18, 21, 24, 28, 32, 36, 41, 46, 52, 60])
        rv = (directions[None] * steps[:, None, None]).reshape(-1, 3)
        t = np.arange(len(axis))
        dist = np.maximum(0, np.maximum(ids.min() - t, t - ids.max()))
        scale = np.cos(0.5 * np.pi * np.clip((dist - 1) / 8.0, 0.0, 1.0)) ** 2
        # A single smooth shoulder displacement over each contiguous issue.
        cost = norm(rv) ** 2
        for lo in range(0, len(axis), 128):
            window = slice(lo, lo + 128)
            u = scale[window][None, :, None]
            # Unit angular fade at the interval centre, with a smooth approach and exit.
            s = x[ix, parent][window][None] + vec(
                matrix(rv[:, None, :] * u), axis[window][None]
            )
            high, available = capacity(s, target[ix][window], a, d)
            clearance = np.minimum(high, s[..., 1])
            residual = (
                1e5 * np.maximum(0, 0.006 - clearance) ** 2
                + 120 * np.maximum(0, 0.020 - clearance) ** 2
            )
            residual += (
                1e5
                * np.maximum(0, np.minimum(reach[ix][window], 0.002) - available) ** 2
            )
            cost += residual.sum(1)
            lost = available < np.minimum(reach[ix][window], 0.00001) - 1e-8
            worsens = (
                clearance
                < np.minimum(np.minimum(top[ix][window], start[ix][window, 1]), 0.0)
                - 1e-8
            )
            cost[(lost | worsens).any(1)] = np.inf
        best = np.argmin(cost)
        if best and np.isfinite(cost[best]):
            turned = vec(matrix(rv[best] * scale[:, None]), axis)
            g[ix, parent] = shortest_arc(axis, turned) @ g[ix, parent]
            x[ix, base] = x[ix, parent] + vec(g[ix, parent], b[base])
