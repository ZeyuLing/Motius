"""Bound the cost of a missed free swing while keeping prescribed poses intact."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .continuity import feasible_pole, matrix, orthogonalize, relax_limb, rotvec
from .kinematics import (
    BASES,
    BODY73,
    PARENT,
    norm,
    shortest_arc,
    to_global,
    tr,
    unit,
    vec,
)


def _fix(h, rhs, mask, value):
    """Eliminate coordinates with known values from a lower banded SPD system."""
    h, rhs = h.copy(), rhs.copy()
    fixed = np.zeros_like(rhs)
    fixed[mask] = value[mask]
    for d in range(1, len(h)):
        a = h[d, :-d]
        weight = a if rhs.ndim == 1 else a[:, None]
        rhs[:-d] -= weight * fixed[d:]
        rhs[d:] -= weight * fixed[:-d]
        a[mask[:-d] | mask[d:]] = 0.0
    h[0, mask] = 1.0
    rhs[mask] = fixed[mask]
    return h, rhs


def _arc(actual, goal, valid, miss, weight, stiffness, lower):
    """Fit an endpoint correction with acceleration and output jerk penalties.

    Work in O(T) memory. The vertical component also has a floor inequality
    for the lowest descendant at a fixed world orientation. Retain violated
    bounds as equalities in the next solve. This is a candidate generator,
    and the accept step checks the actual nonlinear motion.
    """
    n = len(actual)
    gain = np.clip((miss - 0.012) / 0.033, 0, 1)
    gain = gaussian_filter1d(maximum_filter1d(gain, 7), 1.8, mode="nearest")
    gain = gain**2 * (3.0 - 2.0 * gain)
    fixed = ~valid | (gain < 1e-4)
    h = np.zeros((4, n))
    h[0] = 1 / gain.clip(0.001, 1)
    rhs = weight * (goal - actual)
    for kernel, factor in [
        ([1.0, -2.0, 1.0], stiffness),
        ([-1.0, 3.0, -3.0, 1.0], 0.6 * stiffness),
    ]:
        width = n - len(kernel) + 1
        change = np.diff(actual, n=3, axis=0) if len(kernel) == 4 else None
        for i, coef in enumerate(kernel):
            ix = slice(i, i + width)
            for j, v in enumerate(kernel[i:]):
                h[j, ix] += coef * v * factor
            if change is not None:
                rhs[ix] -= coef * factor * change
    h, rhs = _fix(h, rhs, fixed, np.zeros_like(actual))
    delta = solveh_banded(h, rhs, lower=True)
    active = np.zeros(n, dtype=bool)
    for _ in range(6):
        below = (delta[:, 1] < lower - 1e-8) & ~fixed
        if not below.any():
            break
        active |= below
        delta[:, 1] = solveh_banded(*_fix(h, rhs[:, 1], active, lower), lower=True)
    delta[:, 1] = np.maximum(delta[:, 1], lower)
    return delta


def _rates(pose):
    return np.arccos(
        ((np.sum(pose[1:] * pose[:-1], axis=(-1, -2)) - 1) * 0.5).clip(-1, 1)
    )


def _errors(mid, tip, goal):
    delta = tip - goal
    distance = norm(delta)
    return np.array(
        [
            distance.mean(),
            distance.max(),
            norm(np.diff(delta, axis=0)).mean(),
            norm(np.diff(np.stack((mid, tip), axis=1), n=3, axis=0)).sum(),
        ]
    )


def _relative(parent, upper, lower, end):
    return np.stack((tr(parent) @ upper, tr(upper) @ lower, tr(lower) @ end), 1)


def _cut_back(upper, lower, m, n, parent, end, start, first, second, free, low, limit):
    """Reduce the rotation step locally around a floor or angular violation."""
    move_a = rotvec(m @ tr(upper))
    move_b = rotvec(n @ tr(lower))
    gain = free.astype(float)
    for _ in range(9):
        a = matrix(move_a * gain[:, None]) @ upper
        b = matrix(move_b * gain[:, None]) @ lower
        p = start + vec(a, first)
        q = p + vec(b, second)
        pose = _relative(parent, a, b, end)
        hit = ((p[:, 1] < 0) | (q[:, 1] < low - 1.0e-9)) & free
        fast = (_rates(pose) > limit).any(1)
        if not hit.any() and not fast.any():
            return pose, gain > 0
        bad = np.r_[False, fast] | np.r_[fast, False] | hit
        gain *= 1.0 - 0.84 * gaussian_filter1d(
            maximum_filter1d(bad.astype(float), 3), 1.6
        )
        gain[hit] *= 0.22
        gain[gain < 0.002] = 0.0
        if gain.max() < 0.1:
            break
    return None


def rescue(output, rig):
    """Restore large reachable excursions lost in otherwise free motion.

    Work on a full chain at a time. Keep the root, trunk, hand and foot
    world orientations, finger poses and every constrained frame. Compare
    FK after casting to the playback precision, including all descendants.
    """
    if len(output.root) < 5 or output.residual.max() < 0.035:
        return
    local = output.local
    g = to_global(orthogonalize(local[:, BODY73].astype(float)))
    xyz = rig.positions(local, output.root).astype(float)
    speeds = _rates(local[:, BODY73].astype(float))
    for j, base in enumerate(BASES):
        _limb(output, rig, local, g, xyz, speeds, j, base)


def _limb(output, rig, local, g, xyz, speeds, j, base):
    free = ~(output.required[:, j] | output.support[:, j])
    if output.residual[free, j].max(initial=0) < 0.035:
        return
    triple = BODY73[base : base + 3]
    parent = g[:, PARENT[base]]
    upper, lower, end = np.moveaxis(g[:, base : base + 3], 1, 0)
    start, mid, tip = np.moveaxis(xyz[:, triple], 1, 0)
    first, second = rig.body[base + 1 : base + 3].astype(float)
    a, b = norm(first), norm(second)
    if min(a, b) < 0.001:
        return
    goal = output.goals[:, j]
    dist = norm(goal - start)
    excess = np.maximum(0.0, np.maximum(dist - a - b, abs(a - b) - dist))
    miss = (norm(tip - goal) - excess).clip(0) * free
    if miss.max() < 0.035:
        return
    h = triple[-1]
    low = xyz[:, h : (63, 36, 73, 68)[j], 1].min(-1)
    need = tip[:, 1] - low.clip(min=0)
    axis = unit(tip - start)
    normal = mid - start
    pole = unit(normal - (normal * axis).sum(-1, keepdims=True) * axis)
    valid = free & (norm(pole) > 0.999) & (norm(tip - start) > 0.001)
    before = _errors(mid, tip, goal)
    peak = speeds[:, base : base + 3].max()
    p99 = np.percentile(speeds, 99)

    original = local[:, triple].astype(float)
    distal = original[:, 0] @ original[:, 1] @ original[:, 2]

    def accept(pose, use):  # Changes are committed only after FK verification.
        if not use.any():
            return False
        pose = pose.astype(local.dtype)
        pose[~use] = local[~use][:, triple]
        chain = pose.astype(float)
        if np.max(np.abs(chain[:, 0] @ chain[:, 1] @ chain[:, 2] - distal)) > 1e-6:
            return False
        candidate = speeds.copy()
        candidate[:, base : base + 3] = _rates(chain)
        if (
            candidate[:, base : base + 3].max() > peak + 1e-7
            or np.percentile(candidate, 99) > p99 + 1e-7
        ):
            return False
        trial = local.copy()
        trial[:, triple] = pose
        y = rig.positions(trial, output.root).astype(float)
        if np.any(y[:, triple[1], 1] < np.minimum(0, mid[:, 1]) - 2e-7) or np.any(
            y[:, h : (63, 36, 73, 68)[j], 1].min(1) < np.minimum(0, low) - 2e-7
        ):
            return False
        new_tip = y[:, h]
        after = _errors(y[:, triple[1]], new_tip, goal)
        if np.any(after > before + 1e-7) or (
            before[1] - after[1] < 0.001 and after[0] > 0.92 * before[0]
        ):
            return False
        local[:, triple] = pose
        speeds[:] = candidate
        output.residual[use, j] = norm(new_tip[use] - goal[use])
        return True

    for w, s in ((1.0, 0.6), (0.87, 2.0), (0.75, 8.0), (0.55, 25.0)):
        delta = _arc(tip, goal, valid, miss, w, s, need - tip[:, 1])
        target = tip + delta - start
        d = norm(target).clip(abs(a - b) + 0.00005, a + b - 0.00005)
        u = unit(target)
        use = valid & (norm(delta) > 1e-7) & (norm(u) > 0.999)
        # Transport the previous bend plane, keeping the same side of the limb.
        turn = shortest_arc(axis, u)
        t = (a * a - b * b + d * d) / (2 * d)
        radius = np.sqrt(np.maximum(0, a * a - t * t))
        center = start + u * t[:, None]
        bend = feasible_pole(vec(turn, pole), u, center, radius, mid, minimum_y=0.001)
        p = center + bend * radius[:, None]
        q = start + u * d[:, None]
        use &= (p[:, 1] >= 0) & (q[:, 1] >= need - 1.0e-8)
        if not use.any():
            continue
        p[~use] = mid[~use]
        q[~use] = tip[~use]
        m = shortest_arc(mid - start, p - start) @ upper
        n = shortest_arc(tip - mid, q - p) @ lower
        if accept(_relative(parent, m, n, end), use):
            break
        current = g.copy()
        current[:, base] = m
        current[:, base + 1] = n
        relax_limb(
            current,
            rig.body,
            base,
            start[:, 1],
            clearance=0.001,
            limit=np.rad2deg(peak) * 0.78,
            rounds=22,
        )
        oriented = _relative(parent, current[:, base], current[:, base + 1], end)
        if accept(oriented, use):
            break
        reduced = _cut_back(
            upper,
            lower,
            m,
            n,
            parent,
            end,
            start,
            first,
            second,
            use,
            need,
            np.maximum(0.97 * peak, speeds[:, base : base + 3] + 1.0e-5),
        )
        if reduced is not None and accept(*reduced):
            break
