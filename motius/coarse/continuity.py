"""Resolve unconstrained rotations without moving controlled joint centres."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from .kinematics import BASES, BENDS, PARENT, norm, shortest_arc, tr, unit, vec


def rotvec(m):
    if not m.size:
        return np.zeros((*m.shape[:-2], 3))
    return (
        Rotation.from_matrix(m.reshape(-1, 3, 3)).as_rotvec().reshape(*m.shape[:-2], 3)
    )


def matrix(v):
    return (
        Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape[:-1], 3, 3)
    )


def orthogonalize(rot):
    """Remove round-off before iterating world ↔ local frame transforms.

    A transpose is the inverse only on SO(3). Repeated products with a
    float32 frame and its transpose can amplify a tiny symmetric error.
    """
    return matrix(rotvec(np.asarray(rot, dtype=np.float64)))


def _gate(speed, start=30.0, stop=65.0):
    t = ((np.rad2deg(speed) - start) / (stop - start)).clip(0.0, 1.0)
    t = t * t * (3 - 2 * t)
    return maximum_filter1d(np.maximum(np.r_[0.0, t], np.r_[t, 0.0]), 5, mode="nearest")


def lift_twist(r, bone, limit=30.0):
    """Parallel transport around the observed bone axis, preserving its swing exactly."""
    if len(r) < 3:
        return r
    axis = unit(vec(r, bone))
    lift = shortest_arc(axis[:-1], axis[1:]) @ r[:-1]
    # Residual between adjacent orientations after removing minimum swing.
    delta = (rotvec(r[1:] @ tr(lift)) * axis[1:]).sum(-1)
    angle = np.r_[0.0, delta.cumsum()]
    weight = _gate(abs(delta), limit, limit * 2)
    correction = (gaussian_filter1d(angle, 1.55, mode="nearest") - angle) * weight
    return matrix(axis * correction[:, None]) @ r


def ease_rotation(r, limit=40.0, rounds=6, fixed=None):
    """Reduce isolated angular impulses along geodesics, without Euclidean matrix blending."""
    if len(r) < 3:
        return r
    r = np.array(r, dtype=np.float64, copy=True)
    for _ in range(rounds):
        delta = rotvec(r[1:] @ tr(r[:-1]))
        excess = np.maximum(0, norm(delta) - np.radians(limit))
        if not (excess > 0.0005).any():
            break
        step = 0.38 * excess[:, None] * unit(delta)
        offset = np.zeros_like(delta, shape=(len(r), 3))
        offset[:-1] += step
        offset[1:] -= step
        if fixed is not None:
            offset[fixed] = 0.0
        r = matrix(offset) @ r
    return r


def smooth_limb_twist(g, bones, frozen_upper=False):
    """Input and output are world orientations, with immutable limb directions."""
    for joints in (BASES, BENDS):
        for j in joints[2:] if frozen_upper else joints:
            parent = g[:, PARENT[j]]
            r = tr(parent) @ g[:, j]
            g[:, j] = parent @ lift_twist(r, bones[j + 1])


def smooth_ends(g, curves, frozen_upper=False, limit=42.0):
    for j, i in ((7, 0), (15, 1), (11, 2), (22, 3), (18, 4), (23, None), (19, None)):
        if frozen_upper and j < 16:
            continue
        if i is not None and np.any(curves[:, 33 + 6 * i : 39 + 6 * i]):
            continue
        parent = g[:, PARENT[j]]
        r = tr(parent) @ g[:, j]
        goal = parent @ ease_rotation(r, limit)
        if j in (22, 18):
            # Preserve the local toe articulation.
            g[:, j + 1] = goal @ tr(g[:, j]) @ g[:, j + 1]
        g[:, j] = goal


def ground_hands(g, rig, local, x, clearance=0.002, continuity=True, locked=None):
    """Rotate free wrists to keep the full set of articulated fingers above the plane."""
    for j, start, end in [(15, 39, 63), (11, 12, 36)]:
        wrist = x[:, j]
        fixed = np.zeros(len(g), bool) if locked is None else locked[:, int(j == 11)]
        if fixed.all():
            continue
        if wrist[:, 1].min() > 0.29:
            continue
        # Offset of every fingertip in the wrist frame. Finger rotations stay fixed.
        rel = np.zeros((len(g), end - start, 3), float)
        rot = np.zeros((len(g), end - start, 3, 3), float)
        rot[:, 0] = np.eye(3)
        for i in range(1, end - start):
            p = rig.parents[start + i] - start
            rel[:, i] = rel[:, p] + vec(rot[:, p], rig.offsets[start + i])
            rot[:, i] = rot[:, p] @ local[:, start + i]
        # The nearest orientation above the floor is ambiguous when the
        # fingers point straight down. Alternate cone and angular projections
        # in the forearm frame so the wrist does not snap to the opposite side.
        for iteration in range(10 if continuity else 1):
            if iteration:
                prior = tr(g[:, j - 1]) @ g[:, j]
                after = ease_rotation(prior, 40.0)
                if abs(after - prior).max() < 0.0001:
                    break
                g[~fixed, j] = g[~fixed, j - 1] @ after[~fixed]
            rays = vec(g[:, j, None], rel[:, 1:])
            row = np.arange(len(g))
            for _ in range(6):
                k = np.argmin(rays[..., 1], axis=1)
                point = rays[row, k]
                h = np.maximum(0, wrist[:, 1] - clearance)
                if np.min((point[:, 1] + h)[~fixed]) > -1e-6:
                    break
                direction = unit(point)
                lateral = unit(direction[:, ::2])
                lateral[norm(lateral) < 0.5] = (0.0, 1.0)
                y = np.maximum(direction[:, 1], -h / np.maximum(norm(point), 1e-8))
                lift = direction.copy()
                lift[:, ::2] = lateral * np.sqrt(np.maximum(0.0, 1 - y * y))[:, None]
                lift[:, 1] = y
                turn = shortest_arc(direction, lift)
                turn[fixed] = np.eye(3)
                g[:, j] = turn @ g[:, j]
                rays = vec(turn[:, None], rays)


def transport_pole(pole, direction):
    """Interpolate the elbow/knee branch in the normal plane of the limb line."""
    if len(pole) < 3:
        return pole
    prev = vec(shortest_arc(direction[:-1], direction[1:]), pole[:-1])
    signed = (np.cross(prev, pole[1:]) * direction[1:]).sum(-1)
    diff = np.arctan2(signed, (prev * pole[1:]).sum(-1))
    if np.max(abs(diff)) < np.radians(42.0):
        return pole
    a = np.r_[0.0, np.cumsum(diff)]
    weight = _gate(abs(diff), 38.0, 75.0)
    move = (gaussian_filter1d(a, 1.25, mode="nearest") - a) * weight
    return vec(matrix(direction * move[:, None]), pole)


def tuck(g, x, rig, explicit):
    """Tuck the head on inverted frames before considering pelvis displacement."""
    neck = x[:, 5]
    end = x[:, 7] + vec(g[:, 7], rig.offsets[8])
    if end[:, 1].min() >= 0.01:
        return
    axis = -g[:, 4, :, 0]
    h = end - neck
    # Distribute flexion over the last spine-to-neck link and head. At
    # inversion, prefer a forward tuck over extending the neck backwards.
    flex = np.deg2rad(np.linspace(0.0, 78.0, 27))
    valid = (g[:, 4, 1, 2] < -0.3) & ~explicit
    candidate = matrix(axis[:, None] * flex[None, :, None])
    height = neck[:, 1:2] + vec(candidate, h[:, None])[..., 1]
    need = np.maximum(0.015 - height, 0.0)
    choice = np.argmin(need * need + 0.00075 * flex**2, axis=1)
    angle = flex[choice] * valid
    angle = np.maximum(angle, gaussian_filter1d(angle, 2.35, mode="nearest"))
    angle = np.minimum(gaussian_filter1d(angle, 0.7, mode="nearest"), np.radians(78.0))
    angle[explicit] = 0
    if not angle.any():
        return
    for joint, fraction in ((5, 0.78), (6, 0.95), (7, 1.0)):
        g[:, joint] = matrix(axis * (angle * fraction)[:, None]) @ g[:, joint]
    for joint in (6, 7):
        x[:, joint] = x[:, joint - 1] + vec(g[:, joint - 1], rig.body[joint])


def feasible_pole(pole, direction, center, radius, prior, minimum_y=0.012):
    """Choose one smooth path on the allowed elbow/knee arcs, including limits.

    Greedy per-frame clipping can jump between two opposite arc ends when
    the unconstrained joint is below ground. Dynamic programming includes
    the original solution wherever it is feasible. O(T*K*K) with K=22,
    invoked only on limbs with an actual violation.
    """
    n = len(pole)
    height = center[:, 1] + radius * pole[:, 1]
    bad = height < minimum_y
    if not bad.any():
        return pole
    vertical = np.array([0.0, 1.0, 0.0]) - direction * direction[:, 1:2]
    size = norm(vertical)
    up = unit(vertical)
    up[size < 1e-6] = pole[size < 1e-6]
    side = np.cross(up, direction)
    cap = ((minimum_y - center[:, 1]) / np.maximum(radius * size, 1e-9)).clip(-1.0, 1.0)
    bound = np.arccos(cap)
    angles = bound[:, None] * np.linspace(-1.0, 1.0, 21)
    candidates = up[:, None] * np.cos(angles[:, :, None]) + side[:, None] * np.sin(
        angles[:, :, None]
    )
    first = np.where(bad[:, None], candidates[:, 10], pole)
    candidates = np.concatenate((first[:, None], candidates), 1)
    # Outside the affected spans the learned pose is unchanged.
    movable = maximum_filter1d(bad.astype(np.int8), 13, mode="nearest") > 0
    q = center[:, None] + radius[:, None, None] * candidates
    preferred = center + radius[:, None] * pole
    costs = np.sum((q - preferred[:, None]) ** 2, axis=-1)
    costs += 0.4 * np.sum((q - prior[:, None]) ** 2, axis=-1)
    costs[~movable, 1:] = 1e6
    indices = np.empty_like(costs, dtype=np.int32)
    weight = costs[0]
    for i in range(1, n):
        # A velocity penalty is invariant to a common translation.
        d = q[i - 1, :, None] - q[i, None]
        energy = (d * d).sum(-1)
        transition = weight[:, None] + 5 * energy + 36 * np.maximum(0.0, energy - 0.018)
        indices[i] = np.argmin(transition, axis=0)
        weight = costs[i] + transition.min(axis=0)
    best = np.empty(n, dtype=np.int32)
    best[-1] = np.argmin(weight)
    for i in range(n - 1, 0, -1):
        best[i - 1] = indices[i, best[i]]
    return candidates[np.arange(n), best]


def floor_tuck(g, x, rig, explicit, cap):
    """Smallest extra whole-neck turn when root travel alone cannot clear the crown."""
    center = x[:, 5]
    end = x[:, 7] + vec(g[:, 7], rig.offsets[8])
    if np.min(end[:, 1]) + cap >= 0.009:
        return
    ray = end - center
    direction = unit(ray)
    y = ((0.012 - cap - center[:, 1]) / np.maximum(norm(ray), 1e-8)).clip(-1, 1)
    angle = np.maximum(0, np.arcsin(y) - np.arcsin(direction[:, 1].clip(-1, 1)))
    axis = np.cross(direction, np.array([0.0, 1.0, 0.0]))
    axis = np.where((norm(axis) < 1.0e-7)[:, None], -g[:, 4, :, 0], unit(axis))
    # Free this direction only if forward flexion and the full correction
    # budget would still leave a penetration. Spread the turn into its neighbors.
    move = angle[:, None] * axis
    soft = gaussian_filter1d(move, 1.25, axis=0, mode="nearest")
    missing = np.maximum(0.0, angle - (axis * soft).sum(-1))
    rot = matrix(soft + axis * missing[:, None])
    rot[explicit] = np.eye(3)
    for j in (5, 6, 7):
        g[:, j] = rot @ g[:, j]
    for j in (6, 7):
        x[:, j] = x[:, j - 1] + vec(g[:, j - 1], rig.body[j])


def relax_limb(
    g, bones, base, start_height, clearance=0.002, limit=46.0, rounds=28, swivel=True
):
    """Descend on two-bone IK's three free rotational degrees of freedom.

    A common rotation around the line to the target and independent axial
    twists leave the endpoint and all bone lengths invariant. Penalize only
    excessive local joint steps. An accepted swivel must also clear the floor.
    """
    if len(g) < 3:
        return
    parent = g[:, PARENT[base]]
    upper = g[:, base]
    lower = g[:, base + 1]
    end = g[:, base + 2]
    a, b = bones[base + 1 : base + 3]
    axis = unit(vec(upper, a) + vec(lower, b))
    cutoff = np.radians(limit)
    for i in range(rounds):
        # Express desired local rotation changes in the common world frame.
        prior = np.stack((parent, upper, lower), axis=1)
        local = tr(prior) @ np.stack((upper, lower, end), axis=1)
        delta = rotvec(local[1:] @ tr(local[:-1]))
        excess = np.maximum(0.0, norm(delta) - cutoff)
        if excess.max() < 0.002:
            break
        force = unit(delta) * excess[..., None]
        diff = np.zeros((len(g), 3, 3), float)
        diff[:-1] += force
        diff[1:] -= force
        world = vec(prior, diff)
        ga = world[:, 0] - world[:, 1]
        gb = world[:, 1] - world[:, 2]
        first, second = unit(vec(upper, a)), unit(vec(lower, b))
        ma = (ga * first).sum(-1, keepdims=True) * first
        mb = (gb * second).sum(-1, keepdims=True) * second
        if not swivel:
            upper[:] = matrix(0.17 * ma) @ upper
            lower[:] = matrix(0.17 * mb) @ lower
            continue
        common = 0.5 * ((ga + gb) * axis).sum(-1, keepdims=True) * axis
        swing = matrix(0.18 * common)
        if clearance is not None:
            hit = start_height + vec(swing, vec(upper, a))[:, 1] < clearance
            swing[hit] = np.eye(3)
        upper[:] = swing @ matrix(0.105 * ma) @ upper
        lower[:] = swing @ matrix(0.105 * mb) @ lower


def soften_fold(parent, rotations, bones, start, goal, free, clearance, floor=True):
    """Try a proximal correction of a folded wrist in a free interval.

    Near full flexion the reachable wrist sphere has an inner boundary.
    A straight blend of two feasible objectives can intersect this sphere
    and flip the elbow. Minimize local rotation increments jointly with
    robust position and velocity errors, keeping the hand frame unchanged.
    Reject candidates that would trade away tracking, smoothness or clearance.
    """
    if len(start) < 3 or not free.any():
        return None
    first, second = bones
    length = norm(first) + norm(second)
    if length < 1e-5:
        return None
    upper, lower, hand = np.moveaxis(rotations, 1, 0)
    raw_a, raw_b = upper, lower
    target = goal - start
    offset = vec(upper, first) + vec(lower, second)
    gap = norm(offset) - abs(norm(first) - norm(second))
    near = (gap < 0.20 * length) & free
    if not near.any():
        return None

    def relative(a, b):
        parents = np.stack((parent, a, b), 1)
        local = tr(parents) @ np.stack((a, b, hand), 1)
        return parents, rotvec(local[1:] @ tr(local[:-1]))

    def cost(a, b, delta):
        elbow = vec(a, first)
        wrist = elbow + vec(b, second)
        error = wrist - target
        xyz = start[:, None] + np.stack((elbow, wrist), 1)
        return np.array(
            [
                norm(delta).max(),
                norm(error).sum(),
                norm(np.diff(error, axis=0)).sum(),
                norm(np.diff(xyz, n=3, axis=0)).sum(),
            ]
        )

    parents, delta = relative(upper, lower)
    spike = (norm(delta).max(-1) > np.deg2rad(48)) & (near[1:] | near[:-1])
    if not spike.any():
        return None
    best = cost(upper, lower, delta)
    region = maximum_filter1d(np.r_[False, spike] | np.r_[spike, False], 7)
    valid = region & free
    scale = 0.06 * length

    def clipped(v):
        return v * np.minimum(1.0, scale / np.maximum(1e-7, norm(v)))[:, None]

    stiffness = 9.0 / length**2
    rate = 0.8 / (6 + 2.6 * stiffness * (norm(first) ** 2 + norm(second) ** 2))
    for _ in range(70):
        excess = np.maximum(0.0, norm(delta) - np.deg2rad(37))
        if excess.max() < 0.001:
            break
        force = excess[..., None] * unit(delta)
        diff = np.zeros((len(start), 3, 3))
        diff[:-1] += force
        diff[1:] -= force
        world = vec(parents, diff)
        x, y = vec(upper, first), vec(lower, second)
        e = x + y - target
        velocity = 0.4 * clipped(np.diff(e, axis=0))
        gradient = clipped(e)
        gradient[:-1] -= velocity
        gradient[1:] += velocity

        def step(a, old, torque, axis, grad):
            update = (
                torque - stiffness * np.cross(axis, grad) - 0.05 * rotvec(a @ tr(old))
            )
            return matrix(rate * update) @ a

        a = step(upper, raw_a, world[:, 0] - world[:, 1], x, gradient)
        b = step(lower, raw_b, world[:, 1] - world[:, 2], y, gradient)
        ok = valid.copy()
        if floor:
            h = start[:, 1] + vec(a, first)[:, 1]
            # Global hand attitude is fixed. All finger heights translate
            # exactly with the wrist, including the non-body end sites.
            ok &= (h >= 0.002) & (h + vec(b, second)[:, 1] >= clearance)
        upper = np.where(ok[:, None, None], a, upper)
        lower = np.where(ok[:, None, None], b, lower)
        parents, delta = relative(upper, lower)
    post = cost(upper, lower, delta)
    if post[0] >= best[0] - 1.0e-4 or (post[1:] > best[1:] + 1.0e-7).any():
        return None
    return valid, tr(parent) @ upper, tr(upper) @ lower, tr(lower) @ hand
