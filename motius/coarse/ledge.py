"""Polish an existing hand support edit at 30 Hz, then bound continuous clearance.

The nominal motion already places the hands and feet. The solver keeps
each active wrist frame and planted ankle fixed. It optimizes 18 world
rotations and the root translation per frame. Finger articulation stays
local. Geometry, the guide and the original take are only used for this
explicit edit. No side information is added to a motion network.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.ndimage import maximum_filter1d

from ._ledge_rows import (
    acceleration,
    barrier,
    control,
    digits,
    fan,
    limit,
    linkstep,
    restore,
)
from .continuity import matrix, rotvec
from .kinematics import norm, to_global, tr, unit, vec
from .reach import _left, skew
from .swept import Drift, Gap, Motion, close_pairs, pairs, radii
from .trajectory import _Bands

TIPS = (39, 12, 70, 65)


def _finite(value, shape, label):
    data = np.asarray(value)
    if (
        data.dtype.kind not in "iuf"
        or data.shape != shape
        or not np.isfinite(data).all()
    ):
        raise ValueError(f"Invalid {label}, expected finite shape {shape}")
    return data


def _rotation(value, shape):
    q = _finite(value, shape, "rotation")
    test = np.asarray(q, dtype=float)
    if np.max(np.abs(test @ tr(test) - np.eye(3))) > 1e-5 or np.any(
        np.linalg.det(test) < 0.9999
    ):
        raise ValueError("Expected proper rotation matrices")
    return q


@dataclass(frozen=True)
class Platform:
    """Static horizontal top in metres. Rotation columns give width, up, depth.

    The centre of the top lies halfway between near and far along its depth
    axis, relative to origin. The optimizer conservatively ignores the side
    and bottom faces. Verification uses the full finite box.
    """

    origin: np.ndarray
    rotation: np.ndarray
    near: float
    far: float
    width: float
    height: float

    def parameters(self):
        o = _finite(self.origin, (3,), "platform origin").astype(float)
        r = _rotation(self.rotation, (3, 3)).astype(float)
        if not np.allclose(r[:, 1], [0.0, 1.0, 0.0], rtol=0.0, atol=1.0e-7):
            raise ValueError("Expected a horizontal support")
        a, b, w, h = _finite(
            [self.near, self.far, self.width, self.height], (4,), "dimensions"
        ).astype(float)
        if b <= a or min(w, h) <= 0:
            raise ValueError("Expected positive box dimensions")
        return o, r, a, b

    def box(self):
        o, r, a, b = self.parameters()
        center = o + r @ np.array([0.0, -self.height * 0.5, (a + b) * 0.5])
        return center, r, np.array([self.width, self.height, b - a]) * 0.5


@dataclass(frozen=True)
class Result:
    local: np.ndarray
    root: np.ndarray
    body: Gap
    floor: Gap
    platform: Gap
    drift: Drift
    angle: float

    @property
    def clear(self):
        """True when all three swept lower bounds are positive."""
        return self.body.clear and self.floor.clear and self.platform.clear


def _motion(n, pair):
    q, r = pair
    return _rotation(q, (n, 73, 3, 3)), _finite(r, (n, 3), "root")


def polish(
    rig,
    local,
    root,
    platform,
    support,
    *,
    reference=None,
    guide=None,
    head_path=None,
    offsets=None,
    radius=None,
    release=True,
    head_weight=124.0,
    iterations=None,
):
    """Propose a support edit and return conservative checks in metres.

    local [T,73,3,3] and root [T,3] give a Vicon73 seed at 30 Hz. support
    [T,4] is a boolean contact log in left wrist, right wrist, left ankle,
    right ankle order. A frame is anchored at its transform in the seed.
    Supply marker offsets [4,3] in the corresponding joint frames for the
    continuous drift check. The floor is y=0.

    Pass the pre-edit take as reference and a reachable path as guide,
    each a (local, root) pair. head_path [T,3] defaults to the original
    head. Set release=False for a less constrained angular trajectory.
    Check result.clear and drift.upper before accepting. Failure to find
    a reachable arm is reported explicitly. No input array is modified.
    """
    n = len(local)
    if n < 4:
        raise ValueError("At least four frames required")
    q, r = _motion(n, (local, root))
    q = q.astype(float)
    r = r.astype(float)
    active = np.asarray(support)
    if active.shape != (n, 4) or active.dtype != np.bool_:
        raise ValueError("Expected a boolean [T,4] support log")
    if not isinstance(release, bool):
        raise TypeError("Expected a boolean release option")
    if iterations is None:
        iterations = 86 if release else 70
    if (
        not isinstance(iterations, Integral)
        or isinstance(iterations, bool)
        or iterations < 1
    ):
        raise ValueError("Expected a positive iteration count")
    if not np.isscalar(head_weight) or not np.isfinite(head_weight) or head_weight < 0:
        raise ValueError("Expected a nonnegative head weight")
    ref = _motion(n, reference if reference is not None else (q, r))
    path = _motion(n, guide if guide is not None else ref)
    goal = (
        rig.positions(*ref)[:, 7]
        if head_path is None
        else _finite(head_path, (n, 3), "head path")
    )
    off = (
        np.zeros((4, 3))
        if offsets is None
        else _finite(offsets, (4, 3), "marker offsets")
    )
    rad = (
        radii()
        if radius is None
        else _finite(radius, (73,), "body radius").astype(float)
    )
    if (rad < 0).any():
        raise ValueError("Body radii cannot be negative")
    if (
        rig.parents[8] != 7
        or rig.parents[72] != 71
        or rig.parents[67] != 66
        or np.any(rig.parents[13:36] < 12)
        or np.any(rig.parents[40:63] < 39)
    ):
        raise ValueError("Expected Vicon73 fingers and end sites")
    planes = platform.parameters()
    out, y = _solve(
        q,
        r,
        rig,
        planes,
        active,
        *ref,
        *path,
        goal,
        rad,
        iterations,
        release,
        head_weight,
    )
    before = to_global(q, rig.parents)[:, TIPS]
    after = to_global(out, rig.parents)[:, TIPS]
    angular = float(norm(rotvec(after @ tr(before)))[active].max(initial=0.0))
    markers = rig.positions(q, r)[:, TIPS] + vec(before, off)
    motion = Motion(rig, out, y)
    drift = motion.markers(TIPS, active, markers, offset=off)
    if drift.knots.max() > 1.0e-5 or angular > 1.0e-5:
        raise ValueError("Unable to preserve active support transforms")
    return Result(
        out,
        y,
        motion.self_clearance(radius=rad),
        motion.floor(),
        motion.box(*platform.box(), radius=rad),
        drift,
        angular,
    )


def _solve(
    q,
    r,
    rig,
    box,
    active_joints,
    original,
    original_root,
    guide,
    guide_root,
    head_goal,
    rad,
    count,
    release,
    head,
):
    peak_w = 226.0 if release else 220.0
    pull = 1.4
    parent = rig.parents
    query = pairs()
    ref = rig.positions(q, r)
    t, _, _, gaps, *_ = close_pairs(ref, rig, 0.02, query=query, radius=rad)
    where = np.flatnonzero((norm(rotvec(q[1:] @ tr(q[:-1]))) > np.radians(22.9)).any(1))
    cut = np.zeros(len(q), bool)
    cut[t[gaps < 0.014]] = True
    cut[where] = True
    cut |= active_joints[:, :2].any(1)
    if not cut.any():
        return q.copy(), r.copy()
    enter = np.flatnonzero(cut)
    sl = slice(max(0, enter.min() - 19), min(len(q), enter.max() + 20))
    active = maximum_filter1d(cut, 23)[sl]
    hold = active_joints[sl, :2]
    planted = active_joints[sl, 2:]
    fixed = planted.any(1)
    start = q[sl]
    old = ref[sl]
    n = len(old)
    world = to_global(start, rig.parents)
    arms = [39, 12]
    legs = [68, 63]
    fixedP = np.maximum(parent, 0)
    chain = np.r_[1, 36:40, 68:71, 9:13, 63:66]
    width = 57
    w = np.zeros((n, 19, 3))
    identity = np.broadcast_to(np.eye(width), (n, width, width))
    x = old.copy()
    g = world.copy()
    J = np.zeros((n, 73, 3, width))
    J[:, :, :, :3] = np.eye(3)
    W = np.zeros((n, 19, 3, width))
    S = np.zeros((n, 73, 3, width))
    anchor = np.r_[2:9, 36, 9]
    movable = np.r_[0, 2, 4, 7, 37:40, 10:13, 69:73, 64:68]
    goal = rig.positions(guide[sl], guide_root[sl])
    target = rig.positions(original[sl], original_root[sl])
    middle = np.r_[0, 2, 4, 7, 10:13, 37:40, 64:67, 69:72]
    links = []
    reg, velocity, margin = 0.78, (1.23 if release else 1.22), 1.0
    size = np.full((n, 73), 0.005)
    locked = np.zeros_like(size, dtype=bool)
    for e, (j, k) in enumerate(zip(arms, legs)):
        f = 2 + 7 * e
        links.extend(
            [
                (j - 2, f),
                (j - 1, f + 1),
                (j, f + 2),
                (k + 1, f + 4),
                (k + 2, f + 5),
                (k + 3, f + 6),
                (k + 4, f + 6),
            ]
        )
        locked[hold[:, e], j : j + 24] = True
        size[hold[:, e], j : j + 24] = 0.0006
        size[:, k : k + 5] = 0.006
    for it in range(count + 1):
        delta = matrix(w[:, 1:])
        g[:, 1:9] = delta[:, :1] @ world[:, 1:9]
        g[:, chain] = delta[:, :15] @ world[:, chain]
        g[:, 0] = delta[:, 15] @ world[:, 0]
        g[:, 3:5] = delta[:, 16:17] @ world[:, 3:5]
        g[:, 5:9] = delta[:, 17:18] @ world[:, 5:9]
        x[:] = old + w[:, :1]
        bases = [1, 63, 68]
        x[:, bases] = x[:, :1] + vec(delta[:, 15:16], old[:, bases] - old[:, :1])
        for base, points, spin in [
            (1, [2, 3], 1),
            (3, [4, 5, 9, 36], 17),
            (5, [6, 7, 8], 18),
        ]:
            x[:, points] = x[:, base : base + 1] + vec(
                delta[:, spin - 1 : spin], old[:, points] - old[:, base : base + 1]
            )
        for z, slot in links:
            x[:, z] = x[:, z - 1] + vec(delta[:, slot - 1], old[:, z] - old[:, z - 1])
        for e, j in enumerate(arms):
            z = slice(j + 1, j + 24)
            f = 5 + 7 * e
            x[:, z] = x[:, j : j + 1] + vec(
                delta[:, f - 1 : f], old[:, z] - old[:, j : j + 1]
            )
        if it == count:
            break
        left = _left(w)
        for z in range(19):
            W[:, z, :, 3 * z : 3 * z + 3] = left[:, z]
        S[:, 1:9] = W[:, 1:2]
        S[:, chain] = W[:, 1:16]
        S[:, 0] = W[:, 16]
        S[:, 3:5] = W[:, 17:18]
        S[:, 5:9] = W[:, 18:19]
        J[:, bases] = J[:, :1] + skew(x[:, bases] - x[:, :1]) @ W[:, 16:17]
        for base, points, spin in [
            (1, [2, 3], 1),
            (3, [4, 5, 9, 36], 17),
            (5, [6, 7, 8], 18),
        ]:
            J[:, points] = (
                J[:, base : base + 1]
                + skew(x[:, points] - x[:, base : base + 1]) @ W[:, spin : spin + 1]
            )
        for z, slot in links:
            J[:, z] = J[:, z - 1] + skew(x[:, z] - x[:, z - 1]) @ W[:, slot]
        for e, j in enumerate(arms):
            z = slice(j + 1, j + 24)
            f = 5 + 7 * e
            J[:, z] = (
                J[:, j : j + 1] + skew(x[:, z] - x[:, j : j + 1]) @ W[:, f : f + 1]
            )
        P = tr(g[:, fixedP[chain]])
        loc = P @ g[:, chain]
        K = P @ (S[:, chain] - S[:, fixedP[chain]])
        band = _Bands(n, width, np.where(active, 10.0, 1.0e9))
        band.g -= w.reshape(n, -1) * 5.0

        def add(A, d, m, c, band=band):
            if isinstance(c, np.ndarray):
                c = c.reshape(n - m, 1, -1)
            band.add(
                A.reshape(n, -1, width),
                np.diff(d, n=m, axis=0).reshape(n - m, -1),
                m,
                c**2,
            )

        for z, c in enumerate([6.0, 13.0, 19.0, 21.0]):
            add(identity, w, z, c * reg)
        for z, c in enumerate([58.0, 91.0, 190.0, 230.0]):
            add(identity[:, :3], w[:, 0], z, c * reg)
        add(identity[:, 3:6], w[:, 1], 0, 28.0 * reg)
        add(identity[:, 48:51], w[:, 16], 0, 20.0 * reg)
        add(identity[:, 48:51], w[:, 16], 0, fixed * 4.0e4)
        om = rotvec(g[1:, 0] @ tr(g[:-1, 0]))
        for z, c in [(1, 9.0), (2, 20.0), (3, 27.0)]:
            band.add(W[:, 16], np.diff(om, n=z - 1, axis=0), z, (c * velocity) ** 2)
        limit(band, om[:, None], W[:, 16:17], 17.0, min(530.0, 75.0 + it * 7.0))
        midpoints = [3, 5]
        rel = tr(g[:, [2, 4]]) @ g[:, midpoints]
        ztor = tr(g[:, [2, 4]]) @ (S[:, midpoints] - S[:, [2, 4]])
        change = rotvec(rel @ tr(guide[sl][:, midpoints]))
        for m, c in [(0, 16.0), (1, 16.0), (2, 29.0), (3, 31.0)]:
            add(ztor, change, m, c * reg)
        # Avoid a kink in the lower neck or spine.
        for axis, wmax in [
            (change, 24.0),
            (rotvec(rel @ tr(start[:, midpoints])), 20.0),
        ]:
            length = norm(axis)
            add(
                unit(axis)[:, :, None, :] @ ztor,
                (length - np.radians(wmax)).clip(min=0),
                0,
                (length > np.radians(wmax - 1.0)) * min(730.0, 58.0 + 9.0 * it),
            )
        limit(
            band,
            rotvec(rel[1:] @ tr(rel[:-1])),
            ztor,
            12.0,
            min(840.0, 106.0 + 7.0 * it),
        )
        # The fixed hip and spine directions do not change in length.
        # We can pitch the pelvis to make room for the folded thigh.
        add(J[:, 0], x[:, 0] - goal[:, 0], 0, 23.0 * pull)
        add(J[:, 7], x[:, 7] - goal[:, 7], 0, 13.0 * pull)
        add(J[:, 7], x[:, 7] - head_goal[sl], 0, 33.0 * pull)
        add(J[:, 0], x[:, 0] - original_root[sl], 0, 17.0 * pull)
        err = rotvec(loc @ tr(start[:, chain]))
        add(
            K,
            err,
            0,
            np.broadcast_to(
                np.repeat([31.0] + [10.0, 6.0, 6.0, 5.0, 6.0, 11.0, 8.0] * 2, 3),
                (n, 45),
            )
            * reg,
        )
        for t, c in enumerate([12.0, 22.0, 32.0, 34.0]):
            add(J[:, movable], x[:, movable] - old[:, movable], t, c * reg)
        for t, c in [(2, 38.0), (3, 94.0)]:
            add(J[:, movable], x[:, movable], t, c * velocity)
        diff = x[:, movable] - goal[:, movable]
        boost = (1.0 + (1.12 * norm(diff) / 0.26) ** 1.45).clip(max=4.0)
        add(J[:, movable], diff, 0, np.repeat(11.0 * pull * boost, 3, -1))
        # Tilt and relative axial rotations are weakly pulled to the input performance.
        delta_local = rotvec(loc @ tr(guide[sl][:, chain]))
        add(
            K,
            delta_local,
            0,
            np.broadcast_to(
                np.repeat([12.0] + [6.0, 2.0, 2.0, 1.0, 3.0, 6.0, 5.0] * 2, 3), (n, 45)
            )
            * pull,
        )
        add(W[:, 16], rotvec(g[:, 0] @ tr(guide[sl, 0])), 0, 9.0 * pull)
        ang = rotvec(loc[1:] @ tr(loc[:-1]))
        for t, c in [(1, 6.0), (2, 14.0), (3, 17.0)]:
            band.add(
                K.reshape(n, -1, width),
                np.diff(ang, n=t - 1, axis=0).reshape(n - t, -1),
                t,
                (c * velocity) ** 2,
            )
        if release:
            limit(band, ang, K, 16.35, min(1250.0, 173.0 + it * 15.0))
            acceleration(band, loc, ang, K, 12.8, min(418.0, 78.0 + it * 6.0))
        else:
            limit(band, ang, K, 20.4, min(950.0, 153.0 + it * 15.0))
        weight = min(17500.0 if release else 13500.0, 680.0 * (1.0 + it * 0.068) ** 2)
        pin = min(38000.0, 3700.0 * (1.0 + it * 0.08) ** 2)
        add(identity[:, :3], w[:, 0], 0, fixed * 3.0e4)
        for e, (j, k) in enumerate(zip(arms, legs)):
            f = 2 + 7 * e
            mask = hold[:, e]
            bend = norm(rotvec(loc[:, f + 2]))
            add(
                unit(rotvec(loc[:, f + 2]))[:, None, :] @ K[:, f + 2],
                (bend - np.radians(83.0)).clip(min=0),
                0,
                (bend > np.radians(82)) * min(920.0, 143.0 + it * 13.0),
            )
            fore = g[:, j - 1, :, 2]
            hand = tr(g[:, j])
            lateral = vec(hand, fore)[:, 1]
            Ta = hand @ skew(fore) @ (W[:, f + 2] - W[:, f + 3])
            add(
                Ta[:, 1],
                np.sign(lateral) * (abs(lateral) - 0.4).clip(min=0),
                0,
                (abs(lateral) > 0.385) * min(865.0, 151.0 + it * 11.0),
            )
            add(J[:, j], x[:, j] - old[:, j], 0, mask * pin)
            add(W[:, f + 3], w[:, f + 3], 0, mask * 4.0e4)
            add(
                identity[:, 3 * (f + 4) : 3 * (f + 7)],
                w[:, f + 4 : f + 7],
                0,
                planted[:, e] * 3.0e4,
            )
            chord = old[:, j] - x[:, j - 2]
            extra = (
                norm(chord) - norm(rig.offsets[j]) - norm(rig.offsets[j - 1]) + 0.004
            )
            add(
                -unit(chord)[:, None, :] @ J[:, j - 2],
                extra.clip(min=0.0),
                0,
                (extra > -0.0006) * mask * weight * 2.0,
            )
        low = x[:, :, 1] - np.minimum(old[:, :, 1], 0.002)
        add(J[:, :, 1], low.clip(max=0), 0, (low < 0.0005) * weight * 1.7)
        linkstep(band, x, J, box, rad, fixedP, fan, size, weight * 1.3, locked)

        # Conservative peak deformation relative to the original free performance.
        # Use a radial hinge outside a common tolerance instead of per-axis clipping.
        # Internal corrections can compensate further on down-chain joints.
        def peak(group, reference, threshold, scale):
            e = x[:, group] - reference
            val = norm(e)
            high = (val - threshold).clip(min=0)
            h = val > threshold - 0.003
            direction = unit(e)
            a = (direction[:, :, None] @ J[:, group])[:, :, 0]
            add(a, high, 0, h * scale)

        ss = np.clip(it / 14.0, 0.10, 1.0)
        peak(middle, target[:, middle], 0.176, peak_w * ss)
        peak([7], head_goal[sl, None], 0.168, 1.33 * peak_w * ss)
        peak([0], target[:, 0:1], 0.126, 1.11 * peak_w * ss)
        peak([69, 64], goal[:, [69, 64]], 0.187, 0.92 * peak_w * ss)
        # Include value, velocity and high derivative fidelity and keep wrists steady.
        diff = x[:, middle] - target[:, middle]
        for t, c in enumerate([24.0, 27.0, 17.0, 18.0]):
            add(J[:, middle], diff, t, c)

        # Smoothed L1 costs keep already matching keys and background motion steady.
        def l1(A, err, order, strength, radius):
            e = norm(np.diff(err, n=order, axis=0))
            reweight = (np.square(radius) / (np.square(e) + np.square(radius))) ** 0.25
            add(A, err, order, np.repeat(strength * reweight, 3, -1))

        if release:
            peak([7], target[:, 7:8], 0.094, head * ss * 0.87)
            peak([0], target[:, 0:1], 0.086, head * ss * 0.55)
            l1(J[:, [7]], x[:, [7]] - target[:, [7]], 0, head * 1.44, 0.021)
            l1(J[:, [0, 4]], x[:, [0, 4]] - target[:, [0, 4]], 0, head * 0.68, 0.026)
        l1(J[:, middle], x[:, middle] - goal[:, middle], 0, 93.0 * pull, 0.019)
        l1(J[:, middle], x[:, middle] - target[:, middle], 0, 47.0 * pull, 0.023)
        l1(
            J[:, middle],
            x[:, middle],
            3,
            (282.0 if release else 247.0) * velocity,
            0.004,
        )
        l1(
            J[:, [37, 38, 39, 10, 11, 12]],
            x[:, [37, 38, 39, 10, 11, 12]],
            3,
            102.0 * velocity,
            0.006,
        )
        for t, c in [(2, 51.0), (3, 53.0)]:
            add(J[:, middle], x[:, middle], t, c * velocity)
        err = rotvec(loc @ tr(original[sl][:, chain]))
        add(
            K,
            err,
            0,
            np.broadcast_to(
                np.repeat([11.0] + [7.0, 7.0, 3.0, 1.0, 6.0, 5.0, 7.0] * 2, 3), (n, 45)
            ),
        )
        # Respect the reference limb axes more closely for knee and elbow flexion.
        for e in [0, 1]:
            idx = 6 + e * 7
            knee = rotvec(loc[:, idx])
            A = np.linalg.solve(_left(knee), K[:, idx])
            q0 = rotvec(guide[sl, chain[idx]])
            d = knee[:, 1:] - q0[:, 1:]
            add(A[:, 1:], d, 0, 24.0)
            limitr = np.linalg.norm(d, axis=-1)
            row = (d[:, None, :] @ A[:, 1:])[:, 0] / np.maximum(1.0e-8, limitr[:, None])
            add(row, (limitr - 0.27).clip(min=0), 0, (limitr > 0.26) * 95.0)
            low = np.minimum(q0[:, 0], np.radians(-148.0))
            high = np.maximum(q0[:, 0], np.radians(4.0))
            bad = knee[:, 0] - knee[:, 0].clip(low, high)
            add(A[:, 0], bad, 0, (bad != 0) * min(560.0, 68.0 + it * 6.0))
        # Force a single-sided entry before replacing lateral guides with
        # conservative closest-feature planes.
        current = start.copy()
        current[:, chain] = loc
        current[:, 0] = g[:, 0]
        current[:, midpoints] = rel
        stiffness = (
            min(2930.0, 580.0 + it * 39.0) * 2.6
            if release
            else min(1940.0, 350.0 + it * 21.0) * 2.0
        )
        control(band, current, rig, x, J, S, g, box, hold, stiffness, weight * 1.2, rad)
        if release:
            digits(band, current, x, J, S, g, rig, box, hold, rad, weight * 2.3)
        barrier(
            band,
            x,
            J,
            rig,
            query,
            0.006 * margin,
            weight * 2.0,
            current,
            rad,
            slices=2 if it < 31 else 4,
        )
        inc = band.solve().reshape(w.shape)
        inc[~active] = 0
        inc[fixed, 0] = 0.0
        inc[fixed, 16] = 0.0
        for e in range(2):
            f = 5 + 7 * e
            inc[hold[:, e], f] = 0
            inc[planted[:, e], f + 1 : f + 4] = 0
        gain = np.minimum(
            0.34 if it < count - 19 else 0.17,
            0.042 / np.maximum(1.0e-7, norm(inc).max(1)),
        )[:, None, None]
        w += gain * inc
    for e, j in enumerate(arms):
        restore(
            old[:, j - 3 : j + 1], x[:, j - 3 : j + 1], g[:, j - 3 : j + 1], hold[:, e]
        )
    out = q.copy()
    out[sl, chain] = tr(g[:, fixedP[chain]]) @ g[:, chain]
    out[sl, 0] = g[:, 0]
    out[sl, midpoints] = rel = tr(g[:, [2, 4]]) @ g[:, midpoints]
    root2 = r.copy()
    root2[sl] += w[:, 0]
    z = rig.positions(out, root2)[sl]
    if not np.allclose(z[:, anchor], x[:, anchor], rtol=0, atol=2.0e-6):
        raise RuntimeError("Unexpected torso offsets or joint topology")
    return out, root2
