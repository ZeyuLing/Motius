"""Conservative checks between Vicon73 frames.

The root and marker goals move linearly. Each local rotation follows its
shortest arc. Body segments are convex hulls of endpoint balls. A positive
lower bound certifies separation of these proxies on every interval.
A negative lower bound alone does not prove penetration.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .continuity import matrix, orthogonalize, rotvec
from .kinematics import fk, norm, to_global, tr, unit, vec


def radii():
    """Default ball radii in metres for the reference adult. Supply custom values for other shapes."""
    r = np.zeros(73)
    r[:9] = [0.08, 0.088, 0.087, 0.104, 0.099, 0.063, 0.056, 0.084, 0.018]
    for j in (39, 12):
        r[j - 3 : j + 1] = [0.061, 0.052, 0.035, 0.021]
        r[j + 1 : j + 24] = 0.007
        roots = j + np.array([1, 6, 11, 16, 20])
        r[roots] = 0.009
        r[roots + 3] = 0.006
    r[63:68] = r[68:73] = [0.052, 0.049, 0.034, 0.018, 0.009]
    return r


def pairs():
    """Return pairs of child indices. Exclude joints sharing a ball and within-hand pairs."""
    trunk = range(1, 9)
    legs = [range(j + 1, j + 5) for j in (68, 63)]
    arms = [range(j - 1, j + 24) for j in (39, 12)]
    rows = []
    for a in arms:
        for b in legs:
            rows.extend(product(a, b))
        rows.extend(product(a, trunk))
    rows.extend(product(arms[0], arms[1]))
    rows.extend(product(legs[0], legs[1]))
    for a in legs:
        rows.extend(product(a, range(2, 9)))
    for j, k in [(37, 10), (10, 37)]:
        for b in legs:
            rows.extend(product([j], b))
        rows.extend(product(range(j + 1, j + 26), [k]))
    return np.array(rows, dtype=np.int64)


def _finite(value, shape, label):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{label} must be finite with shape {shape}")
    return a


def _rotations(data, shape):
    q = _finite(data, shape, "Rotation track")
    if (np.linalg.det(q) < 0.99).any() or np.max(
        np.abs(q @ tr(q) - np.eye(3))
    ) > 1.0e-3:
        raise ValueError("Expected proper 3D rotations")
    return orthogonalize(q)


def _radii(value):
    a = radii() if value is None else _finite(value, (73,), "Ball radii")
    if (a < 0.0).any():
        raise ValueError("Radii must be nonnegative")
    return a


@dataclass(frozen=True)
class Gap:
    """Lower bound, observed minimum and time in zero-based frames. Lengths are in metres.

    If there is no witness, observed is a cap used by the broad phase.
    The first item of witness is the frame, followed by the child joint
    indices. A negative observation with a witness certifies overlap.
    """

    lower: float
    observed: float
    witness: tuple | None
    evaluations: int
    depth: int
    threshold: float

    @property
    def clear(self):
        return self.lower > self.threshold

    @property
    def penetrates(self):
        return self.witness is not None and self.observed < 0.0


@dataclass(frozen=True)
class Drift:
    """Continuous upper bound per marker, measured maximum and sample-time maximum in metres."""

    upper: np.ndarray
    observed: np.ndarray
    knots: np.ndarray
    intervals: np.ndarray


def _dot(a, b):
    return (a * b).sum(-1)


def _closest(c, A, B, r, d, e):
    # Minimize |c+u A+v B|-(r+u d+v e) over the unit square.
    aa = _dot(A, A)
    ab = _dot(A, B)
    bb = _dot(B, B)
    ca = _dot(c, A)
    cb = _dot(c, B)
    det = aa * bb - ab**2
    safe = np.maximum(det, 1.0e-15)
    u0 = (ab * cb - bb * ca) / safe
    v0 = (ab * ca - aa * cb) / safe
    du = (bb * d - ab * e) / safe
    dv = (aa * e - ab * d) / safe
    prod = 1.0 - d * du - e * dv

    def point(u, v):
        return c + u[:, None] * A + v[:, None] * B

    t = norm(point(u0, v0)) / np.sqrt(np.maximum(1.0e-14, prod))
    u = u0 + t * du
    v = v0 + t * dv

    def distance(u, v):
        return norm(point(u, v)) - r - u * d - v * e

    cost = np.where(
        (det > 1e-15) & (prod > 1.0e-12) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1),
        distance(u, v),
        np.inf,
    )

    def edge(x, a, y, da):
        length = np.sqrt(np.maximum(y, 1.0e-14))
        z = -_dot(x, a) / np.maximum(y, 1.0e-14)
        L = norm(x + z[:, None] * a)
        h = z + da * L / np.maximum(
            1.0e-14, length * np.sqrt(np.maximum(0.0, y - da * da))
        )
        return np.where(da >= length, 1.0, np.where(da <= -length, 0.0, h.clip(0, 1)))

    for i in [0.0, 1.0]:
        ones = np.full_like(aa, i)
        for s, t in [
            (edge(c + i * B, A, aa, d), ones),
            (ones, edge(c + i * A, B, bb, e)),
        ]:
            other = distance(s, t)
            choose = other < cost
            u = np.where(choose, s, u)
            v = np.where(choose, t, v)
            cost = np.minimum(cost, other)
    return cost, unit(point(u, v)), u, v


def _self(points, parent, r, query, cap):
    p = parent
    i, j = query.T
    mid = (points + points[:, p]) * 0.5
    extent = norm(points - points[:, p]) * 0.5 + np.maximum(r, r[p])[None]
    t, k = np.where(norm(mid[:, i] - mid[:, j]) < extent[:, i] + extent[:, j] + cap)
    i = i[k]
    j = j[k]
    a = p[i]
    b = p[j]
    return (
        t,
        i,
        j,
        *_closest(
            points[t, a] - points[t, b],
            points[t, i] - points[t, a],
            points[t, b] - points[t, j],
            r[a] + r[b],
            r[i] - r[a],
            r[j] - r[b],
        ),
    )


def _check_pairs(query):
    if query is None:
        return pairs()
    a = np.asarray(query)
    if (
        a.ndim != 2
        or a.shape[1] != 2
        or not len(a)
        or a.dtype.kind not in "iu"
        or a.min() <= 0
        or a.max() >= 73
        or np.any(a[:, 0] == a[:, 1])
    ):
        raise ValueError(
            "Expected a nonempty array [N,2] of distinct child indices from 1 to 72"
        )
    return a.astype(np.int64, copy=False)


def close_pairs(positions, rig, margin=0.015, *, query=None, radius=None):
    """Contacts within margin. Return time, two child indices, gap, normal and two segment fractions."""
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Expected nonnegative margin")
    x = _finite(positions, (len(positions), 73, 3), "Positions")
    return _self(x, rig.parents, _radii(radius), _check_pairs(query), margin)


class _Body:
    def __init__(self, rig, r, query, tolerance):
        self.p = rig.parents
        self.r = r
        self.query = query
        self.tolerance = tolerance
        self.cap = max(0.03, 2 * tolerance)

    def observe(self, x, i, u):
        t, a, b, d, *_ = _self(x, self.p, self.r, self.query, self.cap)
        if not len(t) or d.min() >= self.cap:
            return self.cap, None
        k = d.argmin()
        return float(d[k]), (float((i + u)[t[k]]), int(a[k]), int(b[k]))

    def bound(self, a, b, i0, u, h, E):
        p = self.p
        query = self.query.T
        tolerance = self.tolerance
        r = self.r
        i, j = query
        # A ball encloses a link at a frame. The convex hull of the two
        # balls encloses its whole swept capsule after accounting for E.
        c = (a + a[:, p]) * 0.5
        e = (b + b[:, p]) * 0.5
        R = np.maximum(r + E, (r + E)[:, p])
        R = R + np.maximum(norm(a - a[:, p]), norm(b - b[:, p])) * 0.5
        mid = (c + e) * 0.5
        rad = R + norm(e - c) * 0.5
        gap = norm(mid[:, i] - mid[:, j]) - rad[:, i] - rad[:, j]
        ti, k = np.where(gap < tolerance + 0.00005)
        if not len(ti):
            return gap.min(1)
        # One separating plane shared by the two time endpoints is sufficient.
        # Its normal is chosen at the chord midpoint. Any unit normal is safe.
        i = i[k]
        j = j[k]
        left = p[i]
        m = p[j]
        Q = (a + b) * 0.5
        _, n, *_ = _closest(
            Q[ti, left] - Q[ti, m],
            Q[ti, i] - Q[ti, left],
            Q[ti, m] - Q[ti, j],
            r[left] + r[m],
            r[i] - r[left],
            r[j] - r[m],
        )
        n /= np.maximum(1.0, norm(n))[:, None]

        def extent(x):
            def sep(h, s):
                return _dot(n, x[ti, h] - x[ti, s]) - (
                    r[h] + r[s] + E[ti, h] + E[ti, s]
                )

            return np.minimum(
                np.minimum(sep(i, j), sep(i, m)), np.minimum(sep(left, j), sep(left, m))
            )

        gap[ti, k] = np.minimum(extent(a), extent(b))
        return gap.min(1)


class _Floor:
    def __init__(self, height):
        self.height = height

    def observe(self, x, i, u):
        y = x[..., 1] - self.height
        t, k = np.unravel_index(y.argmin(), y.shape)
        return float(y[t, k]), (float((i + u)[t]), int(k))

    def bound(self, a, b, i, u, h, E):
        return (np.minimum(a[..., 1], b[..., 1]) - E - self.height).min(1)


class Motion:
    """Cache the rotations, angular speeds and root of one local-SLERP motion."""

    def __init__(self, rig, local, root):
        n = len(local)
        if n < 2:
            raise ValueError("At least two frames required")
        from copy import deepcopy

        self.rig = deepcopy(rig)
        self.q = _rotations(local, (n, 73, 3, 3))
        self.root = _finite(root, (n, 3), "Root").copy()
        self.delta = rotvec(self.q[1:] @ tr(self.q[:-1]))
        self.points = rig.positions(self.q, self.root)
        # Product rule on rotations with constant angular speed. For a
        # rotating offset, sum ancestor speeds before squaring. The root
        # translation is affine and has zero second derivative.
        self.speed = norm(self.delta)
        self.acceleration = np.zeros_like(self.speed)
        length = norm(rig.offsets.astype(float))
        for j, p in enumerate(rig.parents[1:], 1):
            self.speed[:, j] += self.speed[:, p]
            self.acceleration[:, j] = (
                self.acceleration[:, p] + length[j] * self.speed[:, p] ** 2
            )

    def _pose(self, i, t):
        q = matrix(t[:, None, None] * self.delta[i]) @ self.q[i]
        root = self.root[i] + t[:, None] * (self.root[i + 1] - self.root[i])
        return q, root

    def _check(self, mode, tolerance, depth):
        if (
            not np.isfinite(tolerance)
            or tolerance < 0
            or not isinstance(depth, int)
            or not 0 <= depth <= 12
        ):
            raise ValueError(
                "Use a finite nonnegative tolerance and a subdivision depth from 0 to 12"
            )
        lower = np.inf
        seen = np.inf
        count = 0
        witness = None
        reached = 0

        def observe(x, i, t):
            nonlocal seen, witness, count
            z, key = mode.observe(x, i, t)
            count += len(i)
            if z < seen:
                seen, witness = z, key

        def visit(i, t, a, b, d):
            nonlocal lower, reached
            reached = max(reached, d)
            h = 0.5**d
            # Chord interpolation error for a C2 curve on an interval h.
            erosion = (h * h / 8.0) * self.acceleration[i]
            safe = mode.bound(a, b, i, t, h, erosion)
            done = safe > tolerance
            if d == depth or seen < 0:
                done[:] = True
            lower = min(lower, safe[done].min(initial=np.inf))
            pending = ~done
            if not pending.any():
                return
            idx = i[pending]
            t = t[pending]
            half = t + 0.5 * h
            q, r = self._pose(idx, half)
            mid = self.rig.positions(q, r)
            observe(mid, idx, half)
            visit(idx, t, a[pending], mid, d + 1)
            visit(idx, half, mid, b[pending], d + 1)

        X = self.points
        for k in range(0, len(X), 64):
            i = np.arange(k, min(k + 64, len(X)))
            observe(X[i], i, 0.0)
        for k in range(0, len(X) - 1, 64):
            i = np.arange(k, min(k + 64, len(X) - 1))
            visit(i, np.zeros(len(i)), X[i], X[i + 1], 0)
        return Gap(float(lower), float(seen), witness, count, reached, float(tolerance))

    def self_clearance(self, *, query=None, radius=None, tolerance=0.00002, depth=8):
        """Check pairs of nonadjacent tapered segments, including times between keys."""
        return self._check(
            _Body(self.rig, _radii(radius), _check_pairs(query), tolerance),
            tolerance,
            depth,
        )

    def floor(self, height=0.0, *, tolerance=0.00001, depth=8):
        """Minimum height of joint centres above a horizontal plane."""
        if not np.isfinite(height):
            raise ValueError("Expected a finite floor height")
        return self._check(_Floor(height), tolerance, depth)

    def box(
        self, center, rotation, half_extent, *, radius=None, tolerance=0.00001, depth=8
    ):
        """Check a rigid box. Its centre moves linearly, its rotation by local shortest arc.

        Use one centre and one 3x3 rotation, or a [T,3] centre track and
        [T,3,3] rotation track. Half extents are constant. The local frame
        must follow the same clock as this motion.
        """
        mode = _Box(
            self.rig, len(self.q), center, rotation, half_extent, _radii(radius)
        )
        return self._check(mode, tolerance, depth)

    def markers(self, indices, active, goals, *, offset=None, subdivisions=8):
        """Bound marker drift along each uninterrupted interval.

        Goals [T,K,3] are world points. Offsets [K,3] are in the joint
        frames. A single active frame contributes only to the knot error.
        """
        ids = np.asarray(indices)
        n = len(self.q)
        if (
            ids.ndim != 1
            or not len(ids)
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= 73
        ):
            raise ValueError("Expected a nonempty array of Vicon joint indices")
        if not isinstance(subdivisions, int) or subdivisions < 1:
            raise ValueError("Expected a positive integer subdivision count")
        m = len(ids)
        keep = np.asarray(active)
        if keep.shape != (n, m) or keep.dtype != np.bool_:
            raise ValueError("Use a boolean [T,K] activity mask")
        target = _finite(goals, (n, m, 3), "World goals")
        u = (
            np.zeros((m, 3))
            if offset is None
            else _finite(offset, (m, 3), "Joint offsets")
        )
        knots = np.zeros(m)
        for j in range(0, n, 256):
            s = slice(j, j + 256)
            x = self.points[s][:, ids] + vec(
                to_global(self.q[s], self.rig.parents)[:, ids], u
            )
            knots = np.maximum(
                knots, np.where(keep[s], norm(x - target[s]), 0.0).max(axis=0)
            )
        seen = knots.copy()
        upper = knots.copy()
        valid = keep[1:] & keep[:-1]
        spans = np.flatnonzero(valid.any(1))
        for k in range(0, len(spans), 128):
            i = spans[k : k + 128]
            acc = self.acceleration[i][:, ids] + self.speed[i][:, ids] ** 2 * norm(u)
            erosion = acc / (8.0 * subdivisions**2)
            peak = np.zeros_like(acc)
            for t in np.linspace(0.0, 1.0, subdivisions + 1):
                q, r = self._pose(i, np.full(len(i), t))
                g = to_global(q, self.rig.parents)
                x = fk(g, self.rig.offsets, r, self.rig.parents)[:, ids] + vec(
                    g[:, ids], u
                )
                goal = (1.0 - t) * target[i] + t * target[i + 1]
                peak = np.maximum(peak, norm(x - goal))
            seen = np.maximum(seen, np.where(valid[i], peak, 0.0).max(axis=0))
            upper = np.maximum(
                upper, np.where(valid[i], peak + erosion, 0.0).max(axis=0)
            )
        return Drift(upper, seen, knots, valid.sum(axis=0))


class _Box:
    def __init__(self, rig, n, center, rotation, extent, radius):
        self.p = rig.parents.clip(min=0)
        self.r = radius
        self.c = _finite(np.broadcast_to(center, (n, 3)), (n, 3), "Box centre")
        self.q = _rotations(np.broadcast_to(rotation, (n, 3, 3)), (n, 3, 3))
        self.ext = _finite(extent, (3,), "Box half extents")
        if self.ext.min() <= 0:
            raise ValueError("Half extents must be positive")
        self.omega = rotvec(self.q[1:] @ tr(self.q[:-1]))
        self.curve = norm(self.ext) * norm(self.omega) ** 2

    def pose(self, i, u):
        s = np.minimum(i + 1, len(self.c) - 1)
        v = np.minimum(i, len(self.omega) - 1)
        centre = self.c[i] + np.broadcast_to(u, (len(i),))[:, None] * (
            self.c[s] - self.c[i]
        )
        Q = matrix(np.broadcast_to(u, (len(i),))[:, None] * self.omega[v]) @ self.q[i]
        return centre, Q

    def _plane(self, points):
        # Search the tapered segment in box coordinates. The signed
        # distance to a convex box minus an affine radius is convex.
        # An approximate minimum gives a valid witness. Any of its
        # supporting normals gives a conservative separation test.
        a = points[:, self.p]
        b = points - a
        r = self.r[self.p]
        slope = self.r - r

        def at(t):
            p = a + t[..., None] * b
            d = np.abs(p) - self.ext
            y = np.maximum(d, 0)
            length = norm(y)
            face = np.eye(3)[d.argmax(-1)]
            axis = np.where(
                (length > 1.0e-14)[..., None],
                y / np.maximum(length[..., None], 1.0e-14),
                face,
            )
            axis *= np.where(p >= 0, 1.0, -1.0)
            gap = length + np.minimum(0.0, d.max(-1)) - r - t * slope
            return gap, axis

        t = np.full(a.shape[:2], 0.5)
        for j in range(20):
            _, axis = at(t)
            t += np.where(_dot(axis, b) < slope, 1.0, -1.0) * (0.25 * 0.5**j)
        return at(t)

    def observe(self, x, i, u):
        center, R = self.pose(i, u)
        d, _ = self._plane((x - center[:, None]) @ R)
        t, k = np.unravel_index(d.argmin(), d.shape)
        return float(d[t, k]), (float((i + u)[t]), int(k))

    def bound(self, a, b, i, u, h, E):
        origin, R = self.pose(i, u + 0.5 * h)
        _, axis = self._plane(((a + b) * 0.5 - origin[:, None]) @ R)
        n = axis @ tr(R)
        n /= np.maximum(norm(n)[..., None], 1.0)
        box_error = self.curve[i, None] * (h * h / 8.0)

        def bound(x, time):
            center, rot = self.pose(i, time)
            limit = np.abs(n @ rot) @ self.ext + box_error
            y = x - center[:, None]
            size = self.r + E
            return (
                np.minimum(_dot(y, n) - size, _dot(y[:, self.p], n) - size[:, self.p])
                - limit
            ).min(axis=1)

        return np.minimum(bound(a, u), bound(b, u + h))
