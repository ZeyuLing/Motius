"""Optimize a short event on the intersection of the upper- and lower-body
contact manifolds. Each frame has just two translational degrees of freedom.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .kinematics import (
    BASES,
    BENDS,
    BODY73,
    TIPS,
    angles,
    heading,
    norm,
    to_global,
    tr,
    unit,
    vec,
)

H = BODY73[BASES[2:]]
K = BODY73[BENDS[2:]]
F = BODY73[TIPS[2:]]


def rotation(a, b):
    # Only local arcs are used. All vector lengths are validated on input.
    u = unit(a)
    v = unit(b)
    x = np.cross(u, v)
    s = np.sum(u * v, -1)
    I = np.eye(3)
    w = np.cross(I, x[..., None, :])
    return (
        s[..., None, None] * I
        + w
        + (x[..., None] * x[..., None, :]) / (1.0 + s[..., None, None]).clip(min=1.0e-9)
    )


def speed(z):
    rel = tr(z[..., :-1, :, :, :]) @ z[..., 1:, :, :, :]
    v = rel[..., [2, 0, 1], [1, 2, 0]] - rel[..., [1, 2, 0], [2, 0, 1]]
    return np.rad2deg(np.arctan2(norm(v), np.trace(rel, axis1=-1, axis2=-2) - 1.0))


def tail(z):
    a = z.reshape(len(z), -1)
    h = 0.99 * (a.shape[1] - 1)
    i = int(np.floor(h))
    j = int(np.ceil(h))
    v = np.partition(a, (i, j), axis=-1)
    return (1.0 + i - h) * v[:, i] + (h - i) * v[:, j]


class Event:
    """Move the pelvis on the surface swept out by the lower spine.

    Pivot around the chest and reconstruct the legs with the original ankle
    transforms. The orientation of the pelvis stays fixed.
    """

    def __init__(self, r, root, rig, c, *, width=3, limit=5.9, free=None):
        self.dtype = r.dtype
        self.r = r.astype("d")
        self.root = root.astype("d")
        self.limit = limit
        self.g = g = to_global(self.r, rig.parents)
        x = self.x = rig.positions(self.r, self.root)
        self.a, self.b = (
            norm(rig.offsets[K].astype("d")),
            norm(rig.offsets[F].astype("d")),
        )
        self.goal = c[:, :3].astype("d")
        hand = x[:, BODY73[TIPS[:2]]] - self.root[:, None]
        self.wrist = hand - vec(
            heading(angles(self.r[:, 0])[0])[:, None], c[:, 9:15].reshape(len(c), 2, 3)
        )
        self.knee = self.bends(x[:, F] - x[:, H])
        d = np.abs(np.diff(self.knee, n=3, axis=0))
        i, j = map(int, np.unravel_index(d.argmax(), d.shape))
        err = norm(root - self.goal)
        top = np.argsort(err)[-3:] if err.max() > 0.0005 else []
        indexes = np.r_[max(0, i - width) : min(i + 4 + width, len(c))]
        s = np.unique(np.r_[indexes, top]).astype(int)
        if free is not None:
            s = s[free[s]]
        self.ids = s
        self.where = (i, j)
        self.normal = x[s, 1] - x[s, 4]
        n = unit(self.normal)
        r0 = unit(np.cross(n, np.eye(3)[np.argmin(np.abs(n), 1)]))
        self.basis = np.stack([r0, np.cross(n, r0)], 1)
        self.base = x[s, 1:4] - x[s, 4:5]
        self.hip = x[s[:, None], H]
        self.joint = x[s[:, None], K]
        self.foot = x[s[:, None], F]
        self.ank = self.foot - self.hip
        self.original = norm(self.ank)
        self.lens = norm(self.joint - self.hip), norm(self.foot - self.joint)
        self.upper = np.maximum(self.original, self.a + self.b - 1.0e-5)
        self.lower = np.minimum(self.original, np.abs(self.a - self.b) + 0.0002)
        self.nodes = np.r_[1, 4, H, K, F]
        self.follow = np.r_[0:4, H, K]
        self.parent = g[s[:, None], np.asarray(rig.parents)[self.nodes]]
        self.self_g = g[s[:, None], self.nodes]
        self.template = self.r[s[:, None], self.nodes]
        self.input_vel = speed(self.r)
        self.pos = x[:, self.follow]
        self.fullmax = norm(np.diff(x[:, BODY73], axis=0, n=3)).max() * 1000.0
        self.J = np.zeros((len(s), len(x)))
        self.J[np.arange(len(s)), s] = 1.0
        self.N = 2 * len(s)
        self.origin = self.raw(np.zeros((1, self.N)))[0] if self.N else None

    def bends(self, d):
        return np.rad2deg(
            np.arccos(
                (
                    (np.sum(d * d, -1) - self.a**2 - self.b**2)
                    / (2.0 * self.a * self.b)
                ).clip(-1.0, 1.0)
            )
        )

    def move(self, parameters):
        v = (
            np.einsum(
                "bnd,nde->bne", parameters.reshape(-1, len(self.ids), 2), self.basis
            )
            * 0.001
        )
        spin = rotation(self.normal, self.normal + v)
        offset = vec(spin, self.normal) - self.normal
        leg = self.ank - offset[:, :, None]
        e = unit(leg)
        pole = vec(rotation(self.ank, leg), self.joint - self.hip)
        pole = unit(pole - e * np.sum(pole * e, axis=-1, keepdims=True))
        d = norm(leg)
        a, b = self.lens
        t = (d * d + a * a - b * b) / (2.0 * np.maximum(d, 1.0e-9))
        arc = np.sqrt(np.maximum(0.0, a * a - t * t))
        h = e * t[..., None] + pole * arc[..., None]
        thigh = rotation(self.joint - self.hip, h)
        shin = rotation(self.foot - self.joint, leg - h)
        change = np.concatenate(
            [spin[:, :, None], tr(spin[:, :, None]), thigh, tr(thigh) @ shin, tr(shin)],
            axis=2,
        )
        turn = self.template + tr(self.parent) @ (change - np.eye(3)) @ self.self_g
        return offset, turn, leg, spin, h

    def raw(self, parameters):
        z, turn, leg, spin, h = self.move(parameters)
        n = len(z)
        s = self.ids

        def edit(x, y):
            a = np.broadcast_to(x, (n, *x.shape)).copy()
            a[:, s] = y
            return a

        knee = edit(self.knee, self.bends(leg))
        root = edit(self.root, self.root[s] + z)
        centers = self.x[s, 4]
        cols = np.concatenate(
            [
                (self.root[s] + z)[:, :, None],
                vec(spin[:, :, None], self.base) + centers[None, :, None],
                self.hip + z[:, :, None],
                self.hip + z[:, :, None] + h,
            ],
            axis=2,
        )
        body = edit(self.pos, cols)
        rotations = edit(self.r[:, self.nodes], turn)
        rate = speed(rotations)
        speedraw = np.broadcast_to(self.input_vel, (n, *self.input_vel.shape)).copy()
        speedraw[:, :, self.nodes] = rate
        q = {}

        def both(tag, t, *, peak=True):
            u = t.reshape(n, -1)
            q[tag] = u.mean(1)
            if peak:
                q[tag + "max"] = u.max(1)

        both("root", norm(root - self.goal) * 1000.0)
        both("track", norm(self.wrist - (root - self.root)[:, :, None]) * 1000.0)
        both("step", norm(np.diff(root, axis=1)) * 1000.0, peak=False)
        both("jerk", norm(np.diff(root, axis=1, n=3)) * 1000.0)
        both("speed", np.abs(np.diff(knee, axis=1)))
        dv = np.abs(np.diff(knee, axis=1, n=3))
        both("peak", dv)
        a3 = norm(np.diff(body, axis=1, n=3)) * 1000.0
        both("joint", a3)
        q["jointmax"] = np.maximum(q["jointmax"], self.fullmax)
        both("knee", a3[:, :, -2:], peak=False)
        q["spin_legs"] = speedraw[:, :, 63:].max((1, 2))
        q["spin"] = speedraw.max((1, 2))
        q["spin99"] = tail(speedraw)
        q["body99"] = tail(speedraw[:, :, BODY73])
        q["distance"] = norm(z).max(1) * 1000.0
        q["outside"] = (
            np.maximum(norm(leg) - self.upper, self.lower - norm(leg)).max((1, 2))
            * 1000.0
        )
        q["floor"] = -body[:, :, :, 1].min((1, 2)) * 1000.0
        self.labels = list(q)
        self.peak = self.labels.index("peakmax")
        self.mean = self.labels.index("peak")
        return np.stack(list(q.values()), 1)

    def solve(self, iterations=45, tol=0.0005, penalty=0.005):
        if not self.N:
            return None
        target = self.origin + tol
        target[-3:] = [self.limit, 0.00002, max(0.0, self.origin[-1]) + 0.0001]
        cache = []

        def evaluation(u):
            if not cache or not np.array_equal(u, cache[0]):
                eps = 0.0001
                mat = self.raw(
                    u[None] + np.r_[np.zeros((1, self.N)), eps * np.eye(self.N)]
                )
                g = (mat[1:] - mat[0]) / eps
                cache[:] = [u.copy(), mat[0], g.T]
            return cache[1:]

        def fun(u):
            q, j = evaluation(u)
            return q[self.peak] + q[self.mean] + penalty * (u @ u), j[self.peak] + j[
                self.mean
            ] + 2.0 * penalty * u

        def slack(u):
            return target - evaluation(u)[0]

        def jac(u):
            return -evaluation(u)[1]

        starts = np.zeros(self.N)
        out = minimize(
            fun,
            starts,
            jac=True,
            method="SLSQP",
            constraints=[{"type": "ineq", "fun": slack, "jac": jac}],
            bounds=[(-self.limit, self.limit)] * self.N,
            options={"maxiter": iterations, "ftol": 1.0e-6},
        )
        u = out.x
        if not np.isfinite(u).all():
            return None
        return self._apply(u)

    def _apply(self, u):
        active = np.flatnonzero(np.any(u.reshape(-1, 2) != 0.0, axis=1))
        if not len(active):
            return None
        step, rot, *_ = self.move(u[None])
        r = self.r.copy()
        root = self.root.copy()
        indices = self.ids[active]
        r[indices[:, None], self.nodes] = rot[0, active]
        root[indices] += step[0, active]
        return r.astype(self.dtype), root

    def isolated(self):
        """Retract a single root glitch on the chest-centred sphere.

        Keep all neighbouring frames bitwise unchanged. A temporal optimizer
        can otherwise spread the impulse into an entirely stationary hold.
        """
        if not self.N:
            return None
        residual = self.goal - self.root
        distance = norm(residual)
        j = int(np.argmax(distance[self.ids]))
        i = self.ids[j]
        if not 0 < i < len(distance) - 1 or distance[i] < 0.0002:
            return None
        if distance[i] <= distance[i - 1] + distance[i + 1]:
            return None
        u = self.normal[j]
        v = u + residual[i]
        den = u @ v
        if den <= 1.0e-9:
            return None
        # Project the target ray onto the tangent plane, in millimetres.
        wish = self.basis[j] @ residual[i] * ((u @ u) / den) * 1000.0
        size = norm(wish)
        if size < 1.0e-6:
            return None
        step = np.zeros((len(self.ids), 2))
        step[j] = wish * min(1.0, self.limit / size)
        return self._apply(step.ravel())
