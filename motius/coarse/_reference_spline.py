"""Source-aware interpolation for a measured core table on the 30 Hz grid."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from .kinematics import norm
from .program import CORE_TRACKS, Program, positions


def curves(program, t, v):
    y = program.execute()
    q = v.astype(float) / 10
    q[:, :3] /= 100
    q[:, 9:] /= 100
    q[:, 3:9] = np.deg2rad(q[:, 3:9])
    alt = CubicSpline(t, q, bc_type="natural", axis=0)(np.arange(len(y)))
    alt[t] = y[t, :21]
    return y, alt


def compile_grid(program, t, v, setting):
    if len(t) < 2:
        return program
    y, alt = curves(program, t, v)
    weight = np.repeat([int(c) for c in setting], 3) / 4.0
    y[:, :21] = y[:, :21].astype("d") * (1.0 - weight) + alt * weight
    channels = {
        k: np.column_stack(
            (np.arange(len(y)), y[:, i * 3 : i * 3 + 3].astype("d"))
        ).tolist()
        for i, k in enumerate(CORE_TRACKS)
    }
    return Program.independent(len(y), channels, events=program.events)


class _Score:
    """Compare world endpoints, motion and measured foot support, never a fine label."""

    def __init__(self, x):
        self.x = x[:, :21].astype(float)
        self.p = positions(self.x)
        v = norm(np.diff(self.p[:, 2:], axis=0)) * 30
        self.stance = (np.maximum(self.p[1:, 2:, 1], self.p[:-1, 2:, 1]) <= 0.115) & (
            v < 0.10
        )

    def summary(self, q):
        n, t, d = q.shape
        q = q.astype("f").astype(float)
        z = positions(q.reshape(n * t, d)).reshape(n, t, 4, 3)
        e = z - self.p
        y = norm(e) * 1000.0
        v = norm(np.diff(e, axis=1)) * 30
        j = norm(np.diff(z, n=3, axis=1)) * 1000
        a = norm(np.diff(e, n=3, axis=1)) * 1000
        g = np.abs(np.rad2deg(q[:, :, 3:9] - self.x[None, :, 3:9]))
        h = norm(q[:, :, :3] - self.x[:, :3]) * 1000
        ok = self.stance
        at = np.linalg.norm(np.diff(z[:, :, 2:], axis=1), axis=-1)
        support = at[:, ok].sum(1) * 1000
        drift = v[:, :, 2:][:, ok].sum(1) * 1000 / 30.0
        low = np.maximum(-z[:, :, 2:, 1].min((1, 2)), 0.0) * 1000

        def worst(x):
            return x.reshape(n, -1).max(1)

        def avg(x):
            return x.reshape(n, -1).mean(1)

        stats = [
            avg(y),
            worst(y),
            np.quantile(y, 0.95, axis=(1, 2)),
            avg(y[:, :, :2]),
            avg(y[:, :, 2:]),
            avg(v),
            worst(v),
            avg(a),
            worst(a),
            avg(j),
            worst(j),
            avg(h),
            worst(h),
            avg(g.max(2)),
            worst(g),
            support,
            drift,
            low,
            worst(norm(np.diff(z, axis=1))) * 30,
        ]
        return np.stack(stats, 1)


def select(x, base_program, t, v):
    """Search discrete track interpolants, keeping the baseline on every tie."""
    sc = _Score(x)
    y, alt = curves(base_program, t, v)
    z = y[:, :21].astype(float)
    delta = alt - z
    base = sc.summary(z[None])[0]

    def grid(tracks):
        tags = []
        for selected in tracks:
            for a in (4, 3, 2, 1):
                h = np.zeros(7, int)
                h[list(selected)] = a
                tags.append(h)
        return np.array(tags)

    def evaluate(tags):
        if len(tags) * len(z) > 32768 and len(tags) > 1:
            return np.concatenate(
                [evaluate(chunk) for chunk in np.array_split(tags, 2)]
            )
        w = np.repeat(tags, 3, axis=1)[:, None, :] / 4.0
        return sc.summary(z[None] + delta[None] * w)

    def improve(tags):
        s = evaluate(tags)
        passes = (s <= base + 1.0e-8).all(1)
        # These weights rank candidates only after every check has passed.
        weight = np.array(
            [
                3,
                0.5,
                0.7,
                0.5,
                0.5,
                1,
                0.15,
                1.2,
                0.1,
                0.1,
                0.1,
                0.5,
                0.1,
                0.5,
                0.1,
                0.1,
                0.2,
                0.1,
                0.15,
            ]
        )
        utility = (1 - s / (base + 1.0e-5)) @ weight
        utility[~passes] = -np.inf
        if not passes.any():
            return np.zeros(7, int), base, -np.inf
        best = utility.argmax()
        return tags[best], s[best], utility[best]

    sets = [range(7), range(5), (0, 1, 3, 4), (3, 4), (5, 6), (1, 2)] + [
        (i,) for i in range(7)
    ]
    tags = grid(sets)
    best, _, quality = improve(tags)
    for _ in range(2):
        shifted = np.where(tags > 0, tags, best)
        choice, _, gain = improve(shifted)
        if gain <= quality + 1.0e-6:
            break
        best, quality = choice, gain
    if not np.any(best) or quality <= 0:
        return "0000000"
    code = "".join(map(str, best))
    actual = compile_grid(base_program, t, v, code).execute()
    return (
        code
        if np.all(sc.summary(actual[None, :, :21])[0] <= base + 1.0e-8)
        else "0000000"
    )
