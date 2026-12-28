"""Caption-paired calibration of head, hand and foot turning amplitude.

Training pairs contain two independent performances with different clocks.
A small ridge regressor estimates three lag magnitudes per end joint.
At playback, select a bounded mix of angular bands from the generated
pose alone. No reference performance or extra input to the flow is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .continuity import matrix, rotvec
from .hinge import _dynamics
from .kinematics import (
    BODY73,
    FACING,
    PARENT,
    angles,
    from_six,
    heading,
    norm,
    to_global,
    tr,
    vec,
)
from .program import EFFECTORS, positions
from .project import fade, planted

# Store observations and guards in Vicon body order. Re-index the program's
# left-first tracks exactly once. Non-rotational end sites follow each hand.
ENDS = np.sort(FACING)
ORDER = np.argsort(FACING)
GROUP = np.array([0, 1, 1, 2, 2])
DESC = ((8, 9), (13, 36), (40, 63), (66, 68), (71, 73))
EPS = np.array([0.021, 0.047, 0.072])[:, None]
LAGS = (1, 5, 12)


def _anchors(q):
    world = to_global(q)
    yaw = angles(world[:, 0])[0]
    return tr(heading(yaw))[:, None] @ world[:, ENDS]


def powers(a):
    a = a.reshape(len(a), a.shape[1], -1)
    return np.stack(
        [
            norm(
                np.diff(a, axis=0)
                if t == 1
                else a[min(len(a) - 1, t) :] - a[: -min(len(a) - 1, t)]
            ).mean(0)
            for t in LAGS
        ]
    )


def _features(q, c):
    # Invariant to constant turns or translations of the entire animation.
    x = _anchors(q)
    w = to_global(q)
    local = q[:, ENDS]
    vp = tr(heading(angles(w[:, 0])[0]))[:, None] @ w
    tips = positions(c)
    tip = np.concatenate([c[:, None, :3], tips[:, ORDER[1:] - 1]], 1)
    move = powers(tip)
    vs = vec(tr(heading(c[:, 3]))[:, None], tip - c[:, None, :3])
    vabs = powers(vs)
    localpowers = powers(local)
    spread = np.percentile(tip[..., 1], [5, 50, 95], axis=0)
    # Heading-relative changes, articulation and co-movement.
    d = powers(x)
    a = np.concatenate(
        [
            np.log(h + EPS)
            for h in [d, localpowers, powers(vp[:, PARENT[ENDS]]), move * 3, vabs * 3]
        ]
        + [spread]
    )
    return a, x


def band(x, short, long):
    m = gaussian_filter1d(
        x, short, axis=0, mode="nearest", truncate=3.0
    ) - gaussian_filter1d(x, long, axis=0, mode="nearest", truncate=3.0)
    # Skew part of the chord in the rotating local frame.
    u = tr(x) @ m
    v = 0.5 * (u - tr(u))
    return v[..., [2, 0, 1], [1, 2, 0]]


def atoms(x, local):
    return np.stack(
        [band(y, s, l) for y in [x, local] for s, l in [(0.7, 3.4), (1.8, 10.7)]],
        axis=-2,
    )


def delta(v):
    # Saturate smoothly to avoid jumps at a clipping threshold.
    cap = np.deg2rad(np.array([17, 24, 24, 16, 16]))[None, :, None]
    return v / np.sqrt(1 + (norm(v)[..., None] / cap) ** 2)


CFG = np.array(
    [
        [0.0, 0.0, 0.0, 0.0],
        [0.6, 0.6, 0.0, 0.0],
        [0.9, 1.25, 0, 0],
        [0.6, 0.9, 0.3, 0.3],
        [0.2, 0.25, 0.65, 1.2],
        [0, 0, 0.65, 0.75],
        [0.95, 0.55, 0.2, 0],
        [1.2, 1.8, 0.25, 0.4],
        [0.15, 0.6, 0.4, 0.6],
        [0.3, 0.4, 0, 0],
        [0.2, 0.2, 0.2, 0.2],
        [-0.2, -0.3, 0, 0],
    ]
)


def guard_mask(curves, program, points):
    """Protect marked rotations, prop bindings and hands close to the floor."""
    if curves.shape[1] == 63:
        fixed = curves[:, 33:].reshape(len(curves), 5, 6).any((0, 2))[ORDER]
    else:
        fixed = np.zeros(5, bool)
    if program is not None:
        for a in program.bindings:
            fixed[ORDER[1 + EFFECTORS.index(a["joint"])]] = True
    fixed[1:3] |= np.min(points[:, [12, 39], 1], 0) < 0.13
    return fixed


def _weights(c, program, points):
    fixed = guard_mask(c, program, points)
    foot = planted(positions(c))[1][:, ORDER[3:] - 1] | (points[:, [65, 70], 1] < 0.118)
    foot |= np.stack([points[:, i:j, 1].min(1) for i, j in DESC[3:]], 1) < 0.022
    w = np.ones((len(c), 5))
    w[:, 3:] = np.stack([1.0 - fade(col, 6) for col in foot.T], 1)
    w[:, fixed] = 0.0
    return w


def _observations(f):
    return np.concatenate(
        [f, np.broadcast_to(f.mean(-1, keepdims=True), f.shape)], -2
    ).swapaxes(-1, -2)


def _expand(value, mean, scale):
    x = ((value - mean) / scale).clip(-4, 4)
    return np.concatenate([x, x * x], -1)


def _apply(local, root, rig, points, weight, change):
    ids = BODY73[ENDS]
    trial = local.copy()
    trial[:, ids] = local[:, ids] @ matrix(weight[..., None] * change)
    skip = weight.max(0) == 0
    for v, ref, cap in zip(
        _dynamics(trial[:, ids]),
        _dynamics(local[:, BODY73]),
        np.radians([36.0, 45.0, 9.0]),
        strict=True,
    ):
        skip |= v.max(0) > min(cap, ref.max() + 1.0e-9)

    # The triangle estimate of a direction reversal is also used by
    # older archives reporting angle-space velocity statistics.
    def reversal(q):
        v = rotvec(q[1:] @ tr(q[:-1]))
        t = norm(v)
        return 0.5 * (t[:-1] + t[1:] - norm(v[:-1] + v[1:]))

    skip |= reversal(trial[:, ids]).max(0) > min(
        np.radians(9.0), reversal(local[:, BODY73]).max() + 1.0e-9
    )
    xyz = rig.positions(trial, root)
    for j, (lo, hi) in enumerate(DESC):
        if np.any(xyz[:, lo:hi, 1] < np.minimum(0.001, points[:, lo:hi, 1]) - 1.0e-7):
            skip[j] = True
    ok = ~skip
    local[:, ids[ok]] = trial[:, ids[ok]]
    return int(np.sum(ok))


@dataclass
class TurnPrior:
    """One regressor each for the head, the two wrists and the two ankles."""

    center: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    mean: np.ndarray

    def __post_init__(self):
        for v, shape in zip(
            (self.center, self.scale, self.coef, self.mean),
            ((3, 36), (3, 36), (3, 72, 3), (3, 3)),
            strict=True,
        ):
            if v.shape != shape or not np.isfinite(v).all():
                raise ValueError("Malformed turn prior")
        if np.any(self.scale <= 0):
            raise ValueError("Invalid feature scales")

    @classmethod
    def fit(cls, rows):
        """Fit from (predicted 24 local rotations, curves, reference lag powers, guard).

        Use only training assets. Reference power is powers(_anchors(reference))
        on its original clock. A true guard excludes that joint's observation.
        """
        f = []
        labels = []
        guards = []
        for q, c, target, guard in rows:
            if (
                q.shape != (len(c), 24, 3, 3)
                or len(q) < 3
                or target.shape != (3, 5)
                or guard.shape != (5,)
                or np.any(target < 0)
                or not np.isfinite(target).all()
            ):
                raise ValueError("Invalid paired turn sample")
            f.append(_features(q, c)[0])
            labels.append(target)
            guards.append(guard)
        if not f:
            raise ValueError("Empty training set")
        feature = _observations(np.stack(f))
        train = np.log(np.stack(labels) + EPS).transpose(0, 2, 1)
        selected = ~np.asarray(guards, dtype=bool)
        params = []
        for group in range(3):
            ix = selected & (GROUP[None] == group)
            phi = feature[ix]
            if len(phi) < 2:
                raise ValueError("Insufficient unbound examples")
            mu = phi.mean(0)
            sigma = phi.std(0).clip(0.08)
            x = _expand(phi, mu, sigma)
            y = train[ix]
            med = y.mean(0)
            beta = np.linalg.solve(x.T @ x + 200 * np.eye(x.shape[1]), x.T @ (y - med))
            params.append((mu, sigma, beta, med))
        return cls(*(np.stack(col) for col in zip(*params, strict=True)))

    def save(self, path):
        with Path(path).open("wb") as f:
            np.savez_compressed(
                f,
                version=1,
                order=ENDS,
                center=self.center,
                scale=self.scale,
                coef=self.coef,
                mean=self.mean,
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as v:
            if v["version"].item() != 1 or not np.array_equal(v["order"], ENDS):
                raise ValueError("Unsupported turn prior")
            return cls(*(v[k] for k in ("center", "scale", "coef", "mean")))

    def apply(self, local, curves, root, rig, program=None):
        """Modify only unbound leaf rotations. Return the number of eligible tracks."""
        if len(local) < 3:
            return 0
        q = local[:, BODY73].astype(float)
        x = rig.positions(local, root)
        w = _weights(curves, program, x)
        f, h = _features(q, curves)
        phi = _expand(_observations(f), self.center[GROUP], self.scale[GROUP])
        expected = (
            np.exp(np.einsum("ki,kij->kj", phi, self.coef[GROUP]) + self.mean[GROUP]).T
            - EPS
        )
        d = atoms(h, q[:, ENDS])
        current = np.stack(
            [
                powers(h @ matrix(delta(np.einsum("tlec,e->tlc", d, weights))))
                for weights in CFG
            ]
        )
        # Modest relative weighting at low amplitudes, quadratic at high.
        loss = (np.sqrt(current + EPS) - np.sqrt(expected + EPS)) ** 2 + 0.18 * (
            current - expected
        ) ** 2
        score = loss.mean(1) + 0.0016 * np.mean(CFG**2, axis=1)[:, None]
        z = CFG[np.argmin(score, axis=0)]
        v = delta(np.einsum("tlec,le->tlc", d, z))
        return _apply(local, root, rig, x, w, v)


def training_rows(bank):
    """Read packed rotations, curves and asynchronous targets from an NPZ."""
    with np.load(bank, allow_pickle=False) as data:
        keys = data["asset"]
        if len(set(keys)) != len(keys):
            raise ValueError("Each training asset must be unique")
        rot, c = data["body"], data["curves"]
        off = 0
        for n, label, guard, _ in zip(
            data["size"], data["label"], data["guard"], keys, strict=True
        ):
            segment = slice(off, off + n)
            yield (
                from_six(rot[segment].astype(float)),
                c[segment].astype(float),
                label,
                guard,
            )
            off += n
        if off != len(rot) or off != len(c):
            raise ValueError("Inconsistent training lengths")


def main():
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    prior = TurnPrior.fit(training_rows(args.bank))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    prior.save(args.output)


if __name__ == "__main__":
    main()
