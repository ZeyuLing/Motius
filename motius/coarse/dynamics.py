"""Choose an integer clock for a free text proposal from observed dynamics.

The predicted statistics are used only to schedule keys. A sampler sees the
same control channels as a hand-authored or measured program. The two
regressions need no correspondence between a generated take and a recording.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np

from .kinematics import FPS, REST, TIPS, norm, to_local, trunk
from .program import Program, positions
from .tempo import LIMITS, instants, map_clock, rates, support_clock

FIELDS = (
    "frames",
    "vel",
    "acc",
    "jerk",
    "tip_speed",
    "root_speed",
    "spin",
    "mean_spin",
    "p99_spin",
    "high_freq",
)


def motion_stats(world, xyz):
    """Measured targets at 30 Hz. Inputs are body rotations and positions in metres.

    Outputs include length, mean first through third differences (mm),
    peak effector and root speeds (m/s), peak, mean and 99th percentile local
    joint steps (degrees) and a ratio of jerk to average displacement.
    """
    n = len(world)
    world = np.asarray(world, dtype=float)
    xyz = np.asarray(xyz, dtype=float)
    if (
        n < 4
        or world.shape != (n, 24, 3, 3)
        or xyz.shape != (n, 24, 3)
        or not np.isfinite(world).all()
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Expected at least four frames with the 24 body joints")
    local = to_local(world)
    # atan2 is stable for almost stationary bones stored in float32.
    rot = local[1:] @ local[:-1].swapaxes(-1, -2)
    skew = rot - rot.swapaxes(-1, -2)
    sine = norm(skew[..., [2, 0, 1], [1, 2, 0]])
    cosine = np.trace(rot, axis1=-2, axis2=-1) - 1.0
    step = np.rad2deg(np.arctan2(sine, cosine))
    speed = norm(np.diff(xyz, axis=0)) * 1000
    acc = norm(np.diff(xyz, n=2, axis=0)).mean() * 1000
    jerk = norm(np.diff(xyz, n=3, axis=0)).mean() * 1000
    return np.array(
        [
            n,
            speed.mean(),
            acc,
            jerk,
            speed[:, TIPS].max() * FPS * 0.001,
            speed[:, 0].max() * FPS * 0.001,
            step.max(),
            step.mean(),
            np.quantile(step, 0.99, method="lower"),
            jerk / (0.1 + speed.mean()),
        ]
    )


def descriptor(c):
    """Fixed geometric features of the executed coarse trajectory."""
    if len(c) < 4 or c.ndim != 2 or c.shape[1] < 21 or not np.isfinite(c).all():
        raise ValueError("Expected at least four finite poses")
    tip = positions(c)
    root = c[:, None, :3]
    yaw, pitch, twist, tilt, lean, roll = c[:, 3:9].T
    hip = trunk(yaw, tilt, roll) @ REST.T
    chest = trunk(yaw + twist, pitch, lean) @ REST.T
    mid = root[:, 0] + 0.245 * hip[:, :, 1]
    neck = mid + 0.23 * chest[:, :, 1]
    high = neck + 0.14 * chest[:, :, 1]
    u = chest[:, :, 0]
    l = hip[:, :, 0]
    shoulders = neck[:, None] + np.array([0.20, -0.20])[:, None] * u[:, None]
    hips = root + np.array([0.105, -0.105])[:, None] * l[:, None]
    # Body proxies are computed from authored coordinates, independent of predicted joints.
    x = np.concatenate(
        [
            root,
            tip,
            mid[:, None],
            neck[:, None],
            high[:, None],
            shoulders,
            hips,
            (shoulders + tip[:, :2]) * 0.5,
            (hips + tip[:, 2:]) * 0.5,
            tip[:, 2:],
        ],
        axis=1,
    )
    angles = np.concatenate([hip, chest], axis=-1).reshape(len(c), -1)
    out = []
    for order in (1, 2, 3):
        v = 1000 * norm(np.diff(x, n=order, axis=0))
        theta = norm(np.diff(angles, n=order, axis=0)) * 30
        out.extend(
            [
                v.mean(),
                v[:, 0].mean(),
                v[:, 1:3].mean(),
                v[:, 3:5].mean(),
                theta.mean(),
                v.max(),
                theta.max(),
                np.quantile(v.mean(1), 0.95),
            ]
        )
    out = np.log(np.array(out).clip(0.001))
    return np.r_[out, np.log(float(len(c))), 1.0]


def fit_proxy(pairs, regularization=3.0):
    """Calibrate predicted fine dynamics from generated *training* clips.

    Each pair contains that sample's executed world controls and motion_stats
    of its own output from the reference sampler.
    """
    x = []
    y = []
    for c, m in pairs:
        m = np.asarray(m, float)
        if (
            m.shape != (len(FIELDS),)
            or not np.isfinite(m).all()
            or (m < 0).any()
            or m[0] != len(c)
        ):
            raise ValueError("Expected statistics on the same timeline")
        x.append(descriptor(c))
        y.append(np.log(np.maximum(m[1:], 0.001)))
    if not x or not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("Supply examples and positive regularization")
    x = np.asarray(x)
    penalty = np.eye(x.shape[1]) * regularization
    penalty[-1, -1] = 0
    return np.linalg.solve(x.T @ x + penalty, x.T @ np.asarray(y))


@dataclass(frozen=True)
class MotionClock:
    """Use only on untimed prompts. lookup returns ten positive values in FIELDS order.

    source identifies the training subset, text estimator and reference sampler.
    The original clock is always a candidate. The search penalizes speed and verifies local rate limits. Use
    explicit scene keys for prescribed timing and contact.
    """

    source: str
    lookup: Callable[[str], np.ndarray]
    proxy: np.ndarray

    def __post_init__(self):
        a = np.asarray(self.proxy, dtype=float).copy()
        if (
            not self.source.strip()
            or not callable(self.lookup)
            or a.shape != (26, 9)
            or not np.isfinite(a).all()
        ):
            raise ValueError(
                "Expected a named estimator and a finite 26 by 9 calibration"
            )
        a.flags.writeable = False
        object.__setattr__(self, "proxy", a)

    def identity(self):
        return {
            "method": "motion-clock-v2",
            "source": self.source,
            "proxy": sha256(self.proxy.astype("<f8", copy=False).tobytes()).hexdigest(),
        }

    def schedule(self, program: Program, caption, render):
        """Change only time, re-evaluating the final compiler on each candidate."""
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError("Missing caption")
        if program.frames < 4:
            return program
        if any(
            b.get("palm_support") not in ("plant", "slide") for b in program.bindings
        ):
            raise ValueError("Scene timing requires an explicit edit")
        expected = np.asarray(self.lookup(caption), float)
        if (
            expected.shape != (len(FIELDS),)
            or not np.isfinite(expected).all()
            or np.any(expected <= 0)
        ):
            raise ValueError("Expected ten positive statistics")
        target = np.log(expected)
        t = instants(program)
        n = program.frames
        bare = replace(program, bindings=[])

        def build(frames):
            if frames == n:
                return program
            return support_clock(program, map_clock(bare, t, frames, None))

        def measure(p):
            c = render(p)
            if len(c) != p.frames:
                raise ValueError("Compiler changed duration")
            speed = rates(p, lambda _: c).max(axis=0)
            return speed, np.r_[np.log(len(c)), descriptor(c) @ self.proxy]

        old, m = measure(program)
        bound = np.maximum(
            LIMITS,
            [
                expected[5] * 1.25,
                expected[6] * 0.35,
                expected[4] * 1.30,
                expected[4] * 1.15,
            ],
        )
        bound = np.minimum(bound, [15.0, 30.0, 26.0, 24.0])
        bound = np.maximum(bound, np.minimum(old, bound * 1.35))
        weights = np.array([0.80, 0.50, 0.22, 0.070, 0.11, 0.0, 0.13, 0.16, 0.02, 0.06])
        best = (np.inf, program)
        seen = set()

        def propose(frames):
            nonlocal best
            if frames in seen:
                return
            seen.add(frames)
            p = build(frames)
            v, y = (old, m) if frames == n else measure(p)
            residual = y - target
            fit = 2 * (np.hypot(1.0, residual) - 1) @ weights
            over = max(0.0, (v / bound).max() - 1)
            cost = fit + 0.12 * np.log(p.frames / n) ** 2 + 1.6 * over**2
            if cost < best[0]:
                best = (cost, p)

        lo = max(min(24, n), len(t), int(np.floor(n * 0.33)))
        # Wider search on short clips. Long scenes retain the original take
        # as a candidate and can still speed up without an absolute cap.
        hi = max(lo + 1, min(max(550, int(np.ceil(n * 0.90))), int(np.ceil(n * 1.5))))
        options = [
            n,
            int(np.clip(round(expected[0]), lo, hi)),
            *np.rint(np.geomspace(lo, hi, 13)).astype(int),
        ]
        for value in sorted(set(options)):
            propose(int(value))
        lengths = best[1].frames * np.exp([-0.092, -0.060, -0.033, 0.033, 0.060, 0.092])
        for value in np.unique(np.clip(np.rint(lengths), lo, hi)):
            propose(int(value))
        origin = best[1]
        from .rhythm import feasible, geometry, minimum_gaps, paced
        from .tempo import apply_clock

        raw = geometry(render(program), t)
        required = minimum_gaps(program, t)
        candidates = [origin, program]
        for factor in (0.96, 1.0, 1.05, 1.11):
            frames = max(int(required.sum()) + 1, round(origin.frames * factor))
            for strength in (0.07, 0.014):
                desired = paced(t, frames, raw, required, strength)
                candidates.append(support_clock(program, apply_clock(bare, t, desired)))
        winner = (float("inf"), float("inf"), program)
        visited = set()
        for p in candidates:
            key = instants(p).tobytes()
            if key in visited:
                continue
            visited.add(key)
            ratio, p, c = feasible(program, bare, t, p, render, bound)
            residual = np.r_[np.log(p.frames), descriptor(c) @ self.proxy] - target
            fit = 2 * (np.hypot(1.0, residual) - 1) @ weights
            loss = (
                fit
                + 0.12 * np.log(p.frames / n) ** 2
                + 0.30 * max(0, residual[9] + 0.15) ** 2
                + 0.35 * max(0, residual[3] - 0.15) ** 2
                + 0.18 * max(0, residual[6] - 0.35) ** 2
            )
            penalty = max(0.0, ratio - 1)
            if (penalty, loss) < winner[:2]:
                winner = (penalty, loss, p)
        return winner[2]
