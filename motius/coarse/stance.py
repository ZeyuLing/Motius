"""Transport the leg extension of a free text draft into the training distribution.

The fitted curves are population quantiles. Neither paired timings nor reference
poses are needed, and the flow still sees only executed skeletal tracks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solveh_banded

from .kinematics import BASES, BENDS, TIPS, norm, trunk, vec


def _ramp(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _room(curves, rig):
    """Vertical room under the shorter of two reachable hip heights, in leg lengths."""
    if rig is None:
        raise ValueError("Stance calibration needs the output skeleton")
    c = np.asarray(curves, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] < 21 or len(c) < 1 or not np.isfinite(c).all():
        raise ValueError("Expected finite whole-body controls")
    b = rig.body
    upper, lower = norm(b[BENDS[2:]]), norm(b[TIPS[2:]])
    if np.any(upper <= 0) or np.any(lower <= 0):
        raise ValueError("Degenerate leg segment")
    length = upper + lower
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError("Nonpositive leg length")
    scale = length.mean()
    hip = vec(trunk(c[:, 3], c[:, 6], c[:, 8])[:, None], b[BASES[2:]]) + c[:, None, :3]
    ankle = c[:, 15:21].reshape(-1, 2, 3)
    delta = hip - ankle
    squared = length**2 - delta[..., 0] ** 2 - delta[..., 2] ** 2
    # A horizontal separation beyond reach admits no lift. In particular,
    # a foot above the hip must not make an infeasible leg look feasible.
    clearance = np.where(
        squared > 0, np.sqrt(np.maximum(0, squared)) - delta[..., 1], 0.0
    )
    room = clearance.min(axis=1) / scale
    up = np.cos(c[:, 6]) * np.cos(c[:, 8])
    height = c[:, 1] / scale
    return room, scale, ankle, up, height, delta


def _quantiles(samples, rig, q):
    clips = []
    for curves in samples:
        if len(curves) < 2:
            continue
        room, L, ankle, up, height, _ = _room(curves, rig)
        speed = 30 * norm(np.gradient(ankle, axis=0))
        planted = (
            (speed < 0.35 * L)
            & (ankle[..., 1] < 0.15 * L)
            & (ankle[..., 1] > -0.06 * L)
        )
        use = planted.any(1) & (up > 0.75) & (height > 0.73)
        if use.any():
            # Equal clip mass irrespective of duration or number of steps.
            clips.append(np.quantile(room[use], q))
    if not clips:
        raise ValueError("No upright stance frames in calibration data")
    return np.quantile(clips, q)


def _isotonic(values):
    """Least-squares nondecreasing fit by pooling adjacent violators."""
    sums = []
    counts = []
    for v in values:
        sums.append(v)
        counts.append(1)
        while len(sums) > 1 and sums[-2] / counts[-2] > sums[-1] / counts[-1]:
            value = sums.pop()
            count = counts.pop()
            sums[-1] += value
            counts[-1] += count
    return np.repeat(np.asarray(sums) / counts, counts)


def _band(n, weight):
    """Upper bands of I + weight D2.T D2."""
    a = np.zeros((3, n))
    a[2] = 1.0
    a[2, :-2] += weight
    a[2, 1:-1] += 4 * weight
    a[2, 2:] += weight
    a[1, 1:-1] -= 2 * weight
    a[1, 2:] -= 2 * weight
    a[0, 2:] += weight
    return a


def _product(a, x):
    r = a[2] * x
    for j in (1, 2):
        r[j:] += a[2 - j, j:] * x[:-j]
        r[:-j] += a[2 - j, j:] * x[j:]
    return r


def _system(a, target, fixed, z):
    matrix = a.copy()
    rhs = target - _product(a, z)
    rhs[fixed] = z[fixed]
    matrix[2, fixed] = 1.0
    for j in (1, 2):
        matrix[2 - j, j:][fixed[j:] | fixed[:-j]] = 0.0
    return solveh_banded(matrix, rhs, check_finite=False)


def _active_set(a, target, bound, x):
    """Feasible active-set fallback for ill-conditioned near-extension frames."""
    x = np.clip(x, 0.0, bound)
    fixed = (x == 0) | (x == bound)
    for _ in range(8 * len(x) + 20):
        z = np.where(fixed, x, 0.0)
        trial = _system(a, target, fixed, z)
        d = trial - x
        outside = (~fixed) & ((trial < 0) | (trial > bound))
        if outside.any():
            ids = np.flatnonzero(outside)
            wall = np.where(d[ids] < 0, 0.0, bound[ids])
            distance = (wall - x[ids]) / d[ids]
            index = distance.argmin()
            step = np.clip(distance[index], 0.0, 1.0)
            x = np.clip(x + step * d, 0.0, bound)
            x[ids[index]] = wall[index]
            fixed[ids[index]] = True
            continue
        x = trial
        gradient = _product(a, x) - target
        violation = np.where(
            fixed & (bound > 0), np.where(x == 0, -gradient, gradient), 0.0
        )
        k = violation.argmax()
        if violation[k] < 1e-8:
            return np.clip(x, 0.0, bound)
        fixed[k] = False
    raise ValueError("Could not solve the bounded stance trajectory")


def _quadratic(a, target, bound):
    """Solve the box QP in upper band form, with a feasible fallback."""
    x = solveh_banded(a, target, check_finite=False)
    if np.all((x >= 0) & (x <= bound)):
        return x
    previous = None
    for _ in range(20):
        trial = x + (target - _product(a, x)) / a[2]
        fixed = (trial < 0) | (trial > bound) | (bound <= 0)
        z = np.where(trial > bound, bound, 0.0)
        if (
            previous is not None
            and np.array_equal(previous[0], fixed)
            and np.array_equal(previous[1], z)
        ):
            return np.clip(x, 0.0, bound)
        previous = (fixed, z)
        x = _system(a, target, fixed, z)
    return _active_set(a, target, bound, x)


def _smooth(target, bound, stiffness):
    if len(target) < 3 or not stiffness:
        return np.clip(target, 0.0, bound)
    return _quadratic(_band(len(target), stiffness), target, bound)


def _curvature(x):
    a = np.zeros((3, len(x) + 2))
    a[2, :-2] += x
    a[2, 1:-1] += 4 * x
    a[2, 2:] += x
    a[1, 1:-1] -= 2 * x
    a[1, 2:] -= 2 * x
    a[0, 2:] += x
    return a


def _steer(target, bound, stiffness, s, u, v, angular, rounds=5, cut=0.3):
    """Damped Gauss-Newton fit with a robust penalty on knee acceleration.

    The Jacobian is diagonal in time. D2 couples only two neighbours in
    either direction, so every local approximation stays pentadiagonal.
    """
    n = len(target)
    x = _smooth(target, bound, stiffness)
    if not angular or n < 4:
        return x
    base = _band(n, stiffness)
    const = (s[..., 0] ** 2 + s[..., 2] ** 2 - u**2 - v**2) / (2 * u * v)

    def angles(z):
        delta = s[..., 1] + z[:, None]
        c = const + delta**2 / (2 * u * v)
        value = np.arccos(np.clip(c, -1.0, 1.0))
        j = -delta / (u * v * np.maximum(0.055, np.sin(value)))
        j[(c >= 1) | (c <= -1)] = 0.0
        return value, j

    def energy(x):
        a, _ = angles(x)
        d = np.diff(a, n=2, axis=0)
        return (
            0.5 * x @ _product(base, x)
            - target @ x
            + angular * cut**2 * (np.sqrt(1 + (d / cut) ** 2) - 1).sum()
        )

    value = energy(x)
    for _iteration in range(rounds):
        a, j = angles(x)
        d = np.diff(a, n=2, axis=0)
        w = angular / np.sqrt(1.0 + (d / cut) ** 2)
        H = base.copy()
        rhs = target.copy()
        for h in range(2):
            K = _curvature(w[:, h])
            r = j[:, h]
            rhs += r * _product(K, x * r - a[:, h])
            H[2] += r * r * K[2]
            for z in (1, 2):
                H[2 - z, z:] += r[:-z] * r[z:] * K[2 - z, z:]
        y = _quadratic(H, rhs, bound)
        for _ in range(6):
            trial = energy(y)
            if trial <= value + 1.0e-14:
                break
            y = 0.5 * (x + y)
        if trial > value or np.max(abs(y - x)) < 1e-6:
            break
        x, value = y, trial
    return x


@dataclass(frozen=True)
class StanceMap:
    """Monotone map of normalized vertical room, applied to authored drafts once."""

    draft: tuple[float, ...]
    reference: tuple[float, ...]
    version: int = 1

    def __post_init__(self):
        if type(self.version) is not int or self.version not in (1, 2):
            raise ValueError("Unsupported stance version")
        for field in ("draft", "reference"):
            data = np.asarray(getattr(self, field), dtype=float)
            if (
                data.ndim != 1
                or len(data) < 2
                or not np.isfinite(data).all()
                or np.any(np.diff(data) < 0)
            ):
                raise ValueError("Expected finite monotone stance quantiles")
            object.__setattr__(self, field, tuple(data.tolist()))
        if len(self.draft) != len(self.reference) or np.any(np.diff(self.draft) <= 0):
            raise ValueError("Stance abscissas must be distinct and match ordinates")

    @classmethod
    def fit(cls, drafts, references, rig, *, stabilize=False):
        """Fit unpaired training populations. Every sequence contributes equally.

        Version 2 corrects for extension lost when smoothing angular curvature.
        Feedback uses population statistics only, never matching individual frames.
        """
        if stabilize:
            drafts = tuple(drafts)
        q = np.linspace(0.0, 1.0, 201)[1:-1]
        x = _quantiles(drafts, rig, q)
        y = _quantiles(references, rig, q)
        # Collapse exact ties (repeated integer-centimetre poses).
        values, first, n = np.unique(x, return_index=True, return_counts=True)
        mid = first + (n - 1) // 2
        if not stabilize:
            return cls(values, y[mid])
        ordinates = y[mid].copy()
        for _ in range(3):
            model = cls(values, ordinates, 2)
            current = _quantiles((model.apply(a, rig) for a in drafts), rig, q)
            ratio = np.clip(y / np.maximum(current, 2e-4), 0.4, 1.5)
            correction = ordinates * ratio[mid] ** 0.85
            ordinates = _isotonic(np.minimum(values, np.maximum(0.0, correction)))
        return cls(values, ordinates, 2)

    def identity(self):
        return {
            "version": self.version,
            "draft": list(self.draft),
            "reference": list(self.reference),
        }

    @classmethod
    def load(cls, path):
        import json
        from pathlib import Path

        obj = json.loads(Path(path).read_bytes())
        if (
            not isinstance(obj, dict)
            or obj.get("version") not in (1, 2)
            or set(obj) != {"version", "draft", "reference"}
        ):
            raise ValueError("Invalid stance file")
        return cls(obj["draft"], obj["reference"], obj["version"])

    def apply(self, curves, rig, *, pinned=None):
        """Lift only the hip channel. Leave all authored bindings and detail untouched."""
        room, L, feet, up, height, delta = _room(curves, rig)
        if not np.issubdtype(curves.dtype, np.floating):
            raise ValueError("Use floating-point controls")
        fixed = np.any(curves[:, 21:] != 0, axis=-1)
        if pinned is not None:
            pinned = np.asarray(pinned)
            if pinned.shape != room.shape or pinned.dtype != np.bool_:
                raise ValueError("Expected one boolean per frame")
            fixed |= pinned
        # Do not modify flight, deep crouches, or inversions. The approach to
        # each boundary is continuous. Recorded foot positions stay in world space.
        contact = _ramp((0.225 - feet[..., 1].min(1) / L) / 0.09)
        active = contact * _ramp((height - 0.635) / 0.19) * _ramp((up - 0.41) / 0.37)
        bound = np.minimum(np.clip(room - 0.0008, 0.0, 0.125), 0.155 * active)
        bound[fixed] = 0.0
        dst = curves.copy()
        # Identity maps must extend by identity beyond the fitted percentiles.
        if self.draft == self.reference:
            return dst
        if bound.any():
            target = np.interp(room, self.draft, self.reference)
            desired = np.clip(room - target, 0.0, 0.118) * active
            desired = np.minimum(desired, bound)
            if not desired.any():
                return dst
            if self.version == 1:
                lift = _smooth(desired, bound, 28.0)
            else:
                u = norm(rig.body[BENDS[2:]]).astype(float) / L
                v = norm(rig.body[TIPS[2:]]).astype(float) / L
                lift = _steer(desired, bound, 16.0, delta / L, u, v, 0.29)
            dst[:, 1] += L * lift
        return dst
