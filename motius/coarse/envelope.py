"""Fit world-space contacts to a skeleton before estimating rotations.

A simultaneous wrist and ankle contact restricts the pelvis to the
intersection of reach balls. Preserve those exact contacts and report how
much the character would have to move. This geometric envelope cannot
certify a full articulated pose. Projection checks marker orientations and
collisions after sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded

from .adapt import constraints, fair
from .anatomy import basis
from .ground import Ground
from .kinematics import BASES, heading, norm, tr, vec
from .program import CORE, CORE_TRACKS, positions
from .project import planted
from .repair import _factor


@dataclass(frozen=True)
class ReachFit:
    """Control curves and diagnostic distances in metres.

    minimum is the largest framewise lower bound before temporal smoothing.
    peak and rms measure the proposed pelvis displacement. anchor_error
    measures world position drift at authored contacts. free_excess is the
    largest remaining length deficit at an unbound wrist or ankle.
    """

    curves: np.ndarray
    minimum: float
    peak: float
    rms: float
    anchor_error: float
    free_excess: float
    changed_frames: int

    def within(self, budget):
        """Reject a change that exceeds the user's extra pelvis travel."""
        if (
            isinstance(budget, (bool, np.bool_))
            or not isinstance(budget, (np.integer, np.floating, float, int))
            or not np.isfinite(budget)
            or budget < 0
        ):
            raise ValueError("Expected a finite nonnegative pelvis budget in metres")
        if self.peak > budget + 1.0e-7:
            raise ValueError(
                f"Pelvis correction {self.peak:.6f} m exceeds budget {budget:.6f} m (lower bound {self.minimum:.6f} m)"
            )
        return self.curves


def _closest(x, r):
    """Return closest feasible point, or None for an empty intersection in R3.
    A nonzero minimizer lies on a sphere, a circle, or two triple points.
    For a degenerate tangency any deterministic point of the tied circle
    suffices if no other sphere is active. Extra active constraints are
    handled by the corresponding triples, including coincident radii.
    """
    m = len(x)
    if not m or np.all(norm(x) <= r):
        return np.zeros(3)
    xyz = []

    def add(z):
        if np.all(norm(x - z) <= r + 2e-8):
            xyz.append(z)

    for i, d in enumerate(norm(x)):
        if d >= r[i]:
            add(x[i] * (1.0 - r[i] / d))
    if xyz:
        return min(xyz, key=lambda y: y @ y)
    for i, j in combinations(range(m), 2):
        delta = x[j] - x[i]
        s = float(np.linalg.norm(delta))
        if s < 1e-10 or s > r[i] + r[j] + 1e-10 or s < abs(r[i] - r[j]) - 1e-10:
            continue
        e = delta / s
        a = (r[i] ** 2 - r[j] ** 2 + s**2) / (2 * s)
        o = x[i] + a * e
        h = np.sqrt(max(0.0, r[i] ** 2 - a * a))
        v = o @ e * e - o
        if np.linalg.norm(v) < 1e-10:
            v = np.cross(e, np.eye(3)[int(np.argmin(abs(e)))])
        add(o + v * (h / np.linalg.norm(v)))
        for k in range(j + 1, m):
            b = x[k] - o
            p = b - e * (e @ b)
            d = np.linalg.norm(p)
            if d < 1.0e-10:
                continue
            t = (b @ b + h * h - r[k] ** 2) / (2 * d)
            if abs(t) > h + 1.0e-10:
                continue
            g = np.cross(e, p / d) * np.sqrt(max(0.0, h * h - t * t))
            add(o + p * (t / d) + g)
            add(o + p * (t / d) - g)
    return min(xyz, key=lambda y: y @ y) if xyz else None


def _project_all(x, r, mask, *, penalty=24.0, stiffness=40.0, iterations=256):
    # Projection onto reach balls with a common temporally regularized translation.
    # The primal solve has a symmetric band of width five. Final projection
    # of the converged iterate uses a nearest point on the intersection.
    n = len(x)
    at_risk = np.flatnonzero((mask & (norm(x) > r)).any(1))
    shortest = np.zeros((n, 3))
    for i in at_risk:
        use = mask[i]
        d = _closest(x[i, use], r[use])
        if d is None:
            raise ValueError(f"No common pelvis translation at {i}")
        shortest[i] = d
    if not len(at_risk):
        return shortest, shortest, 0
    b = np.zeros((3, n))
    b[0] = 1.0 + penalty * mask.sum(1)
    for coeff, weight in [
        ((-1.0, 1.0), 0.20 * stiffness),
        ((1.0, -2.0, 1.0), stiffness),
    ]:
        m = n - len(coeff) + 1
        if m <= 0:
            continue
        for i, p in enumerate(coeff):
            for lag, q in enumerate(coeff[i:]):
                b[lag, i : i + m] += weight * p * q
    tri = cholesky_banded(b[: min(n, 3)], lower=True, check_finite=False)
    z = shortest[:, None] * mask[..., None]
    u = np.zeros_like(z)
    for k in range(iterations):
        old = z
        d = cho_solve_banded((tri, True), penalty * (z - u).sum(1), check_finite=False)
        a = d[:, None] + u
        delta = a - x
        z = (
            x + delta * np.minimum(1.0, r / np.maximum(1.0e-12, norm(delta)))[..., None]
        ) * mask[..., None]
        diff = d[:, None] * mask[..., None] - z
        u += diff
        if k % 8 == 7 and max(np.max(abs(diff)), np.max(abs(z - old))) < 2.0e-7:
            break
    left = x - d[:, None]
    for i in np.flatnonzero((mask & (norm(left) > r)).any(1)):
        m = mask[i]
        step = _closest(left[i, m], r[m])
        if step is None:
            raise ArithmeticError(f"Inconsistent reach at {i}")
        d[i] += step
    if np.max((norm(x - d[:, None]) - r)[mask], initial=0.0) >= 3.0e-8:
        raise ArithmeticError("Residual error in reach intersection")
    return d, shortest, k + 1


def _restore_local(c, delta, pinned, still, surface):
    out = c.astype(float)
    old = positions(out)
    out[:, :3] += delta
    y = old.copy()
    for k in range(4):
        hold = pinned[:, k] | still[:, k]
        path = delta.copy()
        if k >= 2:
            # A low foot generally belongs to the floor. Defer to an explicit
            # binding at any height, and otherwise follow a jump in mid-air.
            level = np.clip((old[:, k, 1] - 0.095) / 0.13, 0.0, 1.0)
            level = np.where(surface, level * level * (3.0 - 2.0 * level), 1.0)
            path *= level[:, None]
        y[:, k] += fair(path, np.zeros_like(path), hold, 12.0, relative=False)
    out[:, 9:15] = vec(
        tr(heading(out[:, 3]))[:, None], y[:, :2] - out[:, None, :3]
    ).reshape(-1, 6)
    out[:, 15:21] = y[:, 2:].reshape(-1, 6)
    return out.astype(c.dtype)


def _bound(c, rig):
    # The clavicle can rotate. Count the collar length once and replace
    # the neutral shoulder centre by the clavicle socket.
    info = basis(c, rig)
    reach = info.reach.copy()
    center = info.origin.copy()
    u = np.array([[1.0, 0.10, 0.10], [-1.0, 0.10, 0.10]])
    paid = norm(rig.body[BASES[:2]])
    center[:, :2] -= vec(info.axes[:, :2], u * (paid / norm(u))[:, None])
    reach[:2] += paid
    return center, reach


def _solve(origin, reach, lo, hi):
    """Regularized least squares with soft reach and hard box constraints."""
    pelvis, stiffness, penalty, rho = 12.0, 18.0, 2600.0, 22.0
    n = len(lo)
    link = np.column_stack((-np.ones(4), np.eye(4)))
    m = np.diag([pelvis, 1.0, 1.0, 1.0, 1.0]) + rho * (np.eye(5) + link.T @ link)
    vals, q = np.linalg.eigh(m)
    factors = [_factor(n, float(a), stiffness) for a in vals]

    # The incidence matrix and temporal band matrix act on separate axes.
    def linear(rhs):
        b = q.T @ rhs
        for k, f in enumerate(factors):
            b[:, k] = cho_solve_banded((f, True), b[:, k], check_finite=False)
        return q @ b

    slack = rho / (penalty + rho)
    x = np.zeros_like(lo)
    e = np.zeros_like(origin)
    u = np.zeros_like(x)
    v = np.zeros_like(e)
    for i in range(178):
        old = x
        mid = linear(rho * (x - u + link.T @ (e - v)))
        y = link @ mid
        pre = mid + u
        x = np.clip(pre, lo, hi)
        r = y + v + origin
        span = norm(r)
        excess = np.maximum(0.0, 1.0 - reach / np.maximum(1.0e-8, span))
        e = r * (1.0 - (1.0 - slack) * excess[..., None]) - origin
        u += mid - x
        v += y - e
        if i % 8 == 7:
            err = max(np.abs(mid - x).max(), np.abs(y - e).max(), np.abs(old - x).max())
            if err < 2.0e-6:
                break
    return x


def _adjust_free(c, rig, fixed, still, active):
    a = c.astype(float)
    pts = positions(a)
    center, reach = _bound(a, rig)
    reach += 0.003
    offset = pts - center
    floor = np.where(active[:, None], np.array([0.035, 0.035, 0.055, 0.055]), -np.inf)
    lock = fixed | (still & (pts[..., 1] >= floor) & active[:, None])
    # The pelvis and all previously established world contacts are fixed.
    lo = np.full((len(a), 5, 3), -np.inf)
    hi = -lo
    lo[:, 0, :] = hi[:, 0, :] = 0.0
    lo[:, 1:, 1] = floor - pts[..., 1]
    lo[:, 1:][lock] = hi[:, 1:][lock] = 0.0
    if not np.any(norm(offset) > reach) and not np.any(lo > 0):
        return c, 0.0
    d = _solve(offset, reach, lo, hi)
    end = pts + d[:, 1:]
    a[:, 9:15] = vec(
        tr(heading(a[:, 3]))[:, None], end[:, :2] - a[:, None, :3]
    ).reshape(-1, 6)
    a[:, 15:21] = end[:, 2:].reshape(-1, 6)
    out = a.astype(c.dtype)
    err = norm(positions(out.astype(float)) - center) - reach
    return out, float(np.max(err[~fixed], initial=0.0))


def fit(program, curves, rig, *, floor=True):
    """Fit ordinary root, trunk and world-objective tracks without retiming."""
    if rig is None:
        raise ValueError("Reach fitting requires the target rig")
    fixed, local = constraints(program)
    if local.any():
        raise ValueError("Reach fitting preserves world bindings only")
    c = np.asarray(curves)
    if (
        c.shape != (program.frames, 63)
        or c.dtype not in (np.float32, np.float64)
        or not np.isfinite(c).all()
    ):
        raise ValueError("Invalid control curves")
    if (
        np.any(c[:, CORE:])
        or not set(program.tracks).issubset(CORE_TRACKS)
        or program.arcs
    ):
        raise ValueError("Reach fitting requires plain endpoint curves")
    if isinstance(floor, Ground):
        active = floor.active(len(c), program)
    elif type(floor) is bool:
        active = np.full(len(c), floor)
    else:
        raise ValueError("Expected a ground interval or a boolean")
    center, r = _bound(c.astype(float), rig)
    # Leave six millimetres for the bent pose and projection.
    r -= 0.006
    if np.any(r <= 0.0):
        raise ValueError("Degenerate reach")
    pts = positions(c.astype(float))
    d, minimum, it = _project_all(pts - center, r, fixed)
    still = planted(pts)[1] & active[:, None]
    moved = _restore_local(c, d, fixed, still, active) if it else c
    z, excess = _adjust_free(moved, rig, fixed, still, active)
    error = float(np.max(norm(positions(z.astype(float)) - pts)[fixed], initial=0.0))
    if error > 3.0e-6:
        raise ArithmeticError("A world anchor moved")
    delta = norm(z[:, :3].astype(float) - c[:, :3])
    return ReachFit(
        z.copy() if z is c else z,
        float(norm(minimum).max()),
        float(delta.max()),
        float(np.mean(delta**2) ** 0.5),
        error,
        excess,
        int((delta > 0.001).sum()),
    )
