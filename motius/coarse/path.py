"""Smooth only the displacement of a prop. Preserve its original contact clock."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded


def _solve(data, mask, values, weight):
    n = len(data)
    if n < 4 or weight == 0:
        return np.where(mask[:, None], values, data)
    stencil = np.array([-1.0, 3.0, -3.0, 1.0])
    # Symmetric upper band storage for I + weight D3.T D3.
    a = np.zeros((4, n))
    a[-1] = 1.0
    for j in range(4):
        for i in range(j + 1):
            a[3 + i - j, j : j + n - 3] += weight * stencil[i] * stencil[j]
    x = values * mask[:, None]
    rhs = data.copy()
    for lag in (1, 2, 3):
        coeff = a[-1 - lag, lag:]
        rhs[lag:] -= x[:-lag] * coeff[:, None]
        rhs[:-lag] -= x[lag:] * coeff[:, None]
        coeff[mask[lag:] | mask[:-lag]] = 0.0
    a[-1, mask] = 1.0
    rhs[mask] = x[mask]
    ans = solveh_banded(a, rhs, overwrite_ab=True, overwrite_b=True)
    ans[mask] = values[mask]
    return ans


def smooth_displacement(x, pinned, *, gap=None, crate=False, weight=150.0):
    """Penalize jerk in the change of trajectory. Never smooth an authored impact."""
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("Invalid smoothing strength")
    x = np.asarray(x, float)
    pinned = np.asarray(pinned, bool)
    if (
        x.ndim != 2
        or pinned.shape != (len(x),)
        or x.shape != (len(x), 3)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid displacement")
    if gap is not None and (np.shape(gap) != (len(x),) or not np.isfinite(gap).all()):
        raise ValueError("Invalid clearance")
    if gap is not None:
        gap = np.asarray(gap, float)
    zero = np.zeros_like(x)
    # Smooth only the correction, preserving the original correction budget.
    out = _solve(x, pinned, zero, weight)
    if gap is None:
        return _bounded(out, x)
    if crate:
        # The projected source path already clears the feet on the floor.
        # Hold horizontal motion on approach to the toes.
        protected = pinned | (gap < 0.035)
        out[:, ::2] = _solve(x[:, ::2], protected, zero[:, ::2], weight)
    space = (gap - (0.068 if crate else 0.003)).clip(0)
    floor = -0.78 * space**2 / (space + 0.024)
    floor[pinned] = 0
    bind = pinned.copy()
    # Hard constraints added in parallel. Bound the number of re-solves on
    # long trajectories, then keep the clearance certificate on every sample.
    for _ in range(8):
        illegal = (out[:, 1] < floor - 1e-10) & ~bind
        if not illegal.any():
            break
        bind |= illegal
        out[:, 1:2] = _solve(x[:, 1:2], bind, floor[:, None], weight)
    out[:, 1] = np.maximum(out[:, 1], floor)
    return _bounded(out, x)


def _bounded(out, x):
    travel = np.linalg.norm(out, axis=1).max(initial=0)
    if travel > 0:
        out *= min(1.0, np.linalg.norm(x, axis=1).max() / travel)
    return out


def _cost(source, rig, vector, gap, candidate):
    from .continuity import rotvec
    from .kinematics import BODY73, norm, tr

    result, offset = candidate
    try:
        result.check()
    except ValueError:
        return 2, np.full(6, np.inf)
    points = rig.positions(result.local, result.root)
    floor = gap + offset[:, 1]
    invalid = (
        np.min(points[..., 1]) < -0.001
        or np.min(floor) < -0.001
        or np.any((floor < 0.0005) != (gap < 0.0005))
        or np.max(result.residual[result.support], initial=0) > 0.001
    )
    # Only compare active joints. Unbound fingers should not influence the decision.
    angles = []
    for j, chain in enumerate([(36, 37, 38, 39), (9, 10, 11, 12)]):
        active = result.required[:, j]
        if active.any():
            angles.append(
                norm(
                    rotvec(
                        tr(source.local[active][:, chain])
                        @ result.local[active][:, chain]
                    )
                )
            )
    error = np.concatenate(angles) if angles else np.zeros((1, 4))

    def bend(points):
        return norm(np.diff(points, n=3, axis=0)).mean() if len(points) > 3 else 0.0

    step = norm(rotvec(tr(result.local[:-1]) @ result.local[1:]))
    return int(invalid), np.array(
        [
            error.mean(),
            error[:, 2].mean(),
            bend(points[:, BODY73]),
            bend(vector + offset),
            step.max(initial=0.0),
            norm(offset).max(initial=0.0),
        ]
    )


def choose_path(source, rig, vector, gap, options, *, strict=False):
    """Choose a feasible path, preserving the posture of the original performance.

    Moving a prop is optional. Keep it fixed on ties and accept an extra smooth
    candidate only when there is no loss in arm angles, third differences,
    maximum angular step or travel budget.
    """
    costs = [_cost(source, rig, vector, gap, item) for item in options]
    best = 0
    for i, (bad, score) in enumerate(costs[1:], start=1):
        penalty, old = costs[best]
        count = 2 if i == 1 else 6
        if bad < penalty or (
            bad == penalty and np.all(score[:count] <= old[:count] + 1e-10)
        ):
            best = i
    if strict and costs[best][0] == 1:
        raise ValueError("Unresolved support or ground conflict after retargeting")
    return options[best]
