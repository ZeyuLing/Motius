"""Identify hard limits on a program's wrist and ankle dynamics.

All measurements use the executed world curves. Distances are in metres and
derivatives are finite differences per second at the program frame rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np

from .adapt import constraints
from .ground import Ground
from .kinematics import FPS, norm
from .program import EFFECTORS, WIDTH, positions
from .project import planted


@dataclass(frozen=True)
class Peak:
    """A measured peak and a certified lower bound for the same derivative.

    Any interpolation on this frame grid that agrees with the declared
    contacts, endpoints and tolerated poses reaches at least `minimum`.
    The actual maximizer and the certificate may involve different intervals.
    """

    value: float
    start: int
    minimum: float
    witness: tuple[int, ...]


@dataclass(frozen=True)
class Limits:
    speed: Peak
    acceleration: Peak
    jerk: Peak


def _budget(limit):
    if (
        isinstance(limit, (bool, np.bool_))
        or not isinstance(limit, (int, float, np.integer, np.floating))
        or not np.isfinite(limit)
        or limit < 0
    ):
        raise ValueError("Expected a nonnegative displacement in metres")
    return float(limit)


def _timeline(program, curves, floor):
    c = np.asarray(curves)
    if (
        c.dtype not in (np.float32, np.float64)
        or c.shape != (program.frames, WIDTH)
        or not np.isfinite(c).all()
    ):
        raise ValueError("Expected finite executed control curves")
    if isinstance(floor, Ground):
        active = floor.active(program.frames, program)
    elif type(floor) is bool:
        active = np.full(program.frames, floor, dtype=bool)
    else:
        raise ValueError("Expected a ground interval or a boolean")
    p = positions(c.astype(float))
    world, local = constraints(program)
    fixed = world | local | (planted(p)[1] & active[:, None])
    fixed[[0, -1]] = True
    # A reach program materializes one sample per frame. Its event clock
    # retains the original beats. Also protect sparse and independent keys.
    events = np.zeros(len(p), bool)
    events[program.events] = True
    if len(program.times) < len(p):
        events[program.times] = True
    for track in program.tracks.values():
        events[np.asarray(track)[:, 0].astype(int)] = True
    return p, fixed, events, active


def _measure(x, time, limit, order):
    if len(x) <= order:
        return Peak(0.0, 0, 0.0, ())
    rate = FPS**order
    measured = norm(np.diff(x, n=order, axis=0))
    first = int(np.argmax(measured))
    actual = float(measured[first] * rate)
    if len(time) <= order:
        return Peak(actual, first, 0.0, ())
    # Inserting intermediate frames expresses each divided difference
    # as a convex combination of divided differences on shorter spans.
    # On adjacent integer frames k! times that value equals the kth
    # forward difference. The triangle inequality gives a lower bound
    # on the largest required norm even when keys have tolerance balls.
    t = np.lib.stride_tricks.sliding_window_view(time, order + 1)
    gaps = (t[:, :, None] - t[:, None, :]) + np.eye(order + 1)
    coeff = factorial(order) / np.prod(gaps, axis=-1)
    z = x[t]
    approx = np.einsum("ik,ikd->id", coeff, z - z[:, :1])
    slack = (np.abs(coeff) * limit[t]).sum(-1)
    lb = norm(approx) - slack
    i = int(lb.argmax())
    if lb[i] <= 0:
        return Peak(actual, first, 0.0, ())
    return Peak(actual, first, min(actual, float(lb[i] * rate)), tuple(map(int, t[i])))


def limits(program, curves, *, floor=True, tolerance=0.0):
    """Report per-endpoint lower bounds for a fixed program clock.

    Pass the world curves from `execution` or `preflight(...).curves`.
    Tolerance in metres applies to free key poses only. Set it to None
    to omit free poses altogether. Endpoints, bound sites and detected
    plants stay exact in all cases. A small bound does not prove feasibility.
    """
    p, fixed, keys, _ = _timeline(program, curves, floor)
    freedom = 0.0 if tolerance is None else _budget(tolerance)
    out = {}
    for i, j in enumerate(EFFECTORS):
        time = np.flatnonzero(
            fixed[:, i] if tolerance is None else (fixed[:, i] | keys)
        )
        r = np.where(fixed[:, i], 0.0, freedom)
        out[j] = Limits(*(_measure(p[:, i], time, r, k) for k in (1, 2, 3)))
    return out
