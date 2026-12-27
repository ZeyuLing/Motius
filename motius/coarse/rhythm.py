"""Select integer instants for a shared free timing edit."""

from __future__ import annotations

import numpy as np

from .program import positions
from .tempo import apply_clock, instants, integer_clock, rates, support_clock


def geometry(c, t):
    y = c[t]
    hip = y[:, :3]
    spin = 0.17 * y[:, 3:9]
    w = positions(y)
    return np.column_stack(
        (hip * 1.8, spin * 1.75, w.reshape(len(y), -1), y[:, 9:15] * 0.55)
    ).astype(float)


def minimum_gaps(p, t):
    gaps = np.ones(len(t) - 1, dtype=int)
    for b in p.bindings:
        i, j = np.searchsorted(t, [b["start"], b["end"]])
        if j == i + 1:
            gaps[i] = 2
    return gaps


def paced(t, frames, raw, required, strength=0.06):
    span = 2
    # A chain optimization on successive pairs of integer knot positions.
    if len(t) < 2 or len(raw) != len(t) or not np.isfinite(raw).all():
        raise ValueError("Invalid key geometry")
    base = integer_clock(t, frames, required)
    if len(t) == 2 or (frames == t[-1] + 1 and (np.diff(t) >= required).all()):
        return base
    delta = np.diff(t) * (frames - 1) / (t[-1] - t[0])
    u = t * (frames - 1) / float(t[-1])
    q = base[:, None] + np.arange(-span, span + 1)[None, :]
    q[0, :] = 0
    q[-1, :] = frames - 1
    z = q[1:, None, :] - q[:-1, :, None]
    allowed = z >= required[:, None, None]
    dist = z.clip(min=1)
    m = np.diff(raw, axis=0)
    rms = np.sqrt(np.mean((m / delta[:, None]) ** 2) * m.shape[1]) + 0.01
    m = m / rms
    speed = np.linalg.norm(m, axis=-1) / delta
    baseline = delta[:, None, None] / dist
    # Keep local phase, reduce frame-rate discontinuities and resist introducing velocity spikes.
    cost = strength * (q[1:] - u[1:, None]) ** 2
    local = (
        cost[:, None, :]
        + 0.25 * np.clip(speed, 0.20, 2.30)[:, None, None] ** 2 * (baseline - 1) ** 2
    )
    local[~allowed] = np.inf
    sim = np.sum(m[1:] * m[:-1], axis=1)
    a = np.sum(m**2, axis=1)
    prev = dist[:-1, :, :, None]
    nxt = dist[1:, None, :, :]
    accel = (
        a[:-1, None, None, None] / prev**2
        + a[1:, None, None, None] / nxt**2
        - 2 * sim[:, None, None, None] / (prev * nxt)
    )
    # Penalize accelerations introduced by integer rounding. Retain the author's original accents.
    err = baseline - 1
    d1 = err[:-1, :, :, None] / delta[:-1, None, None, None]
    d2 = err[1:, None, :, :] / delta[1:, None, None, None]
    change = (
        a[:-1, None, None, None] * d1**2
        + a[1:, None, None, None] * d2**2
        - 2 * sim[:, None, None, None] * d1 * d2
    )
    excess = (0.65 * change + 0.35 * accel) * np.minimum(1.0, 4 / (prev + nxt))
    value = local[0]
    route = []
    for lag, table in zip(excess, local[1:]):
        o = value[:, :, None] + lag
        route.append(o.argmin(0))
        value = o.min(0) + table
    if not np.isfinite(value).any():
        raise ValueError("Infeasible phase edit")
    h, j = np.unravel_index(value.argmin(), value.shape)
    seq = [j, h]
    for r in route[::-1]:
        seq.append(int(r[seq[-1], seq[-2]]))
    z = q[np.arange(len(t)), seq[::-1]]
    if z[0] != 0 or z[-1] != frames - 1 or np.any(np.diff(z) < required):
        raise ArithmeticError("Infeasible phase edit")
    return z


def feasible(program, bare, ticks, candidate, render, bound):
    """Increase just those gaps which cause over-speed, preserving support spans.

    If a rendered trajectory cannot meet the rate budget in a few passes,
    the caller may keep the original. The returned ratio is measured after
    the full compiler. Hard schedules bypass this stage in the writer.
    """
    gaps = minimum_gaps(program, ticks)
    best = None
    for _ in range(7):
        c = render(candidate)
        v = rates(candidate, lambda _, curves=c: curves) / bound
        t = instants(candidate)
        over = np.maximum.reduceat(v.max(axis=1), t[:-1])
        ratio = float(over.max())
        if best is None or ratio < best[0]:
            best = (ratio, candidate, c)
        if ratio <= 1.0:
            break
        dt = np.diff(t)
        # Require an extra frame before trying another interpolant.
        gaps = np.maximum(
            gaps,
            np.where(
                over > 1, np.maximum(dt + 1, np.ceil(over * dt).astype(np.int64)), 1
            ),
        )
        need = max(candidate.frames, int(gaps.sum()) + 1)
        if need > max(program.frames * 2, program.frames + 12):
            break
        candidate = support_clock(
            program, apply_clock(bare, ticks, integer_clock(t, need, gaps))
        )
    return best
