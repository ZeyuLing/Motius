"""Compile an explicit repeated gesture into ordinary, sparse wrist keys.

Keep both the requested event times and the wrist at each event fixed. A
neighboring preparation or follow-through can otherwise be the actual turning
point. There is no per-frame constraint channel sent to the refiner.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .program import sample_track
from .stance import _band, _product, _quadratic


def _axis(program, times):
    # Identify a dominant, reversing component without using action names.
    candidates = []
    for name in ("Lhand", "Rhand"):
        if name not in program.tracks:
            continue
        delta = np.diff(sample_track(program.tracks[name], times), axis=0)
        lengths = np.linalg.norm(delta, axis=-1)
        for axis, v in enumerate(delta.T):
            if np.min(abs(v)) < 0.16 or np.any(v[:-1] * v[1:] >= 0):
                continue
            if np.median(abs(v) / lengths) >= 0.65:
                candidates.append((min(abs(v)), name, axis))
    return max(candidates, default=None)


def _displacement(a, frames):
    # In a short neighborhood of each requested peak, keep its shoulders
    # at least a small margin inside the peak. The part outside the first
    # and last event can contain an earlier, slightly more extreme pose.
    v = np.diff(a[frames])
    sign = np.sign(np.r_[-v[0], v])
    amplitude = np.median(abs(v))
    gap = min(0.045, 0.018 * amplitude)
    cap = min(0.12, 0.25 * amplitude)
    n = len(a)
    lo, hi = np.full(n, -cap), np.full(n, cap)
    for i, (peak, s) in enumerate(zip(frames, sign, strict=True)):
        for direction in (-1, 1):
            j = i + direction
            if 0 <= j < len(frames):
                width = min(8, (abs(frames[j] - peak) - 1) // 2)
            else:
                width = min(18, 3 * abs(frames[i - direction] - peak))
            d = np.arange(1, width + 1)
            z = peak + direction * d
            take = (z > 0) & (z < n - 1)
            z, d = z[take], d[take]
            margin = gap * np.where(
                d == 1, 1.0, np.maximum(0.25, 1.1 - 0.085 * (d - 2))
            )
            bound = a[peak] - a[z] - s * margin
            if s > 0:
                hi[z] = np.minimum(hi[z], bound)
            else:
                lo[z] = np.maximum(lo[z], bound)
    fixed = np.r_[0, 1, frames, n - 2, n - 1]
    lo[fixed] = hi[fixed] = 0.0
    if (lo > hi).any() or (np.all(lo <= 0) and np.all(hi >= 0)):
        return None
    # Minimize ||x||^2 + 1.2^2 ||D x||^2 + 2.1^2 ||D2 x||^2.
    # A finite box and banded solver keep memory linear in the timeline.
    h = _band(n, 2.1**2)
    h[2, :-1] += 1.2**2
    h[2, 1:] += 1.2**2
    h[1, 1:] -= 1.2**2
    return lo + _quadratic(h, -_product(h, lo), hi - lo)


def meter_turns(program, times):
    """Respect an explicit clock on alternating unbound wrist motions.

    Non-alternating gestures, rigid grasps and inconsistent large changes
    retain the original gesture. In all cases, the event clock is unchanged.
    """
    t = np.asarray(times)
    if t.ndim != 1 or t.dtype.kind not in "iu" or len(t) < 2:
        raise ValueError("Expected ordered event frames")
    t = t.astype(np.int64)
    if t[0] < 0 or t[-1] >= program.frames or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid event frames")
    if program.bindings or len(t) < 4 or min(np.diff(t)) < 3:
        return program
    task = _axis(program, t)
    if task is None:
        return program
    _, name, axis = task
    track = np.asarray(program.tracks[name], float)
    left = max(0, t[0] - 21)
    right = min(program.frames - 1, t[-1] + 21)
    values = sample_track(track, np.arange(left, right + 1))
    local = t - left
    shift = _displacement(values[:, axis], local)
    if shift is None:
        return program
    # Keep the original keys. Insert at most four guards per turn.
    adj = (local[:, None] + [-2, -1, 1, 2]).ravel()
    adj = adj[(adj >= 0) & (adj < len(shift))]
    adj = adj[abs(shift[adj]) > 0.0005]
    orig = track[:, 0].astype(int)
    selected = (orig >= left) & (orig <= right)
    kept = np.unique(np.r_[local, adj, orig[selected] - left])
    data = np.column_stack([kept + left, values[kept]])
    # Evaluate at the original knots exactly, even if the final
    # interval of the interpolator incurs a rounding error.
    data[np.searchsorted(kept, orig[selected] - left)] = track[selected]
    data[:, axis + 1] += shift[kept]
    updated = np.vstack([track[orig < left], data, track[orig > right]])
    return replace(program, tracks={**program.tracks, name: updated})
