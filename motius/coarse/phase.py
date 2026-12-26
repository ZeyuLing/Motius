"""Test a caption join before treating a source performance as a fine label.

Both arguments are *observable* condition streams in actor coordinates.
Find a strictly increasing retiming with finite slope. Nothing here edits the
draft or assumes a one-to-one correspondence between words and motion frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kinematics import norm


def sample_at(x, time):
    """Piecewise-linear resampling at fractional frame numbers (not rotations)."""
    x = np.asarray(x)
    time = np.asarray(time)
    if not len(x) or not np.isfinite(time).all():
        raise ValueError("Need a finite clock and one or more samples")
    time = time.clip(0, len(x) - 1)
    lower = np.floor(time).astype(np.int64)
    upper = np.minimum(lower + 1, len(x) - 1)
    ratio = (time - lower).reshape(time.shape + (1,) * (x.ndim - 1))
    return x[lower] + (x[upper] - x[lower]) * ratio


def observable(c, count=48):
    """Length-independent proposal features in metres, with bounded velocities."""
    if c.ndim != 2 or c.shape[1] < 41 or len(c) < 2 or count < 3:
        raise ValueError("Invalid features or timeline")
    a = sample_at(c[:, :41], np.linspace(0, len(c) - 1, count))
    if not np.isfinite(a).all():
        raise ValueError("Non-finite program")
    return np.concatenate(
        [
            a[:, 17:29] * 0.5,
            0.65 * a[:, :1],
            a[:, 5:17] * 0.11,
            0.045 * np.tanh(a[:, 1:5] / 2),
            0.024 * np.tanh(a[:, 29:41] / 2),
        ],
        axis=-1,
    ).astype(np.float32)


def correspondence(a, b, band=0.24, penalty=0.027):
    """Return source phase at each draft knot, in units of the source grid.

    Allowed steps are (1,1), (1,2), (2,1). A large horizontal or vertical
    move pays a trapezoidal cost for *both* endpoints, plus a slope penalty.
    Work along antidiagonals in bounded batches, not nested Python frame loops.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 3 or a.shape != b.shape or not 0 <= band <= 1 or penalty < 0:
        raise ValueError("Expected two [B,K,D] arrays with the same shape")
    batch, n, d = a.shape
    if not batch or n < 3 or not d or not np.isfinite([a, b]).all():
        raise ValueError("Invalid alignment grid")
    cost = (
        np.square(a).sum(-1)[:, :, None]
        + np.square(b).sum(-1)[:, None, :]
        - 2 * (a @ b.swapaxes(1, 2))
    ).clip(min=0)
    # Two leading guard rows and columns allow negative candidate predecessors.
    cost = np.pad(cost, ((0, 0), (2, 0), (2, 0)))
    dp = np.full((batch, n + 2, n + 2), np.inf, np.float32)
    prev = np.zeros(dp.shape, np.int8)
    dp[:, 2, 2] = 0
    radius = int(band * (n - 1))
    for total in range(2, 2 * n - 1):
        low = max(1, total - n + 1, (total - radius + 1) // 2)
        high = min(n - 1, total - 1, (total + radius) // 2)
        if low > high:
            continue
        i = np.arange(low, high + 1) + 2
        j = total + 4 - i
        v = cost[:, i, j]
        weights = np.stack(
            [
                dp[:, i - 1, j - 1] + 0.5 * (v + cost[:, i - 1, j - 1]),
                dp[:, i - 1, j - 2] + 0.75 * (v + cost[:, i - 1, j - 2]) + penalty**2,
                dp[:, i - 2, j - 1] + 0.75 * (v + cost[:, i - 2, j - 1]) + penalty**2,
            ],
            axis=-1,
        )
        dp[:, i, j] = weights.min(-1)
        prev[:, i, j] = weights.argmin(-1)
    row = np.arange(batch)
    i = np.full(batch, n - 1)
    j = i.copy()
    result = np.zeros((batch, n), np.float32)
    for _ in range(n - 1):
        result[row, i] = j
        kind = prev[row, i + 2, j + 2]
        skipped = kind == 2
        result[row[skipped], i[skipped] - 1] = j[skipped] - 0.5
        j = np.maximum(j - 1 - (kind == 1), 0)
        i = np.maximum(i - 1 - skipped, 0)
    if (np.diff(result, axis=1) <= 0).any() or not np.isfinite(dp[:, -1, -1]).all():
        raise RuntimeError("Invalid monotone path")
    return result


def clock(path, draft_frames, source_frames):
    """Strict source clock with fixed endpoints. Does not stretch the draft."""
    path = np.asarray(path)
    if (
        path.ndim != 1
        or min(len(path), draft_frames, source_frames) < 2
        or path[0] != 0
        or path[-1] != len(path) - 1
        or np.any(np.diff(path) <= 0)
    ):
        raise ValueError("Invalid correspondence or frame count")
    t = np.linspace(0, len(path) - 1, draft_frames)
    return (
        np.interp(t, np.arange(len(path)), path) * (source_frames - 1) / (len(path) - 1)
    )


@dataclass(frozen=True)
class Agreement:
    """Residuals after the proposed time change. Shape [T,4] for the limbs."""

    time: np.ndarray
    endpoints: np.ndarray
    root_height: np.ndarray
    axes: np.ndarray
    velocities: np.ndarray

    def matches(self, position=0.08, angle=20, height=0.10, speed=1.25):
        """Diagnostic predicate for contact and articulation evidence in a pair."""
        body = np.repeat(self.axes[:, ::-1], 2, axis=1)
        return (
            (self.endpoints <= position)
            & (body <= angle)
            & (self.root_height[:, None] <= height)
            & (self.velocities <= speed)
        )


def agreement(draft, source, path=None):
    """Estimate observable disagreement on the draft clock, in m, degrees and m/s."""
    if path is None:
        path = correspondence(observable(draft)[None], observable(source)[None])[0]
    t = clock(path, len(draft), len(source))
    y = sample_at(source, t)

    def tips(x, start):
        return x[:, start : start + 12].reshape(-1, 4, 3)

    def axes(x):
        from .kinematics import from_six

        return from_six(x[:, 5:17].reshape(-1, 2, 6))

    cosine = ((axes(draft) * axes(y)).sum((-2, -1)) - 1) * 0.5
    change = np.gradient(t)
    return Agreement(
        t,
        norm(tips(draft - y, 17)),
        abs(draft[:, 0] - y[:, 0]),
        np.rad2deg(np.arccos(cosine.clip(-1, 1))),
        norm(tips(draft, 29) - tips(y, 29) * change[:, None, None]),
    )
