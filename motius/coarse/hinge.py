"""Suppress unsupported changes of twist without changing the joint paths."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .continuity import matrix, rotvec
from .kinematics import BASES, BODY73, norm, tr, unit, vec


def _dynamics(x):
    """Per-frame angular rates in radians, changes in rate and backtracking."""

    v = rotvec(x[1:] @ tr(x[:-1]))
    speed = norm(v)
    acc = norm(np.diff(v, axis=0))
    reversal = (speed[1:] + speed[:-1] - norm(rotvec(x[2:] @ tr(x[:-2])))) * 0.5
    return speed, acc, reversal


def _turn(chain, axis_a, axis_b, offsets):
    """Turn about the rest axes of both bones, with an inverse at each child."""
    a = matrix(axis_a * offsets[:, 0, None])
    b = matrix(axis_b * offsets[:, 1, None])
    return np.stack(
        (chain[:, 0] @ a, tr(a) @ chain[:, 1] @ b, tr(b) @ chain[:, 2]), axis=1
    )


def _score(speed, acc, rev):
    return np.array([speed.max(), acc.max(), rev.max(), (acc**2).sum()])


def _fit(chain, ref, axes, rates, base):
    current = _dynamics(chain)
    s, acc, rev = current
    if acc.max() < 0.29 and rev.max() < 0.105 and s.max() < 0.55:
        return None
    # Only penalize a strong acceleration or reversal that wasn't already
    # in the denoised track within one sample of this frame.
    prev, ac0, r0 = [maximum_filter1d(v, 3, axis=0) for v in _dynamics(ref)]
    marker = (acc > np.maximum(0.29, ac0 * 1.03 + 0.027)) | (
        rev > np.maximum(0.11, r0 * 1.1 + 0.03)
    )
    critical = s > np.maximum(0.55, prev + 0.10)
    marker |= critical[:-1] | critical[1:]
    if not marker.any():
        return None
    before = _score(*current)
    p99 = np.percentile(rates, 99)
    amp = np.r_[0.0, marker.any(1).astype(float), 0.0]
    amp = gaussian_filter1d(maximum_filter1d(amp, 9), 1.3)
    a, b = axes
    axis0 = vec(chain[:, 0], a)
    result = None
    best = 0.064
    weights = np.array([0.42, 1.0, 0.60, 0.15]) / np.maximum(
        before, [0.08, 0.08, 0.075, 0.08]
    )
    # Seek a reduction in acceleration first. Try again with a barrier on
    # velocity in case the unconstrained descent introduces a speed spike.
    for speed_gain in (0.0, 2.4, None):
        # A single-frame reversal in a nearly stationary clip can only
        # be corrected without lifting the 99th percentile by restricting
        # the update to the reversal itself.
        if speed_gain is None:
            mask = (rev > np.maximum(0.11, r0 * 1.1 + 0.03)).any(1)
            if result is not None or not mask.any():
                break
            amp = np.r_[0.0, mask.astype(float), 0.0]
            speed_gain = 0.0
        angles = np.zeros((len(chain), 2))
        limit = np.maximum(0.072, np.minimum(0.4 * acc, ac0))
        for step in range(62):
            x = _turn(chain, a, b, angles)
            if step in (2, 4, 8, 15, 26, 40, 61):
                sx, ax, rx = _dynamics(x)
                score = _score(sx, ax, rx)
                benefit = weights @ (before - score)
                if (
                    benefit > best
                    and np.all(score <= before + 1e-8)
                    and norm(rotvec(x @ tr(chain))).max() < 0.45
                ):
                    tmp = rates.copy()
                    tmp[:, base : base + 3] = sx
                    if np.percentile(tmp, 99) <= p99 + 1e-8:
                        best = benefit
                        result = x, tmp
            # Apply frame torques from the first and second differences
            # to each side of a bone, projected onto its rest axis.
            dt = rotvec(x[1:] @ tr(x[:-1]))
            d = np.diff(dt, axis=0)
            drive = unit(d) * np.maximum(0, norm(d) - limit)[..., None]
            impulse = (
                unit(dt)
                * (
                    0.14 * np.maximum(0, norm(dt) - 0.33)
                    + speed_gain * np.maximum(0, norm(dt) - 0.76 * s.max())
                )[..., None]
            )
            impulse[:-1] -= drive
            impulse[1:] += drive
            f = np.zeros((len(x), 3, 3))
            f[:-1] += impulse
            f[1:] -= impulse
            du = (f[:, 0] * axis0 - f[:, 1] * a).sum(-1)
            dv = (f[:, 1] * vec(x[:, 1], b) - f[:, 2] * b).sum(-1)
            angles += 0.0235 * amp[:, None] * (np.stack([du, dv], 1) - 0.055 * angles)
    return result


def settle_twist(local, raw, rig):
    """Limit new angular impulses on the two interior roll freedoms of each limb.

    The moving end frame and every joint location stay fixed. The raw prediction
    distinguishes a new reversal from a turn already present in the performance.
    """
    if len(local) < 4:
        return
    rates = None
    for j in BASES:
        ix = BODY73[j : j + 3]
        # Extra markers parented to a rotating bone would move with the twist.
        if any(np.count_nonzero(rig.parents == h) != 1 for h in ix[:2]):
            continue
        l = local[:, ix].astype(float)
        # Skip slow chains without computing rotation vectors.
        chord = np.sum((l[1:] - l[:-1]) ** 2, axis=(-1, -2))
        if chord.max() < 0.018:
            continue
        if rates is None:
            r = local[:, BODY73].astype(float)
            rates = norm(rotvec(r[1:] @ tr(r[:-1])))
        ref = raw[:, ix].astype(float)
        axes = unit(rig.body[j + 1 : j + 3].astype(float))
        cand = _fit(l, ref, axes, rates, j)
        if cand is not None:
            x, rates = cand
            local[:, ix] = x
