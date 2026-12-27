"""Damp floor-induced ankle impulses, keeping the stance and ankle centres fixed."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

from .continuity import matrix, orthogonalize, rotvec
from .kinematics import BODY73, TIPS, fk, norm, shortest_arc, to_global, tr, unit, vec


def above_plane(start, vector, clearance=0.002):
    axis = unit(vector)
    extent = np.maximum(norm(vector), 1e-8)
    y = np.maximum(axis[:, 1], (clearance - start[:, 1]) / extent).clip(-1.0, 1.0)
    out = axis.copy()
    horizontal = unit(axis[:, ::2])
    horizontal[norm(horizontal) < 0.5] = (0.0, 1.0)
    out[:, ::2] = horizontal * np.sqrt(np.maximum(0.0, 1.0 - y * y))[:, None]
    out[:, 1] = y
    return shortest_arc(axis, out)


def _speed(rot):
    return norm(rotvec(rot[1:] @ tr(rot[:-1])))


def _relax(rot, limit, active, strength=0.37):
    delta = rotvec(rot[1:] @ tr(rot[:-1]))
    step = strength * np.maximum(norm(delta) - limit, 0)[:, None] * unit(delta)
    correction = np.zeros((len(rot), 3))
    correction[:-1] += step
    correction[1:] -= step
    correction[~active] = 0
    return matrix(correction) @ rot


def _solve(parent, ankle, initial, raw, sole, stance):
    """Project a local angular relaxation back into the ground half-spaces.

    Only rotate joints with no authored orientation. Use the generated angular
    speed as a lower bound on the band in which no correction is requested.
    """
    parent = orthogonalize(parent)
    a0, t0 = orthogonalize(initial).transpose(1, 0, 2, 3)
    w0 = parent @ a0
    support = stance[:-1] & stance[1:]
    limits = np.maximum(_speed(raw) * 1.12 + 0.04, np.radians(15))
    impulse = (_speed(initial) > limits + 0.008).any(-1)
    drag = (_speed(w0) > 0.075) & support
    if not (drag | impulse).any():
        return initial
    changed = norm(rotvec(initial @ tr(raw))).sum(-1) > 0.02
    near = maximum_filter1d(changed | np.r_[drag, False], 11)
    active = near & maximum_filter1d(np.r_[drag | impulse, False], 15)
    if not active.any():
        return initial

    def score(local):
        w = parent @ local[:, 0]
        f = w @ local[:, 1]
        toe = ankle + vec(w, sole[0])
        end = toe + vec(f, sole[1])
        pos = np.stack((toe, end), axis=1)
        jerk = norm(np.diff(pos, n=3, axis=0))
        slip = norm(np.diff(pos, axis=0))[support]
        return np.array(
            [
                _speed(local).max(),
                _speed(w).max(),
                _speed(f).max(),
                slip.mean() if slip.size else 0.0,
                jerk.mean(),
                jerk.max(),
                max(0.0, 0.002 - pos[..., 1].min()),
            ]
        )

    original = score(initial)
    best = initial
    best_cost = original[0] + 0.30 * max(original[1:3]) + 40 * original[3]
    # Keep the ankle fixed. Relax only differences between consecutive rotations.
    for stick in (True, False):
        a, t = a0, t0
        for i in range(36 if stick else 16):
            if stick:
                w = _relax(parent @ a, np.where(support, 0.003, np.radians(18)), active)
                a = tr(parent) @ w
                t = _relax(t, np.where(support, 0.003, limits[:, 1]), active, 0.25)
            a = _relax(a, limits[:, 0], active)
            t = _relax(t, limits[:, 1], active)
            world = parent @ a
            pitch = above_plane(ankle, vec(world, sole[0]))
            a = tr(parent) @ pitch @ world
            toe = ankle + vec(pitch @ world, sole[0])
            foot = pitch @ world @ t
            curl = above_plane(toe, vec(foot, sole[1]))
            t = tr(pitch @ world) @ curl @ foot
            a[~active] = a0[~active]
            t[~active] = t0[~active]
            if i in (7, 15, 35):
                trial = np.stack((a, t), axis=1)
                trial[~active] = initial[~active]
                quality = score(trial)
                cost = quality[0] + 0.30 * max(quality[1:3]) + 40 * quality[3]
                # Never trade stance, clearance or temporal smoothness for
                # a lower local angular peak.
                if cost < best_cost - 1e-5 and np.all(quality <= original + 1e-7):
                    best = trial
                    best_cost = cost
    return best


def settle(local, raw, root, rig, curves, locked, support):
    if len(curves) < 4:
        return
    g = to_global(local[:, BODY73].astype(float))
    x = fk(g, rig.body, root)
    for j, offset in ((2, 51), (3, 57)):
        if locked[:, j].any() or curves[:, offset : offset + 6].any():
            continue
        foot = TIPS[j]
        idx = BODY73[foot]
        section = slice(idx, idx + 2)
        local[:, section] = _solve(
            g[:, foot - 1],
            x[:, foot],
            local[:, section].astype(float),
            raw[:, section].astype(float),
            rig.offsets[idx + 1 : idx + 3],
            support[:, j],
        )
