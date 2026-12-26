"""Choose the unspecified roll of a rigid shaft jointly with the arm geometry.

For each candidate roll, predict the reachable elbow circle and estimate the
neutral wrist cost. A two-handed grip has only one additional, constant phase.
No independent per-frame roll is permitted at the second hand.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .kinematics import axis_angle, norm, shortest_arc, tr, unit, vec
from .shaft import transport


def dot(x, y):
    return (x * y).sum(-1)


def reject(x, z):
    return x - dot(x, z)[..., None] * z


def plane_arm(s, e, w, hand, a, b, weight=0.37):
    line = w - s
    axis = unit(line)
    d = np.clip(norm(line), abs(a - b) + 0.0001, a + b - 0.0001)
    dist = (d * d + a * a - b * b) / (2 * d)
    height = np.sqrt(np.maximum(a * a - dist * dist, 0.0))
    base = s + dist[..., None] * axis
    hint = unit(reject(e - s, axis))
    # Maximise alignment with the palm and softly track the original elbow.
    z = hand[..., 2]
    pole = unit(weight * hint - reject(z, axis))
    return base, height, axis, pole, hint


def cost(s, e, h, a, b, o, offset, r):
    w = o[:, None] - vec(r, offset)
    center, rad, _, pole, hint = plane_arm(s[:, None], e[:, None], w, r, a, b)
    el = center + pole * rad[..., None]
    fore = unit(w - el)
    rel = vec(tr(r), fore)
    # Different costs for flexion and deviation. Protect elbow clearance
    # and favour the reference pose when equally ergonomic grips are possible.
    turn = 1.0 - rel[..., 2]
    dev = np.abs(rel[..., 1])
    return (
        turn * 1.15
        + 3.5 * np.maximum(0, turn - 0.24) ** 2
        + 0.6 * dev**2
        + 3.0 * np.maximum(0, dev - 0.48) ** 2
        + 0.21 * (1 - dot(pole, hint))
        + 0.036 * (3.0 - (r * h[:, None]).sum((-2, -1)))
        + np.maximum(0, norm(w - s[:, None]) - a - b + 0.006) ** 2 * 205
        + np.minimum(el[..., 1] - 0.02, 0.0) ** 2 * 160
    )


def roll_path(score, penalty=2.45):
    count = score[0].shape[-1]
    ix = np.arange(count)
    # Optimize the offset of the second grip once for the entire interval.
    delta = 0
    q = score[0]
    if len(score) == 2:
        value = np.empty(count)
        for shift in range(count):
            trial = q + np.roll(score[1], -shift, -1)
            mn = trial.min(-1)
            value[shift] = mn.mean() + 0.24 * mn.max()
        delta = int(value.argmin())
        q = q + np.roll(score[1], -delta, -1)
    step = 2 * np.pi / count
    costs = (
        penalty
        * (((ix[:, None] - ix[None, :] + count // 2) % count - count // 2) * step) ** 2
    )
    back = []
    opt = q[0]
    for frame in q[1:]:
        v = opt[:, None] + costs
        back.append(v.argmin(0))
        opt = frame + v.min(0)
    choice = [opt.argmin()]
    for f in reversed(back):
        choice.append(f[choice[-1]])
    angle = np.unwrap(np.array(choice[::-1]) * step)
    return gaussian_filter1d(angle, 0.88, mode="nearest"), [0.0, delta * step][
        : len(score)
    ]


def arm_roll(butt, tip, distances, reference, arms, offsets, axes, count=72):
    """Return a world object trajectory and one constant grip per arm.

    arms[T,H,3,3] contains world shoulder, elbow, wrist positions in that
    order. axes[H,3] contains each constant local direction of the handle.
    """
    axis = unit(tip - butt)
    base = transport(axis)
    arms = np.asarray(arms, float)
    if arms.shape != (len(axis), len(axes), 3, 3) or not np.isfinite(arms).all():
        raise ValueError("Expected arm joint positions [T,H,3,3]")
    scores = []
    neutral = []
    turns = axis_angle(2, np.arange(count) * 2 * np.pi / count)
    frames = base[:, None] @ turns
    for j, (distance, offset, d) in enumerate(
        zip(distances, offsets, axes, strict=True)
    ):
        s, e, w = np.moveaxis(arms[:, j], 1, 0)
        a, b = np.median(norm(e - s)), np.median(norm(w - e))
        if min(a, b) < 1.0e-4:
            raise ValueError("Incomplete arm")
        grip = shortest_arc(np.asarray(d), np.array([0.0, 0.0, 1.0]))
        scores.append(
            cost(
                s,
                e,
                reference[:, j],
                a,
                b,
                butt + axis * distance,
                offset,
                frames @ grip,
            )
        )
        neutral.append(grip)
    roll, phase = roll_path(scores)
    return base @ axis_angle(2, roll), axis_angle(2, np.array(phase)) @ np.stack(
        neutral
    )


def fit_elbows(g, bones, positions, bindings, floor=True, count=72):
    """Resolve elbow swivel and forearm pronation for fixed grip rotations.

    Only the arm's internal degrees of freedom change. The shoulder and
    wrist centres, wrist rotations and both arm lengths stay fixed.
    """
    from .continuity import feasible_pole

    for joint, base in (("Lhand", 13), ("Rhand", 9)):
        active = np.zeros(len(g), dtype=bool)
        for b in bindings:
            if b["joint"] == joint and "cylinder_radius" in b:
                active[b["start"] : b["end"] + 1] = True
        if not active.any():
            continue
        s = positions[:, base]
        u = vec(g[:, base], bones[base + 1])
        v = vec(g[:, base + 1], bones[base + 2])
        wrist = g[:, base + 2]
        axis = unit(u + v)
        h = dot(u, axis)
        center = s + axis * h[:, None]
        old = s + u
        radius = norm(old - center)
        basis = transport(axis)
        angles = 2 * np.pi * np.arange(count) / count
        poles = (
            basis[:, None, :, 0] * np.cos(angles)[None, :, None]
            + basis[:, None, :, 1] * np.sin(angles)[None, :, None]
        )
        elbow = center[:, None] + poles * radius[:, None, None]
        fore = unit((s + u + v)[:, None] - elbow)
        rel = vec(tr(wrist[:, None]), fore)
        swing = 1.0 - rel[..., 2]
        dev = np.abs(rel[..., 1])
        penalty = (
            1.4 * swing
            + 6.0 * np.maximum(0.0, swing - 0.24) ** 2
            + 0.9 * dev**2
            + 4.0 * np.maximum(0.0, dev - 0.45) ** 2
        )
        guide = 1.0 - dot(poles, unit(old - center)[:, None])
        score = np.where(active[:, None], penalty + 0.24 * guide, 2.0 * guide)
        if floor:
            score += np.maximum(0.0, 0.002 - elbow[..., 1]) ** 2 * 1000.0
        phase, _ = roll_path([score], 1.5)
        pole = (
            basis[..., 0] * np.cos(phase)[:, None]
            + basis[..., 1] * np.sin(phase)[:, None]
        )
        if floor:
            pole = feasible_pole(pole, axis, center, radius, old)
        direction = axis * h[:, None] + pole * radius[:, None]
        second = u + v - direction
        upper = shortest_arc(u, direction) @ g[:, base]
        # Transport the neutral wrist back along the forearm. This changes
        # its axial twist, and keeps the world grip transform invariant.
        hand_axis = vec(wrist, bones[base + 2])
        lower = shortest_arc(hand_axis, second) @ wrist
        g[active, base] = upper[active]
        g[active, base + 1] = lower[active]
