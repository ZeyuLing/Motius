"""Infer the pose of a rigid carrier from sparse wrist centres and local power grips."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .adapt import fair
from .continuity import matrix, rotvec
from .interaction import marker, orientation, rotation_track
from .kinematics import norm, shortest_arc, tr, unit, vec


def fit_handle(
    p, observations, near, length, radius, begin, end, *, weight=0.85, spacing=True
):
    n = p.frames
    if len(p.bindings) != 2:
        raise ValueError("Expected one two-handed handle")
    a, b = p.bindings
    t = np.arange(n)
    rot = orientation(a["carrier"], t)
    grip = np.stack(
        [tr(rot[0]) @ orientation(v["orientation"], [0])[0] for v in (a, b)]
    )
    delta = vec(grip, np.array([marker(v) for v in (a, b)]))
    d = np.array([v["point"][2] for v in (a, b)])
    raw = observations[:, near] - observations[:, 1 - near]
    if spacing:
        de = delta[near] - delta[1 - near]
        planar = (de[:2] * de[:2]).sum()
        sep = np.sqrt(max(np.median(norm(raw)) ** 2 - planar, 0.0)) + de[2]
        # Keep both grasp intervals disjoint and off the head.
        d[near] = np.clip(
            d[1 - near] + sep, d[1 - near] + 0.155, length - radius - 0.035
        )
    # Wrist centres, not points on the handle.
    local = -delta.copy()
    local[:, 2] += d
    chord = vec(rot, unit(local[near] - local[1 - near]))
    dR = rotvec(shortest_arc(chord, unit(raw)))
    tilt = matrix(gaussian_filter1d(dR, 1.15, axis=0) * weight)
    r = tilt @ rot
    mid = local.mean(0)
    arm = np.array([0.0, 0.0, length]) - mid
    center = observations.mean(1)
    # Prefer the authored wrist centres. At impact the head must be tangent
    # to the plane. Share the correction between rotation and translation.
    hold = (t >= begin) & (t <= end)
    trial = center + vec(r, arm)
    anchor = trial[hold].mean(0)
    anchor[1] = radius
    # Retract the orientation on the sphere at contact. A raised handle
    # needs floor clearance at both ends.
    world = vec(r, arm)
    target = unit(anchor - center)
    adjust = rotvec(shortest_arc(unit(world), target))
    zeros = np.zeros_like(adjust)
    r = matrix(fair(zeros, 0.90 * adjust, hold, 17.0)) @ r
    goal = center + vec(r, arm)
    bottom = length * r[:, 1, 2] + 0.016
    if np.any(bottom[hold] > radius):
        raise ValueError("Handle would point into ground")
    bound = np.maximum(radius, bottom)
    ref = goal.copy()
    ref[hold] = anchor
    head = fair(goal, ref, hold, 32.0)
    active = hold.copy()
    for _ in range(6):
        bad = head[:, 1] < bound - 1.0e-7
        if not bad.any():
            break
        active |= bad
        ref[bad, 1] = bound[bad]
        head[:, 1] = fair(goal[:, 1:2], ref[:, 1:2], active, 15.0)[:, 0]
    head[:, 1] = np.maximum(head[:, 1], bound)
    stem = head - length * r[:, :, 2]
    path = np.c_[t, stem].tolist()
    carrier = rotation_track(t, r)
    updated = []
    for v, j, q in zip((a, b), d, grip, strict=True):
        updated.append(
            dict(
                v,
                track=path,
                head_radius=float(radius),
                shaft_length=float(length),
                point=[0.0, 0.0, float(j)],
                carrier=carrier,
                orientation=rotation_track(t, r @ q),
            )
        )
    return replace(p, bindings=updated), {
        "near": near,
        "grip": d.tolist(),
        "head": radius,
        "length": length,
        "a": begin,
        "b": end,
        "tip": head,
        "butt": stem,
    }
