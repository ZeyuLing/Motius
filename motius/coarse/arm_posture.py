"""Transport preferred elbow flexion onto a previously solved rigid interaction.

Both stages solve choices that do not translate the prop. The first one
selects a clavicle direction to approximate the original bend. The second
one transports the old pole at the selected shoulder. Candidate selection
uses one gain for the entire performance to avoid visible switching.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial.transform import Rotation

from .interaction import errors
from .kinematics import (
    BASES,
    BENDS,
    BODY73,
    TIPS,
    fk,
    norm,
    shortest_arc,
    to_global,
    to_local,
    tr,
    unit,
    vec,
)
from .program import CORE, CORE_TRACKS, SLICES
from .repair import _move_tip
from .shaft_clearance import gaps
from .shaft_clearance import geometry as shaft
from .surface import geometry, touch


def _shoulder(g, x, body, j, target, preferred, blend):
    base = BASES[j]
    tip = TIPS[j]
    collar = base - 1
    r = norm(body[base])
    op = x[:, collar]
    before = x[:, base] - op
    reference = unit(before)
    diff = target - op
    axis = unit(diff)
    d = norm(diff)
    zero = d < 1.0e-7
    axis[zero] = reference[zero]
    cosine = (reference * axis).sum(-1).clip(-1, 1)
    plane = reference - axis * cosine[:, None]
    fallback = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis), axis=-1)])
    plane = unit(np.where(norm(plane)[:, None] < 1.0e-7, fallback, plane))
    a = norm(body[base + 1])
    b = norm(body[base + 2])
    hi = a + b - 1.0e-5
    lo = abs(a - b) + 1.0e-5

    # Each free angular adjustment has a unique direction in the nearest
    # plane apart from the pole singularity. Blend in angular coordinates.
    def bound(length):
        c = (r * r + d * d - length**2) / np.maximum(2.0 * d * r, 1.0e-10)
        return np.arccos(np.clip(c, -1.0, 1.0))

    phi = np.clip(np.arccos(cosine), bound(lo), bound(hi))
    desired = bound(np.clip(preferred, lo, hi))
    alpha = phi + blend * (desired - phi)
    next_axis = np.cos(alpha)[:, None] * axis + np.sin(alpha)[:, None] * plane
    next_axis[zero] = reference[zero]
    rot = shortest_arc(reference, next_axis)
    g[:, collar] = rot @ g[:, collar]
    new = op + vec(g[:, collar], body[base])
    x[:, base : tip + 1] += (new - x[:, base])[:, None]


def _candidate(source, canonical, pose, rig, amount, *, smooth=2.0, max_degrees=17.0):
    if not 0.0 < amount <= 1.0:
        raise ValueError("Invalid strength")
    live = pose.required[:, :2]
    if not live.any():
        return pose
    ref = canonical.positions(source.local.astype(float), source.root.astype(float))[
        :, BODY73
    ]
    before = to_global(pose.local.astype(float), rig.parents)
    body = rig.body.astype(float)
    old = canonical.body.astype(float)
    x = fk(before, rig.offsets.astype(float), pose.root, rig.parents)[:, BODY73]
    rotations = before[:, BODY73].copy()
    take = pose.local.copy()
    for j in range(2):
        if not live[:, j].any():
            continue
        a, b, t = BASES[j], BENDS[j], TIPS[j]
        collar = a - 1
        ratio = (norm(body[b]) + norm(body[t])) / (norm(old[b]) + norm(old[t]))
        wanted = norm(ref[:, t] - ref[:, a]) * ratio
        hand = x[:, t].copy()
        zero = x[:, a].copy()
        fall = np.maximum(0.0, 1.0 - distance_transform_edt(~live[:, j]) / 12.0)
        gain = 0.5 - 0.5 * np.cos(np.pi * fall)
        probe = rotations.copy()
        _shoulder(probe, x.copy(), body, j, hand, wanted, 1.0)
        arc = Rotation.from_matrix(
            probe[:, collar] @ tr(before[:, BODY73[collar]])
        ).as_rotvec()
        w = (
            arc
            * np.minimum(
                amount, np.deg2rad(max_degrees) / np.maximum(norm(arc), 1.0e-9)
            )[:, None]
        )
        if smooth > 0:
            w = gaussian_filter1d(w, smooth, axis=0, mode="nearest")
        w *= gain[:, None]
        # The smooth curve may pass outside the reach annulus. Project
        # this one collar only, leaving the wrist frame exactly as it was.
        rot = Rotation.from_rotvec(w).as_matrix()
        rotations[:, collar] = rot @ rotations[:, collar]
        change = x[:, collar] + vec(rotations[:, collar], body[a]) - zero
        x[:, a : t + 1] += change[:, None]
        _shoulder(rotations, x, body, j, hand, wanted, 0.0)
        edit = gain > 0.0
        _move_tip(rotations, x, body, j, hand, edit)
        q = to_local(rotations)
        for idx in (collar, a, b, t):
            take[edit, BODY73[idx]] = q[edit, idx]
    return replace(pose, local=take)


def _degrees(matrix):
    skew = matrix - tr(matrix)
    s = np.linalg.norm(skew, axis=(-2, -1)) / np.sqrt(2.0)
    return np.rad2deg(np.arctan2(s, np.trace(matrix, axis1=-2, axis2=-1) - 1.0))


def _flex(x):
    first = unit(x[:, BENDS] - x[:, BASES])
    end = unit(x[:, TIPS] - x[:, BENDS])
    return np.rad2deg(np.arccos((first * end).sum(-1).clip(-1.0, 1.0)))


def _metrics(src, pose, x, angles, held):
    q = pose.local[:, BODY73]
    body = _degrees(q @ tr(src.local[:, BODY73]))
    bend = np.abs(_flex(x[:, BODY73]) - angles)
    arc = _degrees(q[1:] @ tr(q[:-1]))
    jerk = norm(np.diff(x[:, BODY73], n=3, axis=0)) * 1000.0
    return np.array(
        [
            bend[held, :2].mean(),
            body.mean(),
            jerk.mean(),
            np.quantile(jerk, 0.99),
            np.max(arc),
            np.quantile(arc, 0.99),
        ]
    )


def preserve_flexion(source, curves, program, canonical, target, pose, offset):
    """Refine the arms of a feasible two-handed box or shaft interaction.

    Explicit pole and orientation tracks, unrecognized geometry, and other
    joint constraints take priority. Discard any candidate that moves
    another joint or worsens the motion metrics or collision checks.
    """
    # Compiling an oriented socket writes both wrist rotations into 39:51.
    # Their global frames are held fixed by the chain update and rechecked
    # against the marker geometry. Independent pose hints still take priority.
    wrist_start = SLICES["LhandAxis"].start
    wrist_end = SLICES["RhandAxis"].stop
    if (
        len(pose.local) < 4
        or pose.required[:, 2:].any()
        or pose.surface_hits
        or pose.grip_penetration > 0.001
        or set(program.tracks).difference(CORE_TRACKS)
        or np.any(curves[:, CORE:wrist_start])
        or np.any(curves[:, wrist_end:])
        or not program.bindings
    ):
        return pose
    if any(
        v.get("joint") not in ("Lhand", "Rhand")
        or v.get("space", "world") != "world"
        or not ("box" in v or "shaft_length" in v)
        for v in program.bindings
    ):
        return pose
    held = pose.required[:, :2].all(axis=1)
    if not held.any() or not np.array_equal(held, pose.required[:, :2].any(axis=1)):
        return pose
    if not np.array_equal(source.required, pose.required):
        return pose
    if np.array_equal(canonical.offsets, target.offsets):
        return pose
    for r in (canonical, target):
        if np.any(norm(r.body[np.r_[BASES[:2], BENDS[:2], TIPS[:2]]]) < 1.0e-7):
            return pose
    try:
        pose.check()
    except ValueError:
        return pose
    box = geometry(program, offset)
    tool = shaft(program, offset)
    if (box is None) == (tool is None):
        return pose
    original = canonical.positions(
        source.local.astype(float), source.root.astype(float)
    )
    angles = _flex(original[:, BODY73])
    old = target.positions(pose.local.astype(float), pose.root.astype(float))
    if np.min(old[..., 1]) < -0.001:
        return pose
    stable = np.ones(73, bool)
    stable[BODY73[np.r_[BASES[:2], BENDS[:2]]]] = False
    before = _metrics(source, pose, old, angles, held)
    best = pose
    score = before[0] + 2 * before[1]
    for amount in (0.17, 0.4, 0.7, 1.0):
        test = _candidate(source, canonical, pose, target, amount)
        y = target.positions(test.local.astype(float), test.root.astype(float))
        if not np.isfinite(y).all() or np.min(y[..., 1]) < -0.001:
            continue
        if norm(y[:, stable] - old[:, stable]).max() > 3.0e-6:
            continue
        values = _metrics(source, test, y, angles, held)
        value = values[0] + 2.0 * values[1]
        if value >= score or np.any(values > before + 1.0e-6):
            continue
        if box is not None:
            z = vec(tr(box.rotation)[:, None], y - box.center[:, None])
            if touch(z[:, target.parents[1:]], z[:, 1:], box.extent).any():
                continue
        elif np.any(gaps(y, tool) < -1.0e-5):
            continue
        test.residual = norm(y[:, BODY73[TIPS]] - test.goals)
        test.marker_error, test.angle_error = errors(test, target, curves, program)
        if np.any(test.residual[test.support] > 0.001):
            continue
        try:
            test.check()
        except ValueError:
            continue
        best = test
        score = value
    return best
