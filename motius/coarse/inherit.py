"""Carry an upper-body performance through the optional tracks of the same program.

The input to the second pass remains one ordinary skeletal program.
The source is a realized take on the same timeline, with its own heading.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np

from .kinematics import (
    BODY73,
    Rig,
    angles,
    from_six,
    heading,
    norm,
    six,
    to_global,
    tr,
    trunk,
    vec,
)
from .program import CORE, POLES, SLICES, WIDTH, Program, interpolate
from .project import project
from .upper import lock_lower

TRACKS = ("Lelbow", "Relbow", "headAxis", "LhandAxis", "RhandAxis")


def _pose_error(target, guess, distance, angle):
    pos = norm((guess[:, :6] - target[:, :6]).reshape(-1, 2, 3)).max(axis=1)
    a = from_six(target[:, 6:].reshape(-1, 3, 6))
    b = from_six(guess[:, 6:].reshape(-1, 3, 6))
    # Using atan2 near identity distinguishes small and large half turns.
    r = tr(a) @ b
    v = norm((r - tr(r))[..., [2, 0, 1], [1, 2, 0]]) * 0.5
    rot = np.arctan2(v, (r.trace(axis1=-2, axis2=-1) - 1) * 0.5)
    # A fallback frame can coincide with the target when two interpolated
    # axes become collinear. Keep a knot even in that case.
    pair = guess[:, 6:].reshape(-1, 3, 2, 3)
    degenerate = norm(np.cross(pair[:, :, 0], pair[:, :, 1])).min(axis=1) < 1.0e-5
    return np.where(
        degenerate,
        np.inf,
        np.maximum(pos / distance, rot.max(axis=1) / np.deg2rad(angle)),
    )


def select_detail(values, events=(), *, distance=0.015, angle=7.5):
    """Greedy PCHIP key selection with direct error checks on the execution grid."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 24 or not len(v) or not np.isfinite(v).all():
        raise ValueError("Expected two elbows and three orientation tracks")
    pair = v[:, 6:].reshape(-1, 3, 2, 3)
    if (norm(np.cross(pair[:, :, 0], pair[:, :, 1])) < 1.0e-5).any():
        raise ValueError("Each head and wrist orientation needs two independent axes")
    if not (0 < distance < np.inf and 0 < angle <= 180):
        raise ValueError("Invalid fit tolerance")
    events = tuple(events)
    for t in events:
        if (
            isinstance(t, (bool, np.bool_))
            or not isinstance(t, (int, np.integer))
            or not 0 <= t < len(v)
        ):
            raise ValueError("Event outside the performance")
    time = np.arange(len(v))
    chosen = np.zeros(len(v), dtype=bool)
    chosen[[0, -1, *events]] = True
    while True:
        ids = time[chosen]
        err = _pose_error(v, interpolate(ids, v[ids], time), distance, angle)
        err[chosen] = 0
        missed = np.flatnonzero(err > 1.0)
        if not len(missed):
            return ids
        # One maximum per failed interval. Each iteration adds at least one key.
        segment = np.searchsorted(ids, missed)
        order = np.lexsort((-err[missed], segment))
        first = np.r_[True, np.diff(segment[order]) != 0]
        chosen[missed[order[first]]] = True


def upper_values(source_local, source_heading, rig: Rig, displacement):
    """Two elbow positions and head and wrist frames in the new heading chart."""
    q = np.asarray(source_local, dtype=np.float64)
    yaw = np.asarray(source_heading, dtype=np.float64)
    shift = np.asarray(displacement, dtype=np.float64)
    if (
        q.ndim != 4
        or q.shape[1:] != (73, 3, 3)
        or len(q) < 1
        or yaw.shape != (len(q),)
        or shift.shape != (len(q), 3)
        or not all(np.isfinite(x).all() for x in (q, yaw, shift))
    ):
        raise ValueError("Inconsistent time or invalid source rotations")
    world = to_global(q[:, BODY73])
    local = tr(heading(yaw))[:, None]
    x = rig.positions(q, np.zeros_like(shift))
    elbows = vec(local, x[:, BODY73[[14, 10]]]) + shift[:, None]
    facing = six(local @ world[:, [7, 15, 11]])
    return np.column_stack((elbows.reshape(len(q), 6), facing.reshape(len(q), 18)))


def add_upper(
    edited: Program,
    source,
    source_local,
    rig: Rig,
    *,
    distance=0.015,
    angle=7.5,
    dense=False,
):
    """Decorate a path or gait edit on an unchanged clock.

    The same displacement of both wrist tracks defines the change of origin.
    Existing upper details belong to the caller and take priority. Bindings,
    event times, lower tracks, and the mandatory part of the program stay fixed.
    """
    a = np.asarray(source, dtype=np.float64)
    b = edited.execute()
    if a.shape != b.shape or not np.isfinite(a).all():
        raise ValueError("Expected executed source curves on the same timeline")
    delta = (b[:, 9:15] - a[:, 9:15]).reshape(-1, 2, 3)
    if not np.allclose(delta[:, 0], delta[:, 1], atol=2e-5, rtol=0):
        raise ValueError("A new arm gesture needs its own elbow and wrist cues")
    v = upper_values(source_local, a[:, 3], rig, delta.mean(axis=1))
    t = (
        np.arange(len(b))
        if dense
        else select_detail(v, edited.events, distance=distance, angle=angle)
    )
    out = deepcopy(edited)
    if out.values.shape[1] == CORE:
        out.values = np.pad(out.values, ((0, 0), (0, WIDTH - CORE)))
    # A pole already gives an independent choice of elbow direction.
    for name, part in zip(TRACKS, np.split(v, (3, 6, 12, 18), axis=1), strict=True):
        if name in out.tracks or out.values[:, SLICES[name]].any():
            continue
        if name.endswith("elbow") and name[0] + "pole" in out.tracks:
            continue
        out.tracks[name] = np.column_stack((t, part[t])).tolist()
    return replace(out)


def replace_gait(performance: Program, gait: Program, rig: Rig, *, events=()):
    """Use the gait's root, yaw, pelvis and legs on a common, executed clock.

    The arms and chest are expressed in the new heading frame. Correct the
    wrist and elbow positions for the off-centre base of the first spine bone.
    Bake the composite at 30 Hz to preserve non-linear shifts and support
    exactly. The two original programs remain independently editable.
    """
    if gait.frames != performance.frames:
        raise ValueError("Retime the gait onto the performance clock first")
    if performance.bindings or any(
        b["joint"] not in ("Lfoot", "Rfoot") for b in gait.bindings
    ):
        raise ValueError(
            "Resolve conflicting source or hand bindings before replacing a gait"
        )
    x = performance.execute()
    y = gait.execute()
    n = len(x)
    y[:, [4, 5, 7]] = x[:, [4, 5, 7]]

    def pelvis(c):
        return trunk(np.zeros(n), c[:, 6], c[:, 8])

    delta = (pelvis(y) - pelvis(x)) @ rig.body[1]
    y[:, 9:15] = x[:, 9:15] + np.tile(delta, (1, 2))
    for i in (21, 24):
        src = x[:, i : i + 3]
        y[:, i : i + 3] = np.where(src.any(-1, keepdims=True), src + delta, 0)
    y[:, 33:51] = x[:, 33:51]
    # A zero is a missing observation, not a point at the root.
    axes = {
        k: deepcopy(performance.tracks[k]) for k in POLES if k in performance.tracks
    }
    from .arcs import combine

    cuts = sorted({*performance.events, *gait.events, *events})
    width = WIDTH if y[:, CORE:].any() else CORE
    return Program(
        n,
        np.arange(n),
        y[:, :width],
        bindings=deepcopy(gait.bindings),
        events=cuts,
        chart=gait.chart,
        tracks=axes,
        arcs=combine(performance.arcs, gait.arcs),
    )


def carry_pose(source, walk, *, share=0.0):
    """Keep the performance above the first spine joint.

    A zero share leaves every leg rotation and the pelvis intact. A positive
    share admits part of the source's pelvic tilt for difficult poses. Re-solve
    stance for nonzero shares because the two hip origins may have moved.
    """
    src = np.asarray(source, dtype=np.float64)
    low = np.asarray(walk, dtype=np.float64)
    if (
        src.shape != low.shape
        or src.ndim != 4
        or src.shape[1:] != (73, 3, 3)
        or not len(src)
        or not np.isfinite(src).all()
        or not np.isfinite(low).all()
        or not 0 <= share <= 1
    ):
        raise ValueError("Expected two finite 73-joint layers and a fraction")
    u = src.copy()
    w = low.copy()
    yaw, pitch, roll = angles(src[:, 0])
    target, tilt, lean = angles(low[:, 0])
    u[:, 0] = heading(target - yaw) @ src[:, 0]
    if share:

        def principal(x):
            return np.arctan2(np.sin(x), np.cos(x))

        # Halfway splits the pitch and roll discrepancy equally between the
        # pelvis and the first spine joint. Keep the gait heading unchanged.
        w[:, 0] = trunk(
            target, tilt + share * principal(pitch - tilt), lean + share * (roll - lean)
        )
        fix = tr(w[:, 0]) @ low[:, 0]
        w[:, [63, 68]] = fix[:, None] @ low[:, [63, 68]]
    return lock_lower(w, u)


def lock_performance(source_local, gait_local, edited: Program, rig: Rig, *, share=0.5):
    """Combine already resolved 73-joint takes and strictly re-solve stance.

    Use this only when copying the source performance is the requested edit.
    Hand goals and an immutable performance can be contradictory. Resolve
    those with a free arm or edit the scene explicitly first.
    """
    if any(b["joint"] in ("Lhand", "Rhand") for b in edited.bindings):
        raise ValueError("Cannot lock a complete upper layer with bound hands")
    q = carry_pose(source_local, gait_local, share=share)
    return project(q, edited.execute(), rig, edited, frozen_upper=True, strict=True)
