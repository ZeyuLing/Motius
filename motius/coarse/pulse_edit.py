"""Local edits for a repeated, unbound wrist gesture on an authored timeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .program import CORE_TRACKS, Program, sample_track
from .pulse import _axis, meter_turns


@dataclass(frozen=True)
class PulseEdit:
    program: Program
    turns: np.ndarray
    wrist: str
    axis: int
    offset: int


def _resample_turns(track, turns, new, reverse):
    # Interpolate among poses at equal stroke phase in each direction.
    # Retain the evolution of a flourish instead of repeating one pose.
    v = sample_track(track, turns)
    keys = np.zeros((len(new), 4))
    keys[:, 0] = new
    for side in (0, 1):
        t = turns[side::2]
        z = slice(side ^ int(reverse), None, 2)
        for j in range(3):
            keys[z, j + 1] = np.interp(new[z], t, v[side::2, j])
    return np.vstack(
        [track[track[:, 0] < turns[0]], keys, track[track[:, 0] > turns[-1]]]
    )


def _outside(track, t, axis, end, duration, extent):
    """Separate the anticipation and release from full counted strokes."""
    stop = int(t[-1] if end else t[0])
    sign = 1 if end else -1
    neighbor = t[-2] if end else t[1]
    delta = abs(stop - neighbor)
    reach = min((duration - 1 - stop if end else stop), max(10, (3 * delta + 1) // 2))
    if not reach:
        return track
    axis_col = axis + 1
    values = sample_track(track, [stop, neighbor])[:, axis]
    toward = np.sign(values[1] - values[0])
    context = min(duration - 1 - stop if end else stop, max(120, reach * 4))
    times = stop + sign * np.arange(context + 1)
    wrist = sample_track(track, times)
    outside = (wrist[:, axis] - values[0]) * toward
    d = outside[: reach + 1]
    lower = min(0.235, 0.34 * extent)
    upper = min(0.26, 0.42 * extent)
    # Look for an actual opposing stroke, not merely a large approach.
    # If the gesture already starts and ends distinctly, leave it alone.
    gate = min(0.20, 0.30 * extent)
    u = int(d.argmax())
    reversal = d[u] - outside[u : max(3 * reach, u + 1)].min()
    if outside.max() >= gate and (
        u >= reach or reversal < 0.78 * gate or d[u] <= upper + 0.05
    ):
        return track
    if outside.max() < gate:
        # If the start or end is indistinct, add a preparation or release.
        u = int(np.argmax(d)) if d.max() > 0.10 else min(delta, reach)
        u = max(min(5, reach), u)
        if d.max() < 0.0:
            return track
        new = lower
    else:
        u = int(np.argmax(d))
        new = upper
    # Preserve deliberate long preparations. Only an empty extension
    # at a free clip boundary can introduce a whole new relaxed pose.
    budget = min(0.105, 0.18 * extent)
    if abs(new - d[u]) > budget and times[u] not in (0, duration - 1):
        return track
    v = times[u]
    out = track.copy()
    # Keep the end pose on all unrelated channels. A key at the apex of
    # the exterior curve is preferable to several adjacent correction keys.
    if v not in out[:, 0]:
        row = np.r_[v, wrist[u]]
        out = np.insert(out, np.searchsorted(out[:, 0], v), row, axis=0)
    k = np.where(out[:, 0] == v)[0][0]
    out[k, axis_col] = values[0] + new * toward
    distance = (out[:, 0] - stop) * sign
    active = (distance > 0) & (distance <= reach)
    move = (out[active, axis_col] - values[0]) * toward
    out[active, axis_col] = values[0] + toward * np.minimum(move, upper)
    return out


def _clock(program, turns):
    old = np.asarray(turns)
    if (
        old.ndim != 1
        or old.dtype.kind not in "iu"
        or len(old) < 4
        or np.any(old >= program.frames)
        or np.any(old < 0)
        or np.any(np.diff(old.astype(np.int64)) < 3)
    ):
        raise ValueError("Expected at least four separated turns")
    t = old.astype(int)
    return t


def phrase(program, turns, *, count=None, first=None, extend=False):
    """Edit one series of large alternating gestures while preserving its duration.

    Supply the original reversal frames, including the pose before stroke
    one. The optional count measures one-way strokes. Set first to +1 or
    -1 for the sign of the first stroke along the detected hand axis.
    Only extend=True may add time outside a free phrase. In that case add
    the returned offset when referencing events on the original clock.
    """
    t = _clock(program, turns)
    if count is None:
        count = len(t) - 1
    if (
        type(count) is not int
        or count < 3
        or 3 * count > t[-1] - t[0]
        or (first is not None and (type(first) is not int or first not in (-1, 1)))
        or type(extend) is not bool
    ):
        raise ValueError("Invalid pulse count, direction or extension")
    if program.bindings or set(program.tracks) != set(CORE_TRACKS):
        raise ValueError(
            "Expected unbound core tracks before adding arm or orientation layers"
        )
    active = _axis(program, t)
    if active is None:
        raise ValueError("No alternating wrist displacement")
    _, joint, axis = active
    keys = np.asarray(program.tracks[joint], float).copy()
    value = sample_track(keys, t)[:, axis]
    extent = float(np.median(abs(np.diff(value))))
    reverse = first is not None and first != np.sign(value[1] - value[0])
    if reverse or count != len(t) - 1:
        tt = np.rint(np.linspace(t[0], t[-1], count + 1)).astype(int)
        keys = _resample_turns(keys, t, tt, reverse)
    else:
        tt = t.copy()
    # Author the padding once on the original clock. Editing count or
    # direction later cannot silently move events on unrelated tracks.
    pad = min(10, max(7, round(np.median(np.diff(t)))))
    left = int(max(0, pad - tt[0])) if extend else 0
    right = int(max(0, tt[-1] + pad + 1 - program.frames)) if extend else 0
    n = program.frames + left + right
    tracks = {k: np.asarray(v, float).copy() for k, v in program.tracks.items()}
    tracks[joint] = keys
    for track in tracks.values():
        track[:, 0] += left
    tt += left
    events = sorted({int(f) + left for f in program.events}.union(tt.tolist()))
    from .arcs import clock

    arcs = clock(program.arcs, lambda i: i + left)
    partial = meter_turns(
        Program.independent(n, tracks, events=events, chart=program.chart, arcs=arcs),
        tt,
    )
    tracks = dict(partial.tracks)
    for last in [False, True]:
        tracks[joint] = _outside(tracks[joint], tt, axis, last, n, extent)
    if tracks[joint] is partial.tracks[joint]:
        return PulseEdit(partial, tt, joint, int(axis), left)
    new = Program.independent(n, tracks, events=events, chart=program.chart, arcs=arcs)
    p = meter_turns(new, tt)
    return PulseEdit(p, tt, joint, int(axis), left)


def compile_phrase(data, cue, *, count=None, first=None, extend=False, palms="plant"):
    """Compile an author's pulse and optionally edit the stroke count.

    Use the two passes before a layer lock or object attachment. The count
    describes one-way strokes, including an initial upswing if first=1 on
    the Y axis. Neither the axis nor a semantic action label enters the flow.
    """
    from .api import compile_program
    from .events import elapsed
    from .keyframes import decode

    if (
        not isinstance(cue, dict)
        or set(cue) != {"pulse"}
        or not isinstance(cue["pulse"], dict)
    ):
        raise ValueError("Expected a single pulse cue")
    body, t = elapsed(data, cue["pulse"], meter=True)
    program = compile_program(decode(body), palms=palms)
    return phrase(
        program, t[cue["pulse"]["rows"]], count=count, first=first, extend=extend
    )


def _dot(a, b):
    return (a * b).sum(-1)


def _arc_box(v, goal, u):
    """Limits of one coordinate at constant elbow angle and bounded error.

    The upper arm and forearm can rotate together. End positions at the
    current distance from the shoulder and no farther from the requested
    wrist form a spherical cap around the goal ray.
    """
    from .kinematics import norm, unit

    w = unit(goal)
    d = norm(v)
    c = _dot(u, w)
    z = _dot(v, w)
    spread = norm(u - c[:, None] * w) * norm(v - z[:, None] * w)
    lo = np.where(-c * d >= z, -d, c * z - spread)
    hi = np.where(c * d >= z, d, c * z + spread)
    x = _dot(v, u)
    return np.clip(lo - x, -0.020, 0), np.clip(hi - x, 0, 0.020)


def _arc_point(v, goal, u, delta):
    """Closest allowed azimuth on the circle at the new axial coordinate."""
    from .kinematics import norm, unit

    x = _dot(v, u)
    new = x + delta
    radial = np.sqrt(np.maximum(0, norm(v) ** 2 - new**2))
    base = unit(v - x[:, None] * u)
    desired = _dot(goal, u)
    toward = goal - desired[:, None] * u
    tangent = unit(toward)
    cos = (_dot(v, goal) - new * desired) / np.maximum(radial * norm(toward), 1.0e-14)
    cos = np.where(norm(toward) < 1.0e-9, -1.0, np.clip(cos, -1, 1))
    cross = np.cross(u, tangent)
    sign = np.where(_dot(cross, base) < 0, -1, 1)
    boundary = (
        cos[:, None] * tangent + (sign * np.sqrt(1.0 - cos * cos))[:, None] * cross
    )
    valid = (norm(base) > 0.9) & (_dot(base, tangent) >= cos)
    best = np.where(valid[:, None], base, boundary)
    fallback = unit(np.cross(u, np.eye(3)[np.argmin(abs(u), axis=-1)]))
    best = np.where((norm(best) < 0.5)[:, None], fallback, best)
    return new[:, None] * u + radial[:, None] * best


def _motion_limits(t, sense, vector, room, locked, box=None):
    """Smooth a small turn correction. Only move towards the requested point."""
    from scipy import sparse

    from .handheld import _bounded

    n = len(vector)
    eye = sparse.eye(n, format="csr")
    a = np.repeat(t, 2)
    b = a + np.tile([-1, 1], len(t))
    valid = (b >= 0) & (b < n)
    rows = (
        (eye[a[valid]] - eye[b[valid]])
        .multiply(np.repeat(sense, 2)[valid, None])
        .tocsr()
    )
    gaps = rows @ vector
    failed = gaps <= 1e-5
    if not failed.any():
        return None
    use = np.zeros(n, bool)
    for frame in np.unique(a[valid][failed]):
        use[max(0, frame - 4) : frame + 5] = True
    limits = np.where(use & ~locked, np.clip(room, -0.020, 0.020), 0.0)
    d1 = eye[1:] - eye[:-1]
    d2 = d1[1:] - d1[:-1]
    h = eye + 3 * (d1.T @ d1) + 4 * (d2.T @ d2)
    margin = np.where(failed, 0.004, np.minimum(0.004, 0.6 * gaps))
    if box is None:
        lower, upper = np.minimum(limits, 0.0), np.maximum(limits, 0.0)
    else:
        lower, upper = [np.where(use & ~locked, x, 0.0) for x in box]
        available = gaps + rows.maximum(0) @ upper + rows.minimum(0) @ lower
        if min(available[failed]) <= 5.0e-5:
            raise ValueError("No reachable turn within the existing wrist error")
        margin = np.minimum(margin, 0.65 * available)
    return _bounded(h, np.zeros(n), rows, margin - gaps, lower, upper)


def confirm(edit, result, rig):
    """Check signed reversals in final FK. Repair only a small, feasible miss.

    Call on an unbound result before attaching props or locking arm layers.
    The sparse solve changes no clock, root, digit rotations or wrist world
    orientation. An infeasible correction raises instead of moving a hold.
    This is a local timing test, not a detector of extra strokes.
    """
    from dataclasses import replace

    from .kinematics import (
        BASES,
        BENDS,
        BODY73,
        TIPS,
        angles,
        heading,
        norm,
        shortest_arc,
        to_global,
    )
    from .project import _two_bone

    q, r = result.local, result.root
    p = edit.program
    t = _clock(p, edit.turns)
    if (
        len(q) != p.frames
        or p.bindings
        or set(p.tracks) != set(CORE_TRACKS)
        or result.marker_error is not None
        or result.angle_error is not None
    ):
        raise ValueError("Expected a matching unbound gesture before attaching props")
    result.check()
    eff = ("Lhand", "Rhand").index(edit.wrist)
    arm = BODY73[[BASES[eff], BENDS[eff], TIPS[eff]]]
    j = arm[-1]
    if (
        type(edit.axis) is bool
        or not isinstance(edit.axis, (int, np.integer))
        or edit.axis not in (0, 1, 2)
        or not np.all(np.isfinite(q))
        or not np.all(np.isfinite(r))
    ):
        raise ValueError("Invalid arm result")
    changes = np.diff(sample_track(p.tracks[edit.wrist], t)[:, edit.axis])
    sense = np.sign(np.r_[-changes[0], changes])
    if not np.all(sense[1:] * sense[:-1] < 0):
        raise ValueError("Expected alternating turns")
    u = heading(angles(q[:, 0].astype(float))[0])[:, :, edit.axis]
    xyz = rig.positions(q, r)
    a = ((xyz[:, j] - r) * u).sum(-1)
    room = ((result.goals[:, eff] - xyz[:, j]) * u).sum(-1)
    locked = result.required[:, eff] | result.support[:, eff]
    shoulder = xyz[:, arm[0]].astype(float)
    v = xyz[:, j] - shoulder
    goal = result.goals[:, eff] - shoulder
    try:
        delta = _motion_limits(t, sense, a, room, locked)
        if delta is None:
            return result
        lengths = norm(rig.offsets[arm[1:]])
        distance = norm(v + delta[:, None] * u)
        swing = np.any(
            (abs(delta) > 1.0e-7)
            & (
                (distance > lengths.sum() - 0.00001)
                | (distance < abs(lengths[0] - lengths[1]) + 0.00001)
            )
        )
    except ValueError:
        swing = True
    if swing:
        delta = _motion_limits(t, sense, a, room, locked, _arc_box(v, goal, u))

    idx = np.flatnonzero(abs(delta) > 1e-7)
    g = to_global(q[idx], rig.parents)
    if swing:
        new_v = _arc_point(v[idx], goal[idx], u[idx], delta[idx])
        if np.max(norm(new_v - v[idx])) > 0.020:
            raise ValueError("Large arm swing required for timing")
        target = shoulder[idx] + new_v
        rot = shortest_arc(v[idx], new_v)
        g[:, arm[:2]] = rot[:, None] @ g[:, arm[:2]]
    else:
        body = g[:, BODY73].copy()
        target = xyz[idx, j] + delta[idx, None] * u[idx]
        _two_bone(
            body,
            xyz[idx][:, BODY73],
            rig.body,
            eff,
            target,
            np.zeros_like(target),
            np.zeros((len(idx), 1)),
            False,
            False,
        )
        g[:, arm[:2]] = body[:, [BASES[eff], BENDS[eff]]]
    new = q.copy()
    # Transposition amplifies float32 orthogonality drift down a long spine.
    # Solve the local rotations against the actual accumulated FK parents.
    new[np.ix_(idx, arm)] = np.linalg.solve(
        g[:, np.asarray(rig.parents)[arm]], g[:, arm]
    )
    end = rig.positions(new, r)
    actual = ((end[:, j] - r) * u).sum(-1)
    if np.max(norm(end[idx, j] - target)) > 2.0e-6 or any(
        np.any(
            (actual[t] - actual[np.clip(t + i, 0, len(q) - 1)]) * sense <= 0.0,
            where=(t + i >= 0) & (t + i < len(q)),
        )
        for i in [-1, 1]
    ):
        raise ValueError("Turn outside the reachable workspace")
    if np.max(norm(new[idx] - q[idx])) > 0.22 or np.any(
        end[idx, :, 1] < np.minimum(xyz[idx, :, 1], 0.0) - 1.0e-6
    ):
        raise ValueError("Unsafe arm correction")
    residual = norm(end[:, BODY73[TIPS]] - result.goals)
    if not np.isfinite(residual).all() or np.any(residual > result.residual + 2.0e-6):
        raise ValueError("Turn conflicts with wrist target")
    return replace(result, local=new, residual=residual).check()
