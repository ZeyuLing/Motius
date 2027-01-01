"""Lossy body intent and a translation-generating state, separate from rc1."""

from __future__ import annotations

import numpy as np

from .kinematics import (
    BODY73,
    EXTRA73,
    FPS,
    heading,
    indices,
    quat_matrix,
    six,
    to_global,
    tr,
    vec,
)
from .program import Program, observed, positions


def sketch(curves, stride=6, *, events=(), quantum=0.02, preserve_bursts=True):
    """Return sparse (clock, posture) tokens. No inferred world locks.

    Columns are average travel speed in the initial horizontal frame (x,z),
    pelvis height, relative yaw, five torso angles, four yaw-relative tips.
    Use the same clock policy for captured and authored motion. Only pass
    events specified by the user, never the complete list of spline knots.
    """
    c = np.asarray(curves, dtype=float)
    if (
        c.ndim != 2
        or len(c) == 0
        or c.shape[1] < 21
        or not np.isfinite(c).all()
        or not isinstance(stride, int)
        or stride < 1
        or not np.isfinite(quantum)
        or quantum < 0
    ):
        raise ValueError("Invalid coarse input or sampling policy")
    e = np.asarray(events)
    if e.ndim != 1 or (
        e.size and (e.dtype.kind not in "iu" or e.min() < 0 or e.max() >= len(c))
    ):
        raise ValueError("Expected explicit event frames")
    t = np.unique(np.r_[np.arange(0, len(c), stride), len(c) - 1, e.astype(int)])
    if preserve_bursts and len(c) > 1 and stride > 1:
        # Derive beats from the same coordinates on both sides of the domain gap.
        # Store bracketing poses, never a target velocity or hard position.
        from scipy.signal import find_peaks

        loc = vec(tr(heading(c[:, 3]))[:, None], positions(c) - c[:, None, :3])
        for pair in (loc[:, :2], loc[:, 2:]):
            speed = FPS * np.linalg.norm(np.diff(pair, axis=0), axis=-1).max(axis=1)
            spikes = find_peaks(speed, height=4.0, distance=4, prominence=1.0)[0]
            if speed.max() >= 4:
                spikes = np.union1d(spikes, [speed.argmax()])
            t = np.unique(np.r_[t, spikes, spikes + 1])
    y = c[t, 3]
    root = c[t, :3]
    delta = vec(tr(heading(y[0])), np.diff(root, axis=0))
    v = np.zeros((len(t), 2))
    v[1:] = delta[:, [0, 2]] * (FPS / np.diff(t))[:, None]
    tips = vec(tr(heading(y))[:, None], positions(c[t]) - root[:, None])
    x = np.column_stack([v, root[:, 1], y - y[0], c[t, 4:9], tips.reshape(len(t), 12)])
    if quantum:
        units = quantum * np.array([4, 4, 1] + [2] * 6 + [1] * 12)
        x = np.rint(np.round(x / units, decimals=8)) * units
    return t, x.astype(np.float32)


def encode(local, root, yaw0):
    """441-D target. yaw0 and the initial xz specify scene placement only."""
    root = np.asarray(root, dtype=float)
    n = len(root)
    if (
        not n
        or root.shape != (n, 3)
        or local.shape != (n, 73, 3, 3)
        or not np.isfinite(yaw0)
    ):
        raise ValueError("Invalid world motion")
    inv = tr(heading(yaw0))
    dx = vec(inv, np.diff(root, axis=0, prepend=root[:1])) * FPS
    body = inv @ to_global(local[:, BODY73])
    rotation = six(np.concatenate([body, local[:, EXTRA73]], axis=1))
    state = np.column_stack([dx[:, 0], dx[:, 2], root[:, 1], rotation.reshape(n, -1)])
    if not np.isfinite(state).all():
        raise ValueError("Non-finite pose")
    return state.astype(np.float32)


def decode(state, rig, *, yaw0=0.0, start_xz=(0.0, 0.0)):
    """Decode with no access to the dense source trajectory or source yaw."""
    s = np.asarray(state, dtype=float)
    if (
        s.ndim != 2
        or not len(s)
        or s.shape[1] != 441
        or not np.isfinite(s).all()
        or np.shape(start_xz) != (2,)
        or not np.isfinite(start_xz).all()
        or not np.isfinite(yaw0)
    ):
        raise ValueError("Invalid predicted state or initial pose")
    step = np.column_stack([s[:, 0], np.zeros(len(s)), s[:, 1]]) / FPS
    step[0] = 0
    root = vec(heading(yaw0), step.cumsum(0))
    root[:, [0, 2]] += start_xz
    root[:, 1] = s[:, 2]
    return rig.decode(s[:, 3:], np.full(len(s), yaw0)), root


def resolve(
    local, root, rig, *, interactions=(), floor=True, strict=True, root_limit=0.14
):
    """Apply only explicit scene interactions to a *generated* trajectory.

    The caller passes confirmed world bindings, not the writer's stance list.
    Every other target is derived from the generated pose itself. This adapter
    handles world bindings only, not actor-space edits or arc constraints.
    """
    from .project import project

    bindings = list(interactions)
    if any(b.get("space", "world") != "world" for b in bindings):
        raise ValueError("Expected world interactions")
    body = to_global(local[:, BODY73])
    # No author spline, arm axes, toe placement or pelvis path in this step.
    base = observed(body, root, rig.body)[:, :21]
    p = Program(len(root), np.arange(len(root)), base, bindings=bindings)
    return project(
        local,
        p.execute(),
        rig,
        p,
        auto_support=False,
        soft=0.0,
        floor=floor,
        strict=strict,
        root_limit=root_limit,
    )


def capture_pair(q, root, offsets, names, parents, **policy):
    """Build supervision from a raw packed clip *before* rc1 track fitting.

    Source q is local WXYZ. Use the existing train split and rejection list.
    A caption-only performance of another duration must not be passed as q.
    """
    idx = indices(list(names), np.asarray(parents))
    if q.shape != (len(root), len(names), 4) or not np.isfinite(q).all():
        raise ValueError("Invalid source clip")
    full = len(names) == 73
    if full and not np.array_equal(idx, BODY73):
        raise ValueError("Unexpected joint layout")
    local = quat_matrix(q)
    body = to_global(local[:, idx])
    curves = observed(body, np.asarray(root), np.asarray(offsets)[idx])
    yaw0 = float(curves[0, 3])
    if not full:
        padded = np.broadcast_to(np.eye(3), (len(root), 73, 3, 3)).copy()
        padded[:, BODY73] = local[:, idx]
        local = padded
    target = encode(local, root, yaw0)
    clock, tokens = sketch(curves, **policy)
    return target, clock, tokens, full
