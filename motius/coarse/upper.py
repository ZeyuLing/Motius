"""Upper-body edits on an immutable walk, with wrist priority and soft elbow cues."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d

from .continuity import orthogonalize, rotvec
from .kinematics import (
    BASES,
    BENDS,
    BODY73,
    TIPS,
    Rig,
    fk,
    heading,
    norm,
    shortest_arc,
    to_global,
    to_local,
    tr,
    unit,
    vec,
)
from .program import WIDTH, positions


def lock_lower(source, upper):
    """Preserve pelvis and legs, including every toe, with the edited global spine."""
    if (
        source.shape != upper.shape
        or source.shape[1:] != (73, 3, 3)
        or not np.issubdtype(source.dtype, np.floating)
        or not np.isfinite(source).all()
        or not np.isfinite(upper).all()
    ):
        raise ValueError("Expected two Vicon73 layers on the same clock")
    out = source.copy()
    out[:, 1:63] = upper[:, 1:63]
    out[:, 1] = tr(source[:, 0]) @ upper[:, 0] @ upper[:, 1]
    return out


def _chain(
    start, wrist, q, e, z, r, h, u, margin=0.20, p=0.96, smooth=15.0, iterations=8
):
    """Linearize length constraints, one banded KKT solve per iteration.

    The unknowns at each frame are the shoulder and elbow positions.
    Penalize displacement from the predicted shoulder, distance to the
    authored elbow and acceleration of the corrections. The hand is fixed. Temporary
    constraint relaxation keeps near-straight chains well conditioned.
    """
    n = len(start)
    order = 9
    # [shoulder,elbow,three multipliers], interleaved per time.
    width = 2 * order
    ab = np.zeros((2 * width + 1, n * order))

    def put(i, j, val):
        ab[width + i - j, j] = val

    t = np.arange(n) * order
    k = t[:, None] + np.arange(6)
    init = np.column_stack((q, e))
    target = np.column_stack((q, e * (1 - p) + p * z))
    weights = np.repeat([margin, 1.0], 3)
    sigma = smooth
    put(k, k, weights)
    for i, a in enumerate([1, -2, 1]):
        for j, b in enumerate([1, -2, 1]):
            if n > 2:
                ab[width + (i - j) * order, k[j : n - 2 + j]] += a * b * sigma
    mul = t[:, None] + np.arange(6, 9)
    put(mul, mul, -2e-6)
    rhs = np.zeros((n, 9))
    rhs[:, :6] = target * weights
    # Smooth the proposed motion in quiet passages. In fast passages,
    # retain the acceleration and smooth only the user-requested change.
    second = np.diff(init, n=2, axis=0)
    energy = np.linalg.norm(second, axis=1)
    activity = energy**2 / (energy**2 + 0.016**2)
    activity = gaussian_filter1d(activity, 3.0, mode="nearest") if n > 2 else activity
    accel = second * activity[:, None] * sigma
    if n >= 3:
        for i, sign in enumerate([1, -2, 1]):
            rhs[i : i + n - 2, :6] += sign * accel
    at = init.copy()
    for it in range(iterations):
        Q, E = at[:, :3], at[:, 3:]
        c = unit(Q - start)
        d = unit(E - Q)
        f = unit(E - wrist)
        put(mul[:, 0:1], k[:, :3], c)
        put(mul[:, 1:2], k[:, :3], -d)
        put(mul[:, 1:2], k[:, 3:], d)
        put(mul[:, 2:3], k[:, 3:], f)
        put(k[:, :3], mul[:, 0:1], c)
        put(k[:, :3], mul[:, 1:2], -d)
        put(k[:, 3:], mul[:, 1:2], d)
        put(k[:, 3:], mul[:, 2:3], f)
        rhs[:, 6] = r + (start * c).sum(1)
        rhs[:, 7] = h
        rhs[:, 8] = u + (wrist * f).sum(1)
        solution = solve_banded(
            (width, width), ab, rhs.ravel(), check_finite=False
        ).reshape(n, 9)
        step = solution[:, :6] - at
        maxstep = np.maximum(norm(step[:, :3]), norm(step[:, 3:]))
        rate = np.minimum(0.78, 0.035 / np.maximum(maxstep, 1e-6))
        at += rate[:, None] * step
    return at[:, :3], at[:, 3:]


@dataclass
class UpperEdit:
    local: np.ndarray
    wrist_error: np.ndarray
    elbow_error: np.ndarray
    outside: np.ndarray
    collar_deg: np.ndarray


def _side(v, direction, prior):
    def orthogonal(x):
        return x - (x * direction).sum(-1, keepdims=True) * direction

    side = orthogonal(v)
    alternative = orthogonal(prior)
    fallback = np.cross(direction, np.eye(3)[np.argmin(abs(direction), -1)])
    selected = np.where((norm(side) < 1e-7)[:, None], alternative, side)
    return unit(np.where((norm(selected) < 1e-7)[:, None], fallback, selected))


def _close(anchors, wrist, proposed, bend, old, old_elbow, lengths):
    """Retract both intermediate points to the arm's exact reach spheres."""
    a, b, c = lengths
    delta = wrist - anchors
    d = norm(delta)
    first = unit(old - anchors)
    axis = np.where((d < 1e-8)[:, None], first, unit(delta))
    # The segment from the shoulder to the hand must itself be reachable.
    ray = unit(proposed - anchors)
    ray = np.where((norm(ray) < 1e-5)[:, None], first, ray)
    span = np.maximum(2 * d * a, 1e-12)
    low = np.clip((d * d + a * a - (b + c) ** 2) / span, -1.0, 1.0)
    hi = np.clip((d * d + a * a - (b - c) ** 2) / span, -1.0, 1.0)
    normal = _side(ray, axis, first)
    angle = np.clip((axis * ray).sum(-1), low, hi)
    arm = a * (
        angle[:, None] * axis
        + np.sqrt(np.maximum(0.0, 1 - angle * angle))[:, None] * normal
    )
    shoulder = anchors + arm
    target = wrist - shoulder
    e = norm(target)
    direction = np.where((e < 1e-8)[:, None], unit(old_elbow - old), unit(target))
    pole = _side(bend - shoulder, direction, old_elbow - old)
    p = np.clip(e, max(abs(b - c), 1e-9), b + c)
    tangent = (p * p + b * b - c * c) / (2 * p)
    lift = np.sqrt(np.maximum(0.0, b * b - tangent * tangent))
    upper = tangent[:, None] * direction + lift[:, None] * pole
    lower = p[:, None] * direction - upper
    return arm, upper, lower


def place_arms(local, root, curves, rig: Rig, *, strict=True):
    """Use a fixed root, the wrist path and soft elbow goals in a layer edit.

    Both arms must be specified throughout the edit. This is an explicit
    edit operation. Ordinary refinement retains its soft wrist trajectories.
    The wrist rotations are kept in the world frame. Residuals are in metres.
    """
    n = len(curves)
    if (
        n < 1
        or not np.issubdtype(local.dtype, np.floating)
        or local.shape != (n, 73, 3, 3)
        or root.shape != (n, 3)
        or curves.shape != (n, WIDTH)
        or not all(np.isfinite(v).all() for v in (local, root, curves))
    ):
        raise ValueError("Invalid upper-body timeline")
    cues = curves[:, 21:27].reshape(n, 2, 3)
    if (norm(cues) == 0).any():
        raise ValueError("Supply both elbow tracks before reconciling the arms")
    g = to_global(orthogonalize(local[:, BODY73]))
    b = rig.body.astype(float)
    x = fk(g, b, root)
    wrists = positions(curves)[:, :2]
    elbows = curves[:, None, :3] + vec(heading(curves[:, 3])[:, None], cues)
    outside = np.zeros((n, 2))
    out = local.copy()
    for j in range(2):
        a, u, t = BASES[j], BENDS[j], TIPS[j]
        w = wrists[:, j]
        e = elbows[:, j]
        lengths = norm(b[[a, u, t]])
        if lengths.min() < 1e-6:
            raise ValueError("Arm lengths must be positive")
        anchor = x[:, a - 1]
        radius = norm(w - anchor)
        span = lengths.sum()
        inner = max(2 * lengths.max() - span, 0)
        outside[:, j] = np.maximum(0, np.maximum(inner - radius, radius - span))
        if np.max(norm(w - x[:, t])) < 1e-5 and np.max(norm(e - x[:, u])) < 1e-5:
            continue
        candidate, guide = _chain(anchor, w, x[:, a], x[:, u], e, *lengths)
        bones = _close(anchor, w, candidate, guide, x[:, a], x[:, u], lengths)
        for i, delta in zip((a, u, t), bones, strict=True):
            old = x[:, i] - x[:, i - 1]
            step = shortest_arc(old, delta)
            # The generic shortest arc treats nearly opposite vectors as
            # antipodal. Correct its small residual before exact closure.
            turn = shortest_arc(vec(step, old), delta) @ step
            g[:, i - 1] = turn @ g[:, i - 1]
        ix = np.arange(a - 1, t + 1)
        out[:, BODY73[ix]] = to_local(g)[:, ix]
    if not np.isfinite(out).all():
        raise ValueError("Invalid arm result")
    world = fk(to_global(out[:, BODY73]), b, root)
    residual = norm(world[:, TIPS[:2]] - wrists)
    bend = norm(world[:, BENDS[:2]] - elbows)
    if strict and residual.max() > 1e-4:
        i, j = np.unravel_index(residual.argmax(), residual.shape)
        raise ValueError(
            f"Wrist {j} at frame {i} missed by {residual[i, j] * 1000:.3f} mm on the fixed body"
        )
    reference = to_global(local[:, BODY73])[:, [12, 8]]
    updated = to_global(out[:, BODY73])[:, [12, 8]]
    collar = np.rad2deg(norm(rotvec(reference @ tr(updated))))
    return UpperEdit(out, residual, bend, outside, collar)


def free_upper(source, upper, root, curves, canonical, *, strict=True):
    """Apply an actor-relative upper edit while keeping the same pelvis and legs.

    Reconcile on the authoring body. Replay the resulting local rotations on
    a proportional variant to retain posture instead of its old world-space
    wrist path. For a fixed world target, call place_arms on the target rig
    with that target path. Rigid props need the interaction solver.
    """
    edited = lock_lower(source, upper)
    c = curves.copy()
    c[:, :3] = root
    return place_arms(edited, root, c, canonical, strict=strict)
