"""Kinematic ground clearance for a fixed palm and for a movable object."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .continuity import ease_rotation, matrix, orthogonalize, rotvec
from .interaction import controls
from .kinematics import norm, shortest_arc, to_global, tr, unit, vec
from .program import EFFECTORS, positions


def palm_clearance(program, rig):
    """Height of the lowest point *rigidly coupled* to a prescribed wrist.

    The wrist centre, its direct children and the bound marker cannot move
    when the orientation and position are prescribed. The returned height in
    metres is infinity on a free frame. It is independent of any finger pose.
    """
    c = program.execute()
    locked, target, offset = controls(program, c)
    xyz = positions(c)
    height = np.full((program.frames, 2), np.inf)
    for side, wrist in enumerate((39, 12)):
        active = locked[:, side]
        if not active.any():
            continue
        direct = rig.offsets[rig.parents == wrist]
        r = target[active, side]
        dy = vec(r[:, None], direct)[..., 1].min(axis=1, initial=0.0)
        dy = np.minimum(dy, vec(r, offset[active, side])[:, 1])
        height[active, side] = xyz[active, side, 1] + dy
    return height


def lift_object(program, rig, clearance=0.001, max_shift=0.04):
    """Opt in to translating all grips of one movable object as a rigid group.

    The input must contain only world-space hand bindings on that object.
    Apply the returned displacement to the prop mesh/scene as well. The
    caller should retain the original world locks if the prop must stay fixed.
    """
    if not program.bindings or clearance < 0 or max_shift < 0:
        raise ValueError("Expected a movable prop and a nonnegative budget")
    for b in program.bindings:
        if (
            b.get("space", "world") != "world"
            or b["joint"] not in EFFECTORS[:2]
            or "orientation" not in b
        ):
            raise ValueError("Expected oriented world-space grips on one object")
    low = float(palm_clearance(program, rig).min())
    dy = max(0.0, clearance - low)
    if dy > max_shift:
        raise ValueError(f"Required vertical shift {dy:.6f} m exceeds budget")
    shift = np.array([0.0, dy, 0.0])
    bindings = []
    for b in program.bindings:
        track = np.array(b["track"], dtype=float, copy=True)
        track[:, 1:] += shift
        bindings.append({**b, "track": track.tolist()})
    return replace(program, bindings=bindings), shift


def _correction(x, h, lateral):
    """Move one offending ray to the nearest boundary of its spherical cap."""
    y = np.maximum(unit(x)[:, 1], -h / norm(x).clip(1e-8)).clip(-1.0, 1.0)
    plane = unit(x[:, ::2])
    vertical = norm(plane) < 0.5
    plane[vertical] = lateral[vertical]
    u = np.empty_like(x)
    u[:, 1] = y
    u[:, ::2] = plane * np.sqrt(1.0 - y * y)[:, None]
    return shortest_arc(unit(x), u)


def clear_digits(local, rig, root, locked, clearance=0.0002):
    """Rotate free phalanges to clear the floor with both palm frames fixed.

    Work from proximal to distal joints, moving each subtree together. On a
    branched joint prioritize its direct children. Unreachable rigid points
    remain visible to the explicit feasibility check.
    """
    threshold = clearance if clearance > 0.0002 else 0.0
    xyz = rig.positions(local, root).astype(float)
    for side, (start, stop) in enumerate(((39, 63), (12, 36))):
        if not locked[:, side].any() or xyz[:, start:stop, 1].min() >= threshold:
            continue
        world = orthogonalize(to_global(local.astype(float), rig.parents))
        sideways = unit(world[:, start, ::2, 0])
        sideways[norm(sideways) < 0.5] = (1.0, 0.0)
        tree = {}
        for j in range(stop - 1, start, -1):
            children = np.flatnonzero(rig.parents == j)
            tree[j] = [*children, *(i for k in children for i in tree[k])]
        for j in range(start + 1, stop):
            sub = tree[j]
            if not sub or xyz[:, sub, 1].min() >= threshold:
                continue
            base = xyz[:, j]
            rel = xyz[:, sub] - base[:, None]
            h = np.maximum(0.0, base[:, 1] - clearance)
            warped = rel
            delta = np.tile(np.eye(3), (len(rel), 1, 1))
            direct = int((rig.parents == j).sum())
            # Avoid using a metacarpal to correct an entire curled fingertip
            # when the next joint can provide a smaller adjustment.
            m = direct if direct > 1 else len(sub)
            for iteration in range(6):
                if iteration == 1:
                    turn = rotvec(delta)
                    delta = matrix(gaussian_filter1d(turn, 1.5, axis=0, mode="nearest"))
                    warped = vec(delta[:, None], rel)
                point = warped[
                    np.arange(len(warped)), np.argmin(warped[:, :m, 1], axis=1)
                ]
                if iteration > 1 and np.min(point[:, 1] + h) > -1.0e-7:
                    break
                r = _correction(point, h, sideways)
                delta = r @ delta
                warped = vec(r[:, None], warped)
            # The floor can become active in a single frame. Alternate
            # smoothness in joint coordinates and clearance in world space.
            parent = world[:, rig.parents[j]]
            for _ in range(16):
                current = tr(parent) @ delta @ world[:, j]
                eased = ease_rotation(current, 32.0, rounds=4)
                if np.max(abs(current - eased)) < 5.0e-4:
                    break
                delta = parent @ eased @ tr(world[:, j])
                warped = vec(delta[:, None], rel)
                for _ in range(5):
                    point = warped[
                        np.arange(len(warped)), np.argmin(warped[:, :m, 1], axis=1)
                    ]
                    if np.min(point[:, 1] + h) > -1.0e-7:
                        break
                    r = _correction(point, h, sideways)
                    delta = r @ delta
                    warped = vec(r[:, None], warped)
            world[:, j] = delta @ world[:, j]
            local[:, j] = tr(world[:, rig.parents[j]]) @ world[:, j]
            world[:, sub] = delta[:, None] @ world[:, sub]
            xyz[:, sub] = base[:, None] + warped
    return xyz
