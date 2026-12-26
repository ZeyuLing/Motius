"""Optional power grasp of a cylinder on a compatible Vicon73 hand.

A grip socket constrains the cylinder centre and axis in wrist coordinates.
Fit five capsule chains once in that frame. No per-frame finger targets or
learned hand-style input are needed. This tests skeletal proxies, not skin.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .kinematics import axis_angle, heading, norm, tr, unit, vec
from .shaft import shaft

# Digit base joints relative to the wrist in middle, ring, pinky, index, thumb order.
BASES = np.array([1, 6, 11, 16, 20])


def hand(joint):
    if joint not in ("Lhand", "Rhand"):
        raise ValueError("A power grip needs a hand")
    return (12, 1.0) if joint == "Rhand" else (39, -1.0)


def distances(vertices, center, axis):
    """Minimum radial distance of each line segment to an infinite cylinder."""
    direction = np.asarray(axis, float)
    if (norm(direction) < 1e-8).any():
        raise ValueError("Degenerate cylinder axis")
    d = unit(direction)[..., None, :]
    x = vertices - np.asarray(center)[..., None, :]
    x = x - (x * d).sum(-1, keepdims=True) * d
    p = x[..., :-1, :]
    v = np.diff(x, axis=-2)
    t = (-(v * p).sum(-1) / np.maximum((v * v).sum(-1), 1e-16)).clip(0.0, 1.0)
    return norm(p + t[..., None] * v)


def _angles(base, lengths, center, radius, thumb):
    # Solve in the XZ plane normal to the shaft. Use absolute phalanx
    # directions to keep the bone length constraints exact by construction.
    if thumb:
        initial, ideal = [52, 18, -19], [47, 21, -37]
        bounds = ([10, -80, -135], [80, 45, 32])
    else:
        initial, ideal = [97, 160, 240], [93, 182, 235]
        bounds = ([28, 84, 136], [112, 222, 289])
    hi = [82, 82] if thumb else [114, 84]
    lo = [-5, -5] if thumb else [22, 22]

    def objective(a):
        q = np.radians(a)
        delta = lengths[:, None] * np.stack((np.sin(q), np.cos(q)), axis=1)
        p = np.concatenate([base[None], base + delta.cumsum(0)]) - center
        t = (-(p[:-1] * delta).sum(-1) / (lengths**2)).clip(0, 1)
        gap = norm(p[:-1] + t[:, None] * delta) - radius
        bends = np.diff(a) * (-1 if thumb else 1)
        return np.r_[
            gap.clip(max=0) * 10000,
            gap.min() * 3500,
            gap * 55,
            gap[-1] * 95,
            (a - ideal) * 0.004,
            (bends - hi).clip(min=0) * 0.4,
            (lo - bends).clip(min=0) * 0.4,
        ]

    fit = least_squares(objective, initial, bounds=bounds, max_nfev=160)
    q = fit.x
    bends = np.diff(q) * (-1 if thumb else 1)
    if np.any(bends > np.array(hi) + 1.0) or np.any(bends < np.array(lo) - 1.0):
        raise ValueError("Cylinder outside the supported finger range")
    return np.radians(q)


@dataclass(frozen=True)
class Grip:
    joint: str
    offset: np.ndarray
    radius: float
    pad: float
    rotations: np.ndarray
    gaps: np.ndarray


def fit(rig, joint, radius, offset=None, slant=0.0):
    wrist, side = hand(joint)
    if not np.isfinite(slant) or abs(slant) > np.deg2rad(45.0):
        raise ValueError("Unsupported cylinder tilt")
    plane = axis_angle(0, slant)
    ids = wrist + BASES
    expected = np.array(
        [
            0,
            1,
            2,
            3,
            0,
            5,
            6,
            7,
            8,
            5,
            10,
            11,
            12,
            13,
            0,
            15,
            16,
            17,
            18,
            15,
            20,
            21,
            22,
        ]
    )
    if not np.array_equal(rig.parents[wrist + 1 : wrist + 24] - wrist, expected):
        raise ValueError("Need the Vicon articulated hand hierarchy")
    scale = float(norm(rig.offsets[wrist + 1])) / 0.1067
    if not 0.5 <= scale <= 2 or not 0.009 * scale <= radius <= 0.024 * scale:
        raise ValueError("Unsupported shaft or hand size")
    pad = 0.008 * scale
    center = (
        np.array([side * (radius + 0.016 * scale), 0.0, 0.076 * scale])
        if offset is None
        else np.asarray(offset, float)
    )
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Invalid grip centre")
    local = np.broadcast_to(np.eye(3), (1, 73, 3, 3)).copy()
    for i, a in ((5, 0.095), (10, 0.117), (15, -0.092)):
        local[0, wrist + i] = axis_angle(0, a)
    points = rig.positions(local, np.zeros((1, 3)))[0]
    for j in ids:
        thumb = j == ids[-1]
        v = rig.offsets[j + 1 : j + 4].astype(float)
        if np.max(abs(v[:, :2])) > 1.0e-4 or np.min(v[:, 2]) < 0.005:
            raise ValueError("Expected digit segments along the bone Z axis")
        elevation = scale * np.array([0.025, 0.0, -0.004]) if thumb else np.zeros(3)
        lengths = norm(v)
        if (lengths <= abs(elevation)).any():
            raise ValueError("Incompatible thumb length")
        planar = np.sqrt(lengths**2 - elevation**2)
        reflect = np.array([side, 1.0])
        q = _angles(
            (plane.T @ (points[j] - points[wrist] - center))[[0, 2]] * reflect,
            planar,
            np.zeros(2),
            radius + pad + 0.00001,
            thumb,
        )
        # One elevation per segment, then bend around the local palm axis.
        pitch = -np.arcsin(elevation / lengths)
        absolute = plane @ heading(q * side) @ axis_angle(0, pitch)
        if thumb:
            absolute = absolute @ axis_angle(2, -side * 0.68)
        parent = rig.parents[j]
        before = np.eye(3)
        while parent != wrist:
            before = local[0, parent] @ before
            parent = rig.parents[parent]
        for k, r in enumerate(absolute):
            local[0, j + k] = before.T @ r
            before = r
    points = rig.positions(local, np.zeros((1, 3)))[0]
    chain = points[ids[:, None] + np.arange(4)] - points[wrist]
    gaps = distances(chain, center, plane[:, 1]) - radius - pad
    if np.max(abs(gaps.min(-1))) > 0.0001:
        raise ValueError("One or more fingers cannot wrap the requested handle")
    return Grip(
        joint, center, float(radius), pad, local[0, wrist + 1 : wrist + 24], gaps
    )


def grasp_shaft(
    program,
    rig,
    start,
    butt,
    tip,
    joints,
    distances_along,
    reference,
    radius=0.015,
    signs=None,
    slants=None,
    **options,
):
    """Bind a rigid rod and retain its radius in the editable program."""
    axis = unit(np.asarray(tip) - np.asarray(butt))
    arms = options.get("arms")
    if arms is not None and signs is None:
        # Conventional forward grip, with the thumb side towards the tip.
        signs = np.ones(len(joints))
    if slants is None and arms is not None:
        target = (
            np.asarray(butt)[:, None]
            + axis[:, None] * np.asarray(distances_along)[None, :, None]
        )
        approach = unit(target - np.asarray(arms)[:, :, 1])
        sine = (approach * axis[:, None]).sum(-1)
        slants = np.clip(
            0.78
            * np.median(np.arcsin(np.clip(sine, -1.0, 1.0)), 0)
            * np.asarray(signs),
            np.deg2rad(-13.0),
            np.deg2rad(36.0),
        )
    slants = np.zeros(len(joints)) if slants is None else np.asarray(slants, float)
    grips = [fit(rig, j, radius, slant=t) for j, t in zip(joints, slants, strict=True)]
    if signs is None:
        y = vec(tr(reference), axis[:, None])[..., 1].mean(0)
        signs = np.where(y < 0.0, -1.0, 1.0)
    if len(signs) != len(joints) or not np.all(np.isin(signs, [-1, 1])):
        raise ValueError("Expected one axis sign per hand")
    length = norm(np.asarray(tip) - np.asarray(butt)).min()
    for distance, g in zip(distances_along, grips, strict=True):
        if min(distance, length - distance) < 6.5 * g.pad:
            raise ValueError("Insufficient handle length at the requested anchor")
    if len(grips) == 2 and abs(np.diff(distances_along)[0]) < 6.5 * sum(
        g.pad for g in grips
    ):
        raise ValueError("Overlapping two-hand anchor intervals")
    axes = np.asarray(signs)[:, None] * axis_angle(0, slants)[..., 1]
    bound, pose, grasp = shaft(
        program,
        start,
        butt,
        tip,
        joints,
        distances_along,
        reference,
        hand_axes=axes,
        offsets=[g.offset for g in grips],
        **options,
    )
    n = len(program.bindings)
    extended = bound.bindings[:n] + [
        dict(b, cylinder_radius=float(radius), cylinder_slant=float(a))
        for b, a in zip(bound.bindings[n:], slants, strict=True)
    ]
    return replace(bound, bindings=extended), pose, grasp


def close_hands(local, rig, bindings, transition=6):
    """Interpolate toward each constant target outside its exact contact interval."""
    if transition < 0:
        raise ValueError("Invalid transition length")
    time = np.arange(len(local))
    for joint in ("Rhand", "Lhand"):
        wrist, _ = hand(joint)
        pins = [b for b in bindings if b["joint"] == joint]
        if not any("cylinder_radius" in b for b in pins):
            continue
        distances = np.stack(
            [
                np.maximum(0, np.maximum(b["start"] - time, time - b["end"]))
                for b in pins
            ]
        )
        nearest = distances.argmin(0)
        part = local[:, wrist + 1 : wrist + 24]
        for i, b in enumerate(pins):
            if "cylinder_radius" not in b:
                continue
            if "orientation" not in b or "marker" not in b:
                raise ValueError("Missing rigid grip for cylinder")
            target = fit(
                rig,
                joint,
                b["cylinder_radius"],
                b["marker"],
                b.get("cylinder_slant", 0.0),
            ).rotations
            chosen = (nearest == i) & (distances[i] <= transition)
            fixed = chosen & (distances[i] == 0)
            part[fixed] = target
            blend = chosen & ~fixed
            if not blend.any():
                continue
            # Interpolate the smallest rotation to the grasp on each side.
            for mask in (blend & (time < b["start"]), blend & (time > b["end"])):
                if not mask.any():
                    continue
                initial = part[mask]
                q = (
                    Rotation.from_matrix((tr(initial) @ target).reshape(-1, 3, 3))
                    .as_rotvec()
                    .reshape(len(initial), -1, 3)
                )
                w = 1.0 - distances[i, mask] / (transition + 1)
                w = w * w * (3.0 - 2.0 * w)
                delta = Rotation.from_rotvec(
                    (w[:, None, None] * q).reshape(-1, 3)
                ).as_matrix()
                part[mask] = initial @ delta.reshape(initial.shape)
