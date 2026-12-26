"""Complete the unspecified roll of an axially symmetric rigid object."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .interaction import bind_socket, rotation_track
from .kinematics import axis_angle, norm, shortest_arc, tr, unit, vec


def transport(z):
    """Minimal-twist frame whose third column follows the prescribed axis."""
    z = np.asarray(z, dtype=float)
    if (
        z.ndim != 2
        or z.shape[1] != 3
        or not len(z)
        or not np.isfinite(z).all()
        or norm(z).min() < 1.0e-6
    ):
        raise ValueError("Need a nonzero direction at every frame")
    z = unit(z)
    x = np.empty_like(z)
    x[0] = unit(np.cross(z[0], np.eye(3)[np.argmin(abs(z[0]))]))
    change = shortest_arc(z[:-1], z[1:])
    for i, delta in enumerate(change):
        v = delta @ x[i]
        x[i + 1] = unit(v - np.dot(v, z[i + 1]) * z[i + 1])
    return np.stack((x, np.cross(z, x), z), axis=-1)


def complete_roll(axis, reference, hand_axes=None, smooth=2.0, rounds=5):
    """Fit one roll trajectory and one constant grasp per hand.

    Inputs are the shaft direction [T,3], prior wrist orientations [T,H,3,3],
    and optionally the shaft direction in each wrist frame [H,3]. The roll
    is the only time-varying freedom of the object. Grips are rigid throughout.
    """
    base = transport(axis)
    n = len(base)
    r = np.asarray(reference, float)
    if (
        r.ndim != 4
        or r.shape[0] != n
        or r.shape[1] not in (1, 2)
        or r.shape[2:] != (3, 3)
        or not np.isfinite(r).all()
    ):
        raise ValueError("Expected one or two wrist orientations per frame")
    if rounds < 1 or smooth < 0:
        raise ValueError("Invalid roll solver options")
    if hand_axes is not None:
        h = np.asarray(hand_axes, float)
        if (
            h.shape != (r.shape[1], 3)
            or not np.isfinite(h).all()
            or norm(h).min() < 1.0e-6
        ):
            raise ValueError("Specify one nonzero axis per hand")
        h = unit(h)
    pose = base.copy()
    for _ in range(rounds):
        local = tr(pose[:, None]) @ r
        grasp = np.stack(
            [
                Rotation.from_matrix(a).mean().as_matrix()
                for a in np.swapaxes(local, 0, 1)
            ]
        )
        if hand_axes is not None:
            grasp = (
                shortest_arc(vec(grasp, h), np.broadcast_to([0.0, 0.0, 1.0], h.shape))
                @ grasp
            )
        desired = (tr(base[:, None]) @ r @ tr(grasp)).sum(1)
        sine = desired[:, 1, 0] - desired[:, 0, 1]
        cosine = desired[:, 0, 0] + desired[:, 1, 1]
        # Solve on the circle and then unwrap. Temporal smoothing of roll
        # leaves every shaft endpoint exactly where it was specified.
        angle = np.unwrap(np.arctan2(sine, cosine))
        if smooth:
            angle = gaussian_filter1d(angle, smooth, mode="nearest")
        pose = base @ axis_angle(2, angle)
    return pose, grasp


def shaft(
    program,
    start,
    butt,
    tip,
    joints,
    distances,
    reference,
    *,
    hand_axes=None,
    offsets=None,
    smooth=2.0,
    arms=None,
):
    """Bind one or two hands to a cylinder with known endpoints in metres.

    Distances are measured from the butt. The reference can come from a
    first sample of the flow or a source motion. Existing wrist bindings for
    the same time interval must be removed explicitly before this operation.
    """
    butt, tip = np.asarray(butt, float), np.asarray(tip, float)
    if (
        tip.shape != butt.shape
        or tip.ndim != 2
        or tip.shape[1] != 3
        or len(tip) == 0
        or not np.isfinite([butt, tip]).all()
    ):
        raise ValueError("Supply two aligned endpoint tracks")
    length = norm(tip - butt)
    if length.min() <= 0 or np.ptp(length) > 0.0001:
        raise ValueError("Changing shaft length")
    if len(set(joints)) != len(joints) or not set(joints) <= {"Lhand", "Rhand"}:
        raise ValueError("Use each wrist at most once")
    times = np.arange(start, start + len(tip))
    if times[-1] >= program.frames or start < 0:
        raise ValueError("Grip interval outside timeline")
    if offsets is None:
        offsets = np.zeros((len(joints), 3))
    if arms is not None:
        from .arm_grip import arm_roll

        if hand_axes is None:
            raise ValueError("Need a local shaft axis for arm-aware roll")
        pose, grasp = arm_roll(
            butt, tip, distances, reference, arms, offsets, hand_axes
        )
    else:
        pose, grasp = complete_roll(tip - butt, reference, hand_axes, smooth)
    ori = rotation_track(times, pose)
    path = np.column_stack((times, butt))
    result = replace(program)
    for joint, d, g, offset in zip(joints, distances, grasp, offsets, strict=True):
        if not 0 <= d <= length.min() + 0.0001:
            raise ValueError("Grip outside the shaft")
        result = bind_socket(
            result,
            joint,
            start,
            int(times[-1]),
            path,
            np.array([0.0, 0.0, d]),
            ori,
            grip=Rotation.from_matrix(g).as_quat(),
            offset=offset,
        )
    return result, pose, grasp
