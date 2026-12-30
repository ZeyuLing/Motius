"""Executable rigid sockets. Coordinates are metres and quaternions are XYZW."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .kinematics import TIPS, heading, norm, six, tr, vec
from .program import EFFECTORS, Program, sample_track


def orientation(track, time):
    v = np.asarray(track, float)
    if (
        v.ndim != 2
        or v.shape[1] != 5
        or not len(v)
        or not np.isfinite(v).all()
        or np.any(np.diff(v[:, 0]) <= 0)
        or np.any(norm(v[:, 1:]) < 1e-8)
    ):
        raise ValueError("Expected ordered nonzero XYZW keyframes")
    q = Rotation.from_quat(v[:, 1:])
    if len(v) == 1:
        return np.repeat(q.as_matrix(), len(time), axis=0)
    return Slerp(v[:, 0], q)(np.clip(time, v[0, 0], v[-1, 0])).as_matrix()


def rotation_track(t, r):
    return np.column_stack((t, Rotation.from_matrix(r).as_quat())).tolist()


def marker(bind):
    offset = np.asarray(bind.get("marker", [0.0, 0.0, 0.0]), dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("Expected a finite local point in metres")
    if np.any(offset) and "orientation" not in bind:
        raise ValueError("An off-centre attachment needs a grip orientation")
    return offset


def bind_socket(
    program: Program,
    joint,
    start,
    end,
    translations,
    point,
    rotations=None,
    *,
    grip=None,
    offset=(0.0, 0.0, 0.0),
    box=None,
):
    """Bind a point on the effector to a point on a prop, optionally fixing its orientation.

    grip is the effector orientation expressed in prop coordinates. Without
    a grip, only the common point is controlled, leaving rotation to the flow.
    """
    if (
        joint not in EFFECTORS
        or not isinstance(start, (int, np.integer))
        or not isinstance(end, (int, np.integer))
        or not 0 <= start <= end < program.frames
    ):
        raise ValueError("Invalid socket timing or effector")
    p = np.asarray(point, float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("Invalid socket location")
    # Keep a shared origin and a local point. Interpolating already-offset
    # world paths separately shortens a rigid bar during timing edits.
    pose = np.asarray([[0, 0, 0, 0, 1]] if rotations is None else rotations, float)
    orientation(pose, [start])
    binding = {
        "joint": joint,
        "start": int(start),
        "end": int(end),
        "space": "world",
        "track": np.asarray(translations, float).tolist(),
    }
    if box is not None:
        binding["box"] = np.asarray(box, dtype=float).tolist()
    if np.any(p):
        binding.update(point=p.tolist(), carrier=pose.tolist())
    if grip is not None:
        q = np.asarray(grip, float)
        if q.shape != (4,):
            raise ValueError("Expected one local grip quaternion")
        binding["orientation"] = rotation_track(
            pose[:, 0],
            Rotation.from_quat(pose[:, 1:]).as_matrix()
            @ Rotation.from_quat(q).as_matrix(),
        )
    if np.any(offset):
        binding["marker"] = np.asarray(offset, float).tolist()
    marker(binding)
    return replace(
        program,
        bindings=[*program.bindings, binding],
        events=sorted(set(program.events) | {int(start), int(end)}),
    )


def scene(program: Program, objects):
    """Each prop is one independent rigid animation with zero or more sockets."""
    for obj in objects:
        if "box" in obj and not obj.get("grips"):
            raise ValueError("A box needs palm sockets")
        for handle in obj.get("grips", []):
            program = bind_socket(
                program,
                translations=obj["translation"],
                rotations=obj.get("rotation"),
                box=obj.get("box"),
                **handle,
            )
    return program


def execute(bind, t, yaw, v, index, chart=0.0):
    """Compute wrist/ankle centres and insert the same orientation into ordinary detail tracks."""
    point = sample_track(
        bind["track"], t, chart=chart if bind.get("space", "world") == "world" else 0.0
    )
    if "point" in bind:
        point += vec(orientation(bind["carrier"], t), np.asarray(bind["point"]))
    if "orientation" not in bind:
        return point
    r = orientation(bind["orientation"], t)
    local = r if bind.get("space", "world") == "actor" else tr(heading(yaw)) @ r
    # A heel lift defines the ankle trajectory. Keep its derived orientation
    # in the socket, without injecting a sparse facing track into the model.
    if "toe_support" not in bind:
        v[:, 39 + 6 * index : 45 + 6 * index] = six(local)
    return point - vec(r, marker(bind))


def controls(program, curves):
    """Compile exact orientation requirements, without any additional neural input."""
    n = len(curves)
    locked = np.zeros((n, 4), bool)
    target = np.broadcast_to(np.eye(3), (n, 4, 3, 3)).copy()
    points = np.zeros((n, 4, 3), float)
    if program:
        for b in program.bindings:
            if "orientation" not in b:
                continue
            j = EFFECTORS.index(b["joint"])
            u = np.arange(b["start"], b["end"] + 1)
            r = orientation(b["orientation"], u)
            if b.get("space", "world") == "actor":
                r = heading(curves[u, 3]) @ r
            locked[u, j] = True
            target[u, j] = r
            points[u, j] = marker(b)
    return locked, target, points


def align(g, locked, target, stiffness=50.0):
    """Blend rotational corrections before and after the exact interval in the Lie algebra."""
    from .adapt import fair
    from .continuity import matrix, rotvec

    for j, tip in enumerate(TIPS):
        active = locked[:, j]
        if not active.any():
            continue
        delta = rotvec(target[:, j] @ tr(g[:, tip]))
        adjustment = fair(np.zeros_like(delta), delta, active, stiffness)
        rotation = matrix(adjustment)
        g[:, tip] = rotation @ g[:, tip]
        g[active, tip] = target[active, j]
        if j >= 2:
            g[:, tip + 1] = rotation @ g[:, tip + 1]


def errors(output, rig, curves, program):
    """Return marker error in metres and orientation error in radians where defined."""
    from .continuity import rotvec
    from .kinematics import BODY73, to_global

    locked, target, point = controls(program, curves)
    world = to_global(output.local[:, BODY73])[:, TIPS]
    angular = norm(rotvec(world @ tr(target))) * locked
    wrist = rig.positions(output.local, output.root)[:, BODY73[TIPS]]
    err = wrist - output.goals + vec(world - target, point)
    return norm(err) * output.required, angular
