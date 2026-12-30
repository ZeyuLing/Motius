"""Explicit heel lift about a fixed metatarsal on a level plane.

A flat contact is otherwise a literal ankle lock. A roll is an authored
change in contact type. The neural field observes the moving ankle only.
The toe centre and orientation are reconstructed from the local foot bone.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .interaction import rotation_track
from .kinematics import REST, TIPS, heading, shortest_arc, vec
from .program import EFFECTORS, Program


def _arc(ankle, bone, yaw, pitch, clearance=0.002):
    r = np.linalg.norm(bone)
    drop = ankle[1] - clearance
    if not 0 <= drop < r:
        raise ValueError("Toe bone cannot reach the reference plane")
    axis = heading(yaw)
    phase = np.arcsin(drop / r) + pitch
    if phase[-1] > np.pi * 0.5 + 1e-7:
        raise ValueError("Lift would tip the foot past vertical")
    ray = vec(axis, np.stack([np.zeros_like(phase), -np.sin(phase), np.cos(phase)], -1))
    orient = (
        shortest_arc(np.broadcast_to(axis @ REST @ bone, ray.shape), ray) @ axis @ REST
    )
    site = ankle + orient[0] @ bone
    if not np.isclose(site[1], clearance, rtol=0, atol=2e-7):
        raise ValueError("Inconsistent toe height")
    return site, orient


def roll(program: Program, rig, joint, first, last, *, lift, yaw, angle):
    """Return a program with a deliberate change from ankle to ball support.

    Replace exactly one uniform world stance [first, last]. The heel
    starts to rise at lift, maintaining its initial velocity of zero.
    Yaw is the absolute foot heading in degrees, angle the final increase
    in pitch in degrees. No change to existing sockets, props or other feet.
    """
    if (
        joint not in EFFECTORS[2:]
        or any(type(t) is not int for t in (first, last, lift))
        or not 0 <= first <= lift < last < program.frames
    ):
        raise ValueError("Expected a foot stance with a nonempty release")
    if (
        any(
            type(x) not in (int, float) or not np.isfinite(float(x))
            for x in (angle, yaw)
        )
        or not 0 < angle <= 90
    ):
        raise ValueError("Expected finite heading and positive pitch in degrees")
    out = []
    found = False
    for b in program.bindings:
        if (b["joint"], b["start"], b["end"]) != (joint, first, last):
            out.append(b)
            continue
        if (
            set(b) - {"joint", "start", "end", "track", "space"}
            or b.get("space", "world") != "world"
            or len(b["track"]) != 1
        ):
            raise ValueError("A roll needs a single plain world ankle target")
        found = True
        if first < lift:
            out.append(dict(b, end=lift - 1))
        frame = np.arange(lift, last + 1)
        t = (frame - lift) / (last - lift)
        pitch = np.radians(angle) * t * t * (3.0 - 2.0 * t)
        ankle = np.asarray(b["track"][0][1:], float)
        marker = rig.body[TIPS[EFFECTORS.index(joint)] + 1].astype(float)
        ball, rotation = _arc(ankle, marker, np.radians(yaw), pitch)
        out.append(
            {
                "joint": joint,
                "start": lift,
                "end": last,
                "track": [[lift, *ball.tolist()]],
                "marker": marker.tolist(),
                "orientation": rotation_track(frame, rotation),
                "toe_support": "roll",
            }
        )
    if not found:
        raise ValueError("No matching ankle lock")
    return replace(program, bindings=out)


def apply(program, rig, table, times):
    """Apply opt-in releases in reach-v1 to named contact onsets only."""
    edits = table["rolls"]
    if not isinstance(edits, list):
        raise TypeError("Expected a list of toe rolls")
    rows = table["rows"]
    clock = [r[0] for r in rows]
    for d in edits:
        if not isinstance(d, dict) or set(d) != {
            "joint",
            "row",
            "lift",
            "yaw",
            "angle",
        }:
            raise ValueError("Each release needs joint, row, lift, yaw and angle")
        foot, i, frame = d["joint"], d["row"], d["lift"]
        if (
            foot not in EFFECTORS[2:]
            or type(i) is not int
            or not 0 <= i < len(rows)
            or type(frame) is not int
        ):
            raise ValueError("Expected a foot, onset row and lift frame")
        field = 4 + EFFECTORS.index(foot)
        mark = rows[i][field]
        if not isinstance(mark, list) or mark[:1] != ["!"]:
            raise ValueError("A release must start from an explicit floor stance")
        k = i
        while k + 1 < len(rows) and rows[k + 1][field] == "=":
            k += 1
        if not clock[i] <= frame < clock[k]:
            raise ValueError("Lift frame outside the specified stance")
        lift = int(np.rint(np.interp(frame, clock, times)))
        program = roll(
            program,
            rig,
            foot,
            int(times[i]),
            int(times[k]),
            lift=lift,
            yaw=d["yaw"],
            angle=d["angle"],
        )
    return program
