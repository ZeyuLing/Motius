"""Compile geometrically corroborated near-floor spans as palm sockets.

No hand shape, external object token or inferred contact score is passed to
the network. The optional conversion creates ordinary editable bindings.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .interaction import rotation_track
from .kinematics import (
    BASES,
    BENDS,
    TIPS,
    axis_angle,
    heading,
    norm,
    to_global,
    tr,
    trunk,
    unit,
    vec,
)
from .program import EFFECTORS, positions


def bind_palms(program, relations, mode="plant", *, minimum=3):
    """Make stationary palm sockets or retain the indicated horizontal slide.

    Use only when the input's hand relations denote support on a flat floor.
    An arbitrary hand relation, a low hand alone or a conflicting scene socket
    carries insufficient information to infer a support. Use minimum=1
    for an explicitly requested impact, including a one-frame hit.
    """
    if type(minimum) is not int or minimum < 1:
        raise ValueError("The minimum support duration must be a positive integer")
    if mode not in {"plant", "slide"}:
        raise ValueError("Expected plant or slide")
    c = program.execute()
    tips = positions(c)
    bonds = list(program.bindings)
    events = set(program.events)
    for name, a, b in relations:
        if name not in EFFECTORS[:2]:
            continue
        if not isinstance(a, int) or not isinstance(b, int) or not 0 <= a <= b < len(c):
            raise ValueError("Invalid support interval")
        if name + "Axis" in program.tracks:
            continue
        j = EFFECTORS.index(name)
        f = np.arange(a, b + 1)
        wrist = tips[f, j].astype(float)
        h = wrist[:, 1]
        if len(f) < minimum or np.quantile(h, 0.85) > 0.115 or np.median(h) < -0.05:
            continue
        if any(v["joint"] == name and a <= v["end"] and b >= v["start"] for v in bonds):
            continue
        if mode == "plant":
            center = np.median(wrist, axis=0)
            if norm(wrist - center).max() > 0.20:
                continue
            wrist[:] = center
        sign = 1.0 if j == 0 else -1.0
        axis = (
            heading(float(np.median(c[f, 3])))
            @ axis_angle(0, 0.26)
            @ axis_angle(2, sign * np.pi / 2)
        )
        # A fixed metacarpal pad in the local Vicon hand. World Y is
        # constrained at the pad centre, not at the wrist or a fingertip.
        offset = [-0.025 * sign, 0, 0.095]
        path = wrist + vec(axis, offset)
        path[:, 1] = 0
        track = np.column_stack((f, path))
        if mode == "plant":
            track = track[:1]
        bonds.append(
            {
                "joint": name,
                "start": a,
                "end": b,
                "track": track.tolist(),
                "orientation": rotation_track([a], np.array([axis])),
                "marker": offset,
                "palm_support": mode,
            }
        )
        events.update((a, b))
    return replace(program, bindings=bonds, events=sorted(events))


def _shoulders(c, rig):
    """Approximate both clavicle origins using a distributed spine bend."""
    r = trunk(c[:, 3], c[:, 6], c[:, 8])
    u = trunk(c[:, 3] + c[:, 5], c[:, 4], c[:, 7])
    x = vec(r, rig.body[1])
    for i, w in enumerate((0.32, 0.58, 0.82)):
        k = trunk(
            c[:, 3] + c[:, 5] * w,
            c[:, 6] * (1 - w) + c[:, 4] * w,
            c[:, 8] * (1 - w) + c[:, 7] * w,
        )
        x += vec(k, rig.body[i + 2])
    return x[:, None] + vec(u[:, None], rig.body[[12, 8]])


def balance(
    c,
    program,
    rig,
    *,
    pitch_price=0.29,
    reach_margin=0.01,
    max_pitch=35.0,
    max_move=0.25,
    ground=None,
):
    """Fit a smooth translation and common pitch before sampling.

    A trust-region projection alternates upper and lower reach constraints.
    Distance and pitch costs are measured in metres and metres per radian.
    This inexpensive surrogate supplies a feasible starting pose. Full FK
    and the strict contact solve are still required on the resulting motion.
    """
    from .adapt import constraints
    from .project import fade, planted

    world, actor = constraints(program)
    n = len(c)
    palm = np.zeros((n, 2), bool)
    for bind in program.bindings:
        if bind.get("palm_support"):
            j = EFFECTORS.index(bind["joint"])
            palm[bind["start"] : bind["end"] + 1, j] = True
    if not palm.any():
        return c
    if pitch_price <= 0 or min(max_pitch, max_move, reach_margin) < 0:
        raise ValueError("Invalid posture limits")
    root = c[:, :3].astype(float)
    t = positions(c).astype(float)
    active = maximum_filter1d(palm.any(1), 13)
    if ground is not None:
        active &= ground
    select = (
        palm
        | (active[:, None] & (t[:, :2, 1] < 0.14))
        | (active[:, None] & world[:, :2])
    )
    select &= ~actor[:, :2]
    goals = t - root[:, None]
    r = trunk(c[:, 3], c[:, 6], c[:, 8])
    hips = vec(r[:, None], rig.body[BASES[2:]])
    ref = _shoulders(c.astype(float), rig)
    arm = (
        norm(rig.body[BASES[:2]])
        + norm(rig.body[BENDS[:2]])
        + norm(rig.body[TIPS[:2]])
        - reach_margin
    )
    leg = norm(rig.body[BENDS[2:]]) + norm(rig.body[TIPS[2:]]) - 0.01
    # A short-legged character may also need to lower its centre of
    # mass much later in the clip. Reserve a small reach budget for
    # the final FK solve without retiming the flight or stance.
    _, stance = planted(t)
    if ground is not None:
        stance &= ground[:, None]
    short = norm(goals[:, 2:] - hips) > leg + 0.09
    active |= maximum_filter1d(((world[:, 2:] | stance[:, 2:]) & short).any(1), 7)
    if ground is not None:
        active &= ground
    basis = heading(c[:, 3].astype(float))
    rotaxis = basis[:, :, 0]
    ctrl = np.zeros((n, 4))
    for it in range(24):
        delta = ctrl[:, :3]
        phi = ctrl[:, 3] / pitch_price
        for j in range(4):
            a = basis @ axis_angle(0, phi) @ tr(basis)
            x = vec(a, ref[:, j] if j < 2 else hips[:, j - 2])
            diff = goals[:, j] - delta - x
            excess = norm(diff) - (arm[j] if j < 2 else leg[j - 2])
            # The fourth component of the reach Jacobian is the moment
            # of the contact direction around the transverse body axis.
            turn = (np.cross(rotaxis, x) * unit(diff)).sum(-1) / pitch_price
            mask = select[:, j] if j < 2 else (active & ~actor[:, j])
            amount = excess.clip(min=0) * mask * 0.85 / (1 + turn**2)
            delta += amount[:, None] * unit(diff)
            phi += amount * turn / pitch_price
            phi = np.clip(phi, -np.radians(max_pitch), np.radians(max_pitch))
            delta *= np.minimum(1, max_move / np.maximum(1e-8, norm(delta)))[:, None]
            delta[:, 1] = np.maximum(delta[:, 1], np.minimum(0, 0.135 - root[:, 1]))
        ctrl[:, 3] = pitch_price * phi
        if it < 18:
            ctrl = gaussian_filter1d(ctrl, 1.75, axis=0, mode="nearest")
    ctrl = gaussian_filter1d(ctrl, 1.25, axis=0, mode="nearest")
    q = c.copy()
    q[:, :3] += ctrl[:, :3]
    q[:, 4] += ctrl[:, 3] / pitch_price
    q[:, 6] += ctrl[:, 3] / pitch_price
    shift = vec(tr(basis), ctrl[:, :3])
    for j in range(2):
        gain = fade(select[:, j], 9)
        gain[world[:, j]] = 1.0
        gain[actor[:, j]] = 0.0
        q[:, 9 + 3 * j : 12 + 3 * j] -= gain[:, None] * shift
        free = ~(world[:, j] | actor[:, j])
        if ground is not None:
            free &= ground
        q[free, 10 + 3 * j] = np.maximum(q[free, 10 + 3 * j], 0.045 - q[free, 1])
    for j in range(2, 4):
        q[actor[:, j], 9 + 3 * j : 12 + 3 * j] += ctrl[actor[:, j], :3]
    return q


def approach(local, root, rig, locked):
    """Ease the approach to a planted hand without moving any fixed pose."""
    from .continuity import ease_rotation, orthogonalize, rotvec
    from .project import _above_plane

    for j, hand in enumerate((39, 12)):
        fix = locked[:, j]
        if not fix.any() or len(local) < 3:
            continue
        old = local[:, hand].astype(float)
        if np.max(norm(rotvec(old[1:] @ tr(old[:-1])))) < np.deg2rad(42):
            continue
        fore = orthogonalize(to_global(local, rig.parents)[:, hand - 1])
        p0 = rig.positions(local, root)[:, hand]
        new = old.copy()
        clearance = p0[:, 1] - 0.006
        row = np.arange(len(new))
        children = rig.offsets[rig.parents == hand].astype(float)
        if len(children) == 0:
            continue
        for _ in range(15):
            prior = new.copy()
            new = ease_rotation(new, 34.0, rounds=24, fixed=fix)
            s = fore @ new
            edge = vec(s[:, None], children)
            k = edge[..., 1].argmin(1)
            hit = (clearance + edge[row, k, 1] < -0.00001) & ~fix
            if hit.any():
                turn = _above_plane(p0, edge[row, k], 0.006)
                new[hit] = tr(fore[hit]) @ turn[hit] @ s[hit]
            if np.max(abs(new - prior)) < 1e-6:
                break
        local[~fix, hand] = new[~fix]
