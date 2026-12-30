"""Translate the author's coordinates into the model's control space before sampling."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.linalg import solveh_banded

from .kinematics import BASES, BENDS, TIPS, Rig, heading, norm, tr, trunk, vec
from .program import EFFECTORS, Program, positions


def hip_origin(program: Program, below=0.0, *, literal=False):
    """Convert a virtual pelvis handle to the midpoint of the two hip joints.

    The old drafting convention places the midpoint 84.66 mm below the
    handle, angled by pelvic roll. New programs are already hip-centred.
    By default local upper-body tracks follow the displaced handle. For a
    literal relative position in the original handle frame, use literal=True.
    Neither conversion changes a prescribed world target.
    """
    if not np.isfinite(below) or below < 0:
        raise ValueError("Expected non-negative hip drop in metres")
    if below == 0:
        return program
    if (literal and program.tracks) or program.tracks.keys() & {
        "root",
        "body",
        "tilt",
        "Lknee",
        "Rknee",
    }:
        program = program.dense()
    values = program.values.copy()
    pitch, roll = values[:, 6], values[:, 8]
    local = (
        np.column_stack(
            (
                -np.sin(roll) * np.cos(pitch),
                -np.cos(roll) * np.cos(pitch),
                -np.sin(pitch),
            )
        )
        * below
    )
    values[:, :3] += vec(heading(values[:, 3]), local)
    if literal:
        values[:, 9:15].reshape(-1, 2, 3)[:] -= local[:, None]
        if values.shape[1] > 21:
            elbow = values[:, 21:27].reshape(-1, 2, 3)
            elbow -= local[:, None] * (norm(elbow) > 0)[..., None]
    if values.shape[-1] > 21:
        knees = values[:, 27:33].reshape(-1, 2, 3)
        knees -= local[:, None] * (norm(knees) > 0)[..., None]
    return replace(program, values=values)


def constraints(program):
    world = np.zeros((program.frames, 4), dtype=bool)
    actor = np.zeros_like(world)
    for b in program.bindings:
        dst = actor if b.get("space", "world") == "actor" else world
        dst[b["start"] : b["end"] + 1, EFFECTORS.index(b["joint"])] = True
    return world, actor


def fair(data, target, locked, stiffness=45.0, relative=True):
    """Smooth attachment boundaries in O(T) using a banded Dirichlet solve.

    Minimize squared error from the authored trajectory plus the bending
    energy of the displacement. Hard boundary values are eliminated exactly.
    For a path with noisy keys, relative=False penalizes output acceleration.
    """
    n = len(data)
    if data.shape != target.shape or len(locked) != n or stiffness < 0:
        raise ValueError("Invalid attachment smoothing parameters")
    if n < 3 or not stiffness or (not locked.any() and relative):
        return np.where(locked[:, None], target, data)
    # B = I + w D2.T D2. Store its upper triangle in LAPACK band format.
    a = np.zeros((3, n), dtype=float)
    a[2, :] = 1
    a[2, :-2] += stiffness
    a[2, 1:-1] += 4 * stiffness
    a[2, 2:] += stiffness
    a[1, 1:-1] -= 2 * stiffness
    a[1, 2:] -= 2 * stiffness
    a[0, 2:] += stiffness
    base = np.asarray(data, float) if relative else np.zeros_like(data, dtype=float)
    rhs = data - base
    x = (target - base) * locked[:, None]
    a[2, locked] = 1.0
    for j in (1, 2):
        coeff = a[2 - j, j:]
        rhs[:-j] -= x[j:] * coeff[:, None]
        rhs[j:] -= x[:-j] * coeff[:, None]
        coeff[locked[j:] | locked[:-j]] = 0
    rhs[locked] = x[locked]
    return base + solveh_banded(a, rhs)


def bind_curves(program, stiffness=45.0):
    """Apply smooth, exact contact edits without resampling the rest of the clip."""
    c = program.execute()
    if not program.bindings or not stiffness:
        return c
    raw = replace(program, bindings=[]).execute()
    world, actor = constraints(program)
    intended = positions(c)
    loc = tr(heading(c[:, 3]))
    for j in range(4):
        fixed = world[:, j] | actor[:, j]
        if not fixed.any():
            continue
        original = positions(raw)[:, j]
        moved = fair(original, intended[:, j], fixed, stiffness)
        if j < 2:
            moved = vec(loc, moved - c[:, :3])
        c[:, 9 + j * 3 : 12 + j * 3] = moved
    return c


def excess(curves, rig: Rig):
    """Signed distance past knee extension. Positive means out of reach."""
    r = trunk(curves[:, 3], curves[:, 6], curves[:, 8])
    origin = curves[:, None, :3] + vec(r[:, None], rig.body[BASES[2:]])
    reach = norm(rig.body[BENDS[2:]]) + norm(rig.body[TIPS[2:]])
    return norm(positions(curves)[:, 2:] - origin) - reach


def _trunk_alignment(program):
    """Lowest cosine between the two segment axes over the played motion."""
    time = np.arange(program.frames)
    v = program.render_tracks(time).astype(float)
    pelvis = trunk(v[:, 3], v[:, 6], v[:, 8])
    chest = trunk(v[:, 3] + v[:, 5], v[:, 4], v[:, 7])
    return np.min(np.sum(pelvis[:, :, 2] * chest[:, :, 2], axis=1))


def reconcile_trunk(program: Program, max_pitch=65.0, max_roll=50.0):
    """Carry an unwrapped chest turn into the pelvis if it crosses a limit.

    Only invoke on independently authored tracks. For example a 360 degree
    forward roll cannot physically have an upright pelvis throughout. A
    winding is different from an intentional 20 degree difference of tilt.
    """
    base = program.dense() if program.tracks.keys() & {"body", "tilt"} else program
    v = base.values.copy()
    changed = False
    for upper, lower, limit in ((4, 6, max_pitch), (7, 8, max_roll)):
        angle = v[:, upper] - v[:, lower]
        if np.max(abs(angle)) < np.radians(95.0):
            continue
        # The fraction of a full rotation must end in the authored pose.
        # Track the original motion around both ends of the excursion.
        gap = (angle + np.pi) % (2 * np.pi) - np.pi
        smooth_gap = np.sin(gap) * np.radians(limit)
        cutoff = np.radians(limit * 0.75)
        energy = np.maximum(0.0, abs(gap) - cutoff) / (np.pi - cutoff)
        mix = np.minimum(1.0, 2.5 * energy)
        mix = mix * mix * (3 - 2 * mix)
        delta = gap * (1 - mix) + smooth_gap * mix
        changed = True
        v[:, lower] = v[:, upper] - np.clip(
            delta, -np.radians(limit), np.radians(limit)
        )
    if not changed:
        return program

    # Pitch, lean and twist can change charts together during inversion.
    # Check the played axes (including the interior of a sparse full turn)
    # before filling in a turn on the pelvis. A constant tilt is a common
    # missing channel. With animated tilt, require strong opposition.
    alignment = _trunk_alignment(base)
    animated = np.any(np.ptp(base.values[:, [6, 8]], axis=0) > 1.0e-6)
    if alignment >= (-0.5 if animated else np.cos(np.radians(95.0))):
        return program
    candidate = replace(base, values=v)
    # Interpolating the chest and hip separately can overshoot a bound
    # between corrected keys. Resample only in that case, and keep any
    # unrelated independent tracks, named events and bindings intact.
    if len(base.times) != base.frames:
        time = np.arange(base.frames)
        dense = candidate._base_tracks(time)
        clipped = False
        for upper, lower, limit in ((4, 6, max_pitch), (7, 8, max_roll)):
            if np.array_equal(v[:, lower], base.values[:, lower]):
                continue
            gap = dense[:, upper] - dense[:, lower]
            bound = np.radians(limit)
            if (abs(gap) > bound + 1.0e-6).any():
                clipped = True
                dense[:, lower] = dense[:, upper] - np.clip(gap, -bound, bound)
        if clipped:
            tilt = np.column_stack((time, dense[:, 6:9])).tolist()
            candidate = replace(candidate, tracks={**candidate.tracks, "tilt": tilt})
    if _trunk_alignment(candidate) <= alignment + 1.0e-6:
        return program
    return candidate


def prepare_draft(
    program,
    hip_drop=0.0,
    stiffness=45.0,
    floor=0.035,
    *,
    rig=None,
    literal=False,
    ground=None,
):
    """Prepare an open-ended authored program. Do not change finite world locks."""
    palms = [b for b in program.bindings if b.get("palm_support")]
    program = hip_origin(
        reconcile_trunk(program), hip_drop, literal=literal or bool(palms)
    )
    c = bind_curves(program, stiffness)
    if palms:
        from .palm import balance

        if rig is None:
            raise ValueError("Palm supports require the target rig for reach checks")
        # The palm attitude is a property of the support surface. It is
        # reconstructed at the socket, not learned from a short square pulse.
        for b in palms:
            j = EFFECTORS.index(b["joint"])
            c[b["start"] : b["end"] + 1, 39 + 6 * j : 45 + 6 * j] = 0.0
        c = balance(c, program, rig, ground=ground)
    if floor is not None:
        # Lift a non-prescribed wrist that would pass through the ground.
        world, actor = constraints(program)
        for j in range(2):
            y = c[:, 10 + 3 * j] + c[:, 1]
            inc = np.maximum(0.0, floor - y)
            fixed = world[:, j] | actor[:, j]
            if ground is not None:
                inc[~ground] = 0.0
                fixed |= ~ground
            if inc.any():
                offset = fair(
                    np.zeros((len(c), 1)), inc[:, None], (inc > 0) | fixed, 26.0
                )[:, 0]
                c[:, 10 + 3 * j] += np.where(fixed, 0.0, np.maximum(offset, inc))
    return c


def level_for_sampling(curves, threshold=50.0):
    """Equivalent frame for upside-down sketches, with the inverse for playback.

    Keep ordinary angles unchanged. Beyond the threshold a periodic function
    takes both ends of a full rotation back to the upright chart. Transform
    the entire body, including the wrist and foot controls, by one rotation.
    This preserves every within-frame distance. Contacts are solved after the
    inverse transformation in the original world frame.
    """
    from .kinematics import angles

    if not 0 < threshold < 90:
        raise ValueError("Expected a threshold between 0 and 90 degrees")
    c = curves.copy()
    yaw, pitch, twist, tilt, lean, roll = curves[:, 3:9].T
    limit = np.radians(threshold)

    def wrap(a):
        v = (a + np.pi) % (2 * np.pi) - np.pi
        q = ((abs(v) - limit) / (np.pi - limit)).clip(0.0, 1.0)
        return np.where(
            abs(v) <= limit,
            v,
            np.sign(v) * ((1 - q) ** 2 * (limit + q * (np.pi + limit))),
        )

    new_pitch, new_roll = wrap(tilt), wrap(roll)
    changed = (abs(tilt - new_pitch) > 1e-5) | (abs(roll - new_roll) > 1e-5)
    inv = np.broadcast_to(np.eye(3, dtype=c.dtype), (len(c), 3, 3)).copy()
    if not changed.any():
        return c, inv
    pose = trunk(yaw, tilt, roll)
    new_pose = trunk(yaw, new_pitch, new_roll)
    d = new_pose @ tr(pose)
    inv[changed] = tr(d[changed])
    c[:, 6] = new_pitch
    c[:, 8] = new_roll
    chest = trunk(yaw + twist, pitch, lean)
    y, c[:, 4], c[:, 7] = angles(d @ chest)
    c[:, 5] = y - yaw
    rot = tr(heading(yaw)) @ d @ heading(yaw)
    for lo, hi in ((9, 15), (21, 33), (33, 63)):
        v = c[:, lo:hi].reshape(len(c), -1, 3)
        v[:] = vec(rot[:, None], v)
    root = curves[:, None, :3]
    feet = positions(curves)[:, 2:] - root
    feet = vec(d[:, None], feet)
    dy = np.maximum(0, 0.073 - np.min(feet[:, :, 1], axis=-1) - root[:, 0, 1])
    # Keep heights consistent with the rotated stance. Remove the entire
    # temporary displacement before solving contacts.
    strength = np.clip(1 - (d[:, 1, 1] + 1.0) * 0.5, 0.0, 1.0)
    c[:, 1] += dy * strength
    c[:, 15:21] = (c[:, None, :3] + feet).reshape(len(c), 6)
    c[~changed] = curves[~changed]
    return c, inv
