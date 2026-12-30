"""Compose independent program tracks and copy named articulated layers on request."""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .adapt import constraints, fair
from .kinematics import Rig, heading, tr, vec
from .program import (
    TRACK_WIDTH,
    WORLD_TRACKS,
    Program,
    interpolate,
    positions,
    sample_track,
)
from .project import fade, project, smooth


def sample_rotations(local, time):
    """Frame-valued time, with end holds and shortest-arc interpolation."""
    time = np.asarray(time, dtype=float)
    if not np.isfinite(time).all() or not len(local):
        raise ValueError("Invalid sample times")
    if len(local) == 1:
        return np.repeat(local, len(time), axis=0)
    t = np.clip(time, 0, len(local) - 1)
    return np.stack(
        [
            Slerp(np.arange(len(local)), Rotation.from_matrix(channel))(t).as_matrix()
            for channel in local.swapaxes(0, 1)
        ],
        axis=1,
    ).astype(local.dtype)


def retime(program: Program, frames, alignment=None):
    """Piecewise monotone event correspondence, including all attachment intervals."""
    n = program.frames
    if n <= 1 or frames <= 1:
        raise ValueError("Retime needs at least two samples")
    keys = np.array([(0, 0), *(alignment or []), (n - 1, frames - 1)], dtype=float)
    if keys.ndim != 2 or keys.shape[1] != 2 or np.any(np.diff(keys, axis=0) <= 0):
        raise ValueError("Provide ordered, internal (old_frame, new_frame) pairs")
    before, after = keys.T
    if not np.isfinite(keys).all() or np.any(keys != np.rint(keys)):
        raise ValueError("Retiming needs finite integer frame indices")

    def update(t):
        return int(np.rint(np.interp(t, before, after)))

    # A single clock for the body and all props. A rounded interval boundary
    # must also be a knot for any other socket active on the same frame.
    edges = {b[k] for b in program.bindings for k in ("start", "end")} | set(
        program.events
    )
    for rows in program.arcs.values():
        edges.update(row[0] for row in rows)
    times = np.unique(np.r_[before, sorted(edges)])
    ticks = np.rint(np.interp(times, before, after))
    # Allocate distinct target frames for all marked beats. User-provided
    # time correspondences always win. Pack neighbouring beats inward only
    # if rounding would otherwise collapse them.
    segments = np.searchsorted(times, before)
    for a, b in itertools.pairwise(segments):
        if ticks[b] - ticks[a] < b - a:
            raise ValueError("Retiming collapsed distinct contact or event frames")
        for i in range(a + 1, b):
            ticks[i] = np.clip(ticks[i], ticks[i - 1] + 1, ticks[b] - (b - i))
    before, after = times, ticks
    old = np.interp(np.arange(frames), after, before)
    values = program.render_tracks(old)
    bindings = []
    for b in program.bindings:
        points = np.asarray(b["track"], float)
        duration = slice(update(b["start"]), update(b["end"]) + 1)
        interval = slice(None) if "box" in b else duration
        new_keys = np.arange(frames)[interval]
        chart = program.chart if b.get("space", "world") == "world" else 0.0
        query = old[interval]
        xyz = sample_track(points, query, chart=chart)
        revised = dict(
            b,
            start=duration.start,
            end=duration.stop - 1,
            track=np.column_stack((new_keys, xyz)).tolist(),
        )
        for field in ("orientation", "carrier"):
            if field not in b:
                continue
            from .interaction import orientation, rotation_track

            revised[field] = rotation_track(new_keys, orientation(b[field], query))
        bindings.append(revised)
    mandatory = sorted({update(e) for e in program.events} | set(after.astype(int)))
    result = Program.fit(
        values,
        events=mandatory,
        bindings=bindings,
        detail=values.shape[1] == 63,
        tolerance=0.025,
        quantize=False,
    )
    tracks = {}
    for k, path in program.tracks.items():
        # Preserve an independent track even if it has narrow events that
        # do not meet the joint adaptive knot selection threshold.
        indices = np.array(
            sorted({update(row[0]) for row in path} | set(mandatory)), dtype=int
        )
        points = sample_track(
            path,
            old[indices],
            TRACK_WIDTH[k],
            chart=program.chart if k in WORLD_TRACKS else 0.0,
        )
        tracks[k] = np.column_stack((indices, points)).tolist()
    from .arcs import clock

    return replace(
        result, chart=program.chart, tracks=tracks, arcs=clock(program.arcs, update)
    ), old


def compose(source, locomotion, *, rotate_path=True, carry_bob=0.0):
    """Replace the translational path and leg tracks while retaining the torso and arms.

    Source and donor are already-executed, hip-centred timelines. The yaw
    offset uses the donor's change in heading, never an external style vector.
    """
    if source.shape != locomotion.shape or source.shape[1:] != (63,):
        raise ValueError("Match the two clocks with retime before composing")
    if not 0 <= carry_bob <= 1:
        raise ValueError("Invalid vertical blend")
    c = source.copy()
    c[:, :3] = locomotion[:, :3]
    c[:, 1] += carry_bob * (source[:, 1] - np.median(source[:, 1]))
    if rotate_path:
        c[:, 3] += locomotion[:, 3] - locomotion[0, 3]
    c[:, 15:21] = locomotion[:, 15:21]
    d = heading(locomotion[:, 3] - c[:, 3])
    for a, k in ((27, 6), (51, 12)):
        c[:, a : a + k] = vec(
            d[:, None], locomotion[:, a : a + k].reshape(len(c), -1, 3)
        ).reshape(len(c), k)
    return c


def lock_upper(source_local, lower_local, turn=None):
    """Preserve the actual upper body including both hands. Retain world leg rotations."""
    if source_local.shape != lower_local.shape or source_local.shape[1:] != (73, 3, 3):
        raise ValueError("Inconsistent Vicon73 layers")
    v = lower_local.copy()
    v[:, :63] = source_local[:, :63]
    if turn is not None:
        v[:, 0] = heading(np.asarray(turn)) @ v[:, 0]
    fix = tr(v[:, 0]) @ lower_local[:, 0]
    v[:, [63, 68]] = fix[:, None] @ lower_local[:, [63, 68]]
    return v


def walk_edit(
    sampler,
    source,
    source_local,
    locomotion,
    *,
    rotate_path=True,
    carry_bob=0.0,
    program=None,
    strict=True,
    **sampling,
):
    """Only use an exact layer copy when the user's edit requires it."""
    combined = compose(source, locomotion, rotate_path=rotate_path, carry_bob=carry_bob)
    predicted = sampler.generate(combined, **sampling)
    local = lock_upper(source_local, predicted, combined[:, 3] - source[:, 3])
    resolved = project(
        local, combined, sampler.rig, program, frozen_upper=True, strict=strict
    )
    return combined, predicted, resolved


def local_keys(local, rig: Rig, tracks):
    """Execute explicit local quaternion tracks for fingers.

    Each track is (frame, x, y, z, w). Missing joints fail by name. Frames
    outside a specified interval keep their unmodified rotation.
    """
    out = local.copy()
    for joint, keys in tracks.items():
        if joint not in rig.names:
            raise ValueError(f"Unavailable joint {joint}")
        idx = rig.names.index(joint)
        if not 12 < idx < 36 and not 39 < idx < 63:
            raise ValueError("Only finger channels may override the contact solve")
        data = np.asarray(keys, dtype=float)
        if (
            data.ndim != 2
            or data.shape[1] != 5
            or not len(data)
            or not np.isfinite(data).all()
        ):
            raise ValueError("Invalid local rotation track")
        t = data[:, 0]
        if (
            t[0] < 0
            or t[-1] >= len(out)
            or np.any(t != np.rint(t))
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError("Invalid key times")
        rot = Rotation.from_quat(data[:, 1:])
        a, b = int(t[0]), int(t[-1]) + 1
        if len(t) == 1:
            out[a, idx] = rot.as_matrix()[0]
        else:
            out[a:b, idx] = Slerp(t, rot)(np.arange(a, b)).as_matrix()
    return out


def resize(rig, *, leg=1.0, arm=1.0, torso=1.0, shoulders=1.0, pelvis=1.0):
    """Test independent skeletal proportions with the same hierarchy and rotations."""
    b = rig.offsets.copy()
    for ids, scale in (
        ([64, 65, 69, 70], leg),
        ([11, 12, 38, 39], arm),
        ([1, 2, 3, 4, 5], torso),
        ([10, 37], shoulders),
        ([63, 68], pelvis),
    ):
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid body scale")
        b[ids] *= scale
    return Rig(rig.names.copy(), rig.parents.copy(), b)


def share_correction(positions73, desired, weights, root_std=0.085):
    """Least-squares pelvis correction accounting for joint leverage.

    A rotational change around a joint has linearized covariance
    sigma^2 (|r|^2 I - r r^T) at a point separated by vector r. Pooling
    the four information matrices allocates effort across the limbs.
    Exact retraction to the contact geometry follows this initialization.
    """
    n = len(desired)
    eye = np.eye(3)
    lhs = np.tile(eye / root_std**2, (n, 1, 1))
    rhs = np.zeros((n, 3))
    tips = [39, 12, 70, 65]
    chain = [[36, 37, 38], [9, 10, 11], [68, 69], [63, 64]]
    for j, tip in enumerate(tips):
        end = positions73[:, tip]
        sigma = (0.105, 0.22, 0.24) if j < 2 else (0.32, 0.36)
        cov = np.tile(0.015**2 * eye, (n, 1, 1))
        for anchor, std in zip(chain[j], sigma, strict=True):
            r = end - positions73[:, anchor]
            cov += std**2 * (
                np.sum(r * r, axis=-1)[:, None, None] * eye - r[:, :, None] * r[:, None]
            )
        info = np.linalg.inv(cov) * weights[:, j, None, None]
        lhs += info
        rhs += vec(info, desired[:, j] - end)
    return np.linalg.solve(lhs, rhs[..., None])[..., 0]


def retarget(
    source,
    curves,
    program,
    canonical: Rig,
    target: Rig,
    *,
    movable=False,
    world_pins=(),
    strict=True,
    root_limit=0.14,
    balance=True,
    balance_limit=0.14,
    preserve_flexion=False,
):
    """Retarget a performance under world pins or a translatable rigid prop.

    Foot supports define the ground reference. If the prop may translate, use
    the least-squares common displacement of its handles for the same pose on
    the target body. This preserves the rigid grip and original clock. A fixed
    world constraint is never silently converted into a movable one.
    world_pins fixes the prop in world space at specific frames even when movable.
    The optional posture adjustment and final reach solver have separate
    translation budgets, balance_limit and root_limit, respectively.
    With preserve_flexion=True the arms of a two-handed box or shaft
    may use the remaining shoulder freedom to match the source bend.
    """
    if not isinstance(preserve_flexion, (bool, np.bool_)):
        raise TypeError("Expected preserve_flexion to be a boolean")
    if not program.bindings:
        raise ValueError("Provide an interaction to retarget")
    n = len(curves)
    x = canonical.positions(source.local, source.root)
    y = target.positions(source.local, source.root)
    ankles = [70, 65]
    error = x[:, ankles] - y[:, ankles]
    weights = np.exp(-(x[:, ankles, 1] - x[:, ankles, 1].min(1, keepdims=True)) / 0.04)
    shift = (error * weights[..., None]).sum(1) / weights.sum(1, keepdims=True)
    shift = smooth(shift, 1.5)
    new_root = source.root + shift
    y += shift[:, None]
    world, actor = constraints(program)
    if actor.any():
        raise ValueError("This operation expects world-space handles")
    desired = positions(curves)
    grip = world[:, :2]
    # Projection to a common translation minimizes sum of squared wrist corrections.
    translation = np.zeros((n, 3))
    pinned = np.zeros(n, bool)
    for t in world_pins:
        if not isinstance(t, (int, np.integer)) or not 0 <= t < n:
            raise ValueError("World pins must be frame indices")
        pinned[t] = True
    gap = None
    if movable and grip.any():
        indices = np.flatnonzero(grip.any(1))
        d = ((y[:, [39, 12]] - desired[:, :2]) * grip[..., None]).sum(1)
        d /= np.maximum(1, grip.sum(1))[:, None]
        translation = interpolate(indices, d[indices], np.arange(n))
        from .shaft_clearance import geometry as shaft
        from .surface import geometry

        box = geometry(program)
        tool = shaft(program)
        if box is not None:
            gap = box.gap
        elif tool is not None:
            end, head, r, h = tool
            gap = np.minimum(end[:, 1] - r, head[:, 1] - h)
        if gap is not None:
            pinned |= gap <= 0.0005
        if pinned.any():
            # The free flight follows the target body. Smooth the correction
            # rather than the action, leaving its impact frame and velocity cues intact.
            translation = fair(
                translation, np.zeros_like(translation), pinned, 240.0, relative=False
            )
            if gap is not None:
                # Retain a clearance reserve before impact and over the feet.
                if box is not None:
                    # Suppress horizontal changes near a placement. Its original
                    # ground path has already been cleared against the feet.
                    lift = ((gap - 0.025) / 0.125).clip(0, 1)
                    translation[:, ::2] *= (lift * lift * (3 - 2 * lift))[:, None]
                space = (gap - (0.068 if box is not None else 0.003)).clip(0)
                room = 0.78 * space**2 / (space + 0.024)
                # Smooth lower bound. Use the unconstrained arc away from it.
                for _ in range(4):
                    translation[:, 1] = np.maximum(translation[:, 1], -room)
                    translation[:, 1] = smooth(translation[:, 1], 1.35)
                    translation[pinned, 1] = 0.0
                translation[:, 1] = np.maximum(translation[:, 1], -room)
            translation[pinned] = 0

    if not (
        np.isfinite([root_limit, balance_limit]).all()
        and min(root_limit, balance_limit) >= 0
    ):
        raise ValueError("Invalid pelvis displacement budget")

    def solve(delta, fixed=False):
        return _perform_retarget(
            source,
            curves,
            program,
            target,
            world,
            desired,
            y,
            new_root,
            delta,
            root_limit,
            balance_limit,
            balance and (fixed or not movable or pinned.any()),
        )

    selected = solve(translation)
    if gap is not None and np.any(translation):
        from .path import choose_path, smooth_displacement

        vector = box.center if box is not None else head
        arc = smooth_displacement(translation, pinned, gap=gap, crate=box is not None)
        # Keep a single candidate throughout. Switching per frame can cause
        # discontinuities even if both paths respect every binding.
        options = [selected, solve(np.zeros_like(translation), fixed=True)]
        if not np.allclose(arc, translation, rtol=0, atol=1e-8):
            options.append(solve(arc))
        selected = choose_path(source, target, vector, gap, options, strict=strict)
    if preserve_flexion and not any(
        row[1] != 255 or row[2] != 255 for rows in program.arcs.values() for row in rows
    ):
        from .arm_posture import preserve_flexion as adjust

        selected = (
            adjust(source, curves, program, canonical, target, *selected),
            selected[1],
        )
    if strict:
        selected[0].check()
    return selected


def _perform_retarget(
    source,
    curves,
    program,
    target,
    world,
    goals,
    y,
    root,
    translation,
    root_limit,
    balance_limit,
    balance,
):
    n = len(curves)
    grip = world[:, :2]
    new_root = root.copy()
    c = curves.copy()
    c[:, :3] = new_root
    desired = goals.copy()
    desired[:, :2] += translation[:, None]
    if balance and grip.any():
        importance = (world | source.support).astype(float)
        offset = share_correction(y, desired, importance)
        if any("box" in a for a in program.bindings):
            # The side faces constrain the *approach* of the forearm. Near
            # straight arms may reach the marker through the box. Reserve
            # enough arm length for the elbow to swing around the corner.
            base = y[:, [37, 10]]
            reach = np.linalg.norm(target.offsets[[38, 11]], axis=-1) + np.linalg.norm(
                target.offsets[[39, 12]], axis=-1
            )
            for _ in range(5):
                delta = desired[:, :2] - base - offset[:, None]
                dist = np.linalg.norm(delta, axis=-1)
                move = (dist - (reach - 0.024)).clip(0) * grip
                step = delta * (move / dist.clip(1e-7))[:, :, None]
                offset += smooth(
                    step.sum(1) / np.maximum(1, (move > 0).sum(1))[:, None], 1.8
                )
        offset *= np.minimum(
            1.0, balance_limit / np.maximum(np.linalg.norm(offset, axis=-1), 1e-8)
        )[:, None]
        supported = grip.any(-1)
        idx = np.flatnonzero(supported)
        spread = (
            interpolate(idx, offset[idx], np.arange(n))
            * fade(supported, window=10)[:, None]
        )
        new_root += smooth(spread, 1.8)
        c[:, :3] = new_root
    c[:, 9:15] = vec(
        tr(heading(c[:, 3]))[:, None], desired[:, :2] - new_root[:, None]
    ).reshape(n, -1)
    # Keep explicit contacts exact. The wrist tracks outside contact may follow
    # the performer, and unplanted feet may reflect the new leg length.
    rotations = source.local
    if any(b.get("palm_support") for b in program.bindings):
        # Repeated local/world conversions amplify the float32 error in
        # the shoulder chain at each retarget. Start from an orthogonal pose.
        from .kinematics import from_six, six

        rotations = from_six(six(rotations).astype(float))
    result = project(
        rotations,
        c,
        target,
        program,
        root_limit=root_limit,
        soft=0.0,
        strict=False,
        prop_offset=translation,
    )
    return result, translation


def replace_gait(source, locomotion):
    """Edit a straight path without resampling independent upper-body curves.

    Both clocks and coordinate charts must agree. The source supplies all
    body rotations and both wrists. The donor supplies root translation and
    both ankle paths. Exact world bindings remain an explicit separate edit.
    """
    from copy import deepcopy

    from .program import CORE_TRACKS

    if source.frames != locomotion.frames or source.chart != locomotion.chart:
        raise ValueError("Match timelines and interpolation charts first")
    for obj in (source, locomotion):
        if obj.bindings or set(obj.tracks) != set(CORE_TRACKS):
            raise ValueError("Expected unbound independent core tracks")
    from .arcs import combine

    tracks = deepcopy(source.tracks)
    for k in ("root", "Lfoot", "Rfoot"):
        tracks[k] = deepcopy(locomotion.tracks[k])
    return Program.independent(
        source.frames,
        tracks,
        events=sorted(set(source.events) | set(locomotion.events)),
        chart=source.chart,
        arcs=combine(source.arcs, locomotion.arcs),
    )
