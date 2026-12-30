"""Optional, deterministic cleanup of knee extension impulses after projection.

The default keeps the root and upper body bitwise fixed. A small optional
pelvis displacement permits correction even during a double support phase.
The network and all program tracks stay unchanged.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np

from ._leg_swing import relax_swing, rotation_speed
from ._pelvis import Event
from .adapt import constraints
from .interaction import errors
from .kinematics import BASES, BENDS, BODY73, TIPS, norm, to_global, tr, vec
from .program import CORE, CORE_TRACKS, WIDTH, observed, positions

_FIXED = np.r_[4:63, 65:68, 70:73]
_BLOCK = 512


def _diagnose(out, curves, rig):
    """Compare against the original program throughout, including across block edges."""
    y, x, original = out.local, out.root, curves.astype(float, copy=False)
    req, hold = out.required, out.support

    def mm(v):
        return 1000.0 * norm(v)

    def average(a):
        return float(np.mean(a))

    def peak(a):
        return float(a.max(initial=0.0))

    def derivative(x, j=3):
        return mm(np.diff(x, n=j, axis=0))

    spin = np.rad2deg(rotation_speed(y.astype(float)))
    c = observed(to_global(y[:, BODY73]), x, rig.body)
    rv = rig.positions(y, x)
    z = rv[:, BODY73]
    d = positions(original)
    diff = mm(z[:, TIPS] - d)
    # Keep pitch and twist separate from wrist errors in world and yaw coordinates.
    local = mm((c[:, 9:15] - original[:, 9:15]).reshape(-1, 2, 3))
    p = np.rad2deg((c[:, 3:9] - original[:, 3:9] + np.pi) % (2.0 * np.pi) - np.pi)
    length = norm(z[:, BASES[2:]] - z[:, TIPS[2:]])
    a = norm(rig.body[BENDS[2:]])
    b = norm(rig.body[TIPS[2:]])
    knees = np.rad2deg(
        np.arccos(np.clip((length * length - a * a - b * b) / (2 * a * b), -1.0, 1.0))
    )
    knee_speed = abs(np.diff(knees, axis=0))
    knee_jerk = abs(np.diff(knees, n=3, axis=0))
    a3 = derivative(z)
    r3 = derivative(x)
    vv = mm(np.diff(z[:, TIPS, :], axis=0)) * 30.0
    locked = (hold[1:] & hold[:-1]) | (req[1:] & req[:-1])
    # For static plants only. A moving object's track must not be treated as foot sliding.
    valid = locked & (mm(np.diff(d, axis=0)) < 0.01)
    arm = mm(np.diff(z[:, TIPS[:2]] - d[:, :2], axis=0))
    v = mm(np.diff(z[:, TIPS[2:]] - d[:, 2:], axis=0))
    return {
        "knee_v": average(knee_speed),
        "knee_v_peak": peak(knee_speed),
        "knee_d3": average(knee_jerk),
        "knee_d3_peak": peak(knee_jerk),
        "root": average(mm(x - original[:, :3])),
        "root_max": peak(mm(x - original[:, :3])),
        "root_step": average(derivative(x, 1)),
        "root_d3": average(r3),
        "root_d3_peak": peak(r3),
        "pose": average(abs(p)),
        "pose_max": peak(abs(p)),
        "wrist": average(diff[:, :2]),
        "wrist_max": peak(diff[:, :2]),
        "arm_local": average(local),
        "arm_peak": peak(local),
        "ankle": average(diff[:, 2:]),
        "ankle_max": peak(diff[:, 2:]),
        "arm_v": average(arm),
        "leg_v": average(v),
        "body_d3": average(a3),
        "body_d3_peak": peak(a3),
        "knee_xyz": average(a3[:, BENDS[2:]]),
        "elbow_xyz": average(a3[:, BENDS[:2]]),
        "grip": peak(diff[req]),
        "floor": max(0.0, -float(rv[:, :, 1].min())) * 1000.0,
        "slide": average(vv[valid]) if valid.any() else 0.0,
        "body99": float(np.quantile(spin[:, BODY73], 0.99)),
        "spin99": float(np.quantile(spin, 0.99)),
        "spin": peak(spin),
        "spin_legs": peak(spin[:, 63:]),
    }


def _protected(before, after):
    # Units are millimetres, degrees, and mm/s for static plants. These
    # tolerances accommodate roundoff when local rotations are stored in fp32.
    return all(
        after[k] <= v + (0.006 if k == "slide" else 0.002) for k, v in before.items()
    )


def _piece(p, lo=0, hi=None):
    # Include every optional diagnostic. Do not mutate a source animation or a view into it.
    return replace(
        p,
        **{k: v[lo:hi].copy() for k, v in vars(p).items() if isinstance(v, np.ndarray)},
    )


def _solve_event(p, curves, rig, allowed, budget):
    base = _diagnose(p, curves, rig)
    if (
        budget <= 0
        or base["knee_d3_peak"] < 5.0
        or base["root_max"] < 0.2
        or not allowed.any()
    ):
        return p
    fixed = rig.positions(p.local.astype(float), p.root)[:, _FIXED]
    current = p
    peak = base["knee_d3_peak"]
    for _ in range(3):
        best = peak
        chosen = None

        def proposals(state):
            for width in (2, 5):
                event = Event(
                    state.local,
                    state.root,
                    rig,
                    curves,
                    width=width,
                    limit=min(5.9, budget),
                    free=allowed,
                )
                if width == 2:
                    yield event.isolated()
                yield event.solve()

        for candidate in proposals(current):
            if candidate is None:
                continue
            y, r = candidate
            if not np.isfinite(y).all() or not np.isfinite(r).all():
                continue
            if 1000.0 * norm(r - p.root).max() > budget:
                continue
            x = rig.positions(y.astype(float), r)
            if x[:, :, 1].min() < -5.0e-7 or norm(x[:, _FIXED] - fixed).max() > 2.0e-6:
                continue
            out = replace(
                p, root=r, local=y, residual=norm(x[:, BODY73[TIPS]] - p.goals)
            )
            if out.residual[p.required].max(initial=0) > 0.001:
                continue
            scores = _diagnose(out, curves, rig)
            val = scores["knee_d3_peak"]
            if val < best - 0.01 and _protected(base, scores):
                best, chosen = val, out
                if best <= 0.70 * peak:
                    break
        if chosen is None:
            break
        current, peak = chosen, best
        if peak < 5.0:
            break
    return current


def _candidate(source, rig, curves, free, budget):
    output = _piece(source)
    changed = False
    # A read-only halo contains the complete third differences at every cut.
    # Restrict the nonlinear program even for arbitrarily long takes.
    n = len(curves)
    parts = max(1, (n + _BLOCK - 1) // _BLOCK)
    cuts = np.linspace(0, n, parts + 1, dtype=int)
    for a, b in itertools.pairwise(cuts):
        lo, hi = max(0, a - 4), min(n, b + 4)
        take = _piece(output, lo, hi)
        part = curves[lo:hi]
        active = (np.arange(lo, hi) >= a) & (np.arange(lo, hi) < b)
        take.support[~active, 2:] = True
        touched = relax_swing(take, rig)
        # Temporary locks are only a boundary condition. Restore physical contacts.
        take.support[:] = source.support[lo:hi]
        adjusted = _solve_event(take, part, rig, active & free[lo:hi], budget)
        if touched or adjusted is not take:
            changed = True
            for key in ("local", "root", "residual"):
                getattr(output, key)[a:b] = getattr(adjusted, key)[a - lo : b - lo]
    return output if changed else None


def _collision(program, rig, x):
    from .shaft_clearance import gaps
    from .shaft_clearance import geometry as shaft
    from .surface import geometry as box
    from .surface import touch

    tool = shaft(program)
    if tool is not None and np.any(gaps(x, tool) < -1.0e-5):
        return True
    scene = box(program)
    if scene is not None:
        local = vec(tr(scene.rotation[:, None]), x - scene.center[:, None])
        if touch(local[:, rig.parents[1:]], local[:, 1:], scene.extent).any():
            return True
    return False


def _certify(old, p, rig, program, curves, free, budget):
    if p is None:
        return None
    x = rig.positions(p.local.astype(float), p.root)
    ref = rig.positions(old.local.astype(float), old.root)
    if not np.isfinite(x).all() or x[:, :, 1].min() < min(
        -5.0e-7, ref[:, :, 1].min() - 1.0e-8
    ):
        return None
    delta = norm(x - ref)
    if delta[:, 4:63].max() > 2.0e-6 or norm(p.root - old.root).max() * 1000.0 > budget:
        return None
    if not np.array_equal(p.root[~free], old.root[~free]):
        return None
    if not np.array_equal(p.local[:, 0], old.local[:, 0]) or not np.array_equal(
        p.local[:, 5:63], old.local[:, 5:63]
    ):
        return None
    if not budget and not np.array_equal(p.local[:, :63], old.local[:, :63]):
        return None
    for j in range(2, 4):
        fixed = p.required[:, j] | p.support[:, j]
        m = BODY73[TIPS[j]]
        if delta[fixed, m : m + 3].max(initial=0) > 2.0e-6:
            return None
    if _collision(program, rig, x):
        return None
    p.residual = norm(x[:, BODY73[TIPS]] - p.goals)
    active = p.required | p.support
    if np.any(p.residual[active] > old.residual[active] + 2.0e-6):
        return None
    if p.marker_error is not None or any("orientation" in b for b in program.bindings):
        p.marker_error, p.angle_error = errors(p, rig, curves, program)
    try:
        p.check()
    except ValueError:
        return None
    if not _protected(_diagnose(old, curves, rig), _diagnose(p, curves, rig)):
        return None
    return p


def ease(animation, *, pelvis_mm=0.0):
    """Return an Animation with reduced knee impulses where a safe correction exists.

    By default only unbound swing legs can move. A budget of up to six
    millimetres allows a lower-spine rotation around a stationary chest.
    Actor-relative bindings exclude pelvis motion. Optional joint tracks
    take precedence over easing. This offline pass preserves the original
    program, raw prediction and every explicit contact interval.
    """
    if (
        not np.isscalar(pelvis_mm)
        or isinstance(pelvis_mm, (str, bytes, bool, np.bool_))
        or not np.isrealobj(pelvis_mm)
        or not 0.0 <= pelvis_mm <= 6.0
    ):
        raise ValueError("pelvis_mm must be a number in [0, 6]")
    p = animation.final.check()
    rig = animation.rig
    curves = animation.curves
    program = animation.program
    n = len(p.root)
    if (
        program.frames != n
        or curves.shape not in ((n, CORE), (n, WIDTH))
        or p.local.shape != (n, 73, 3, 3)
    ):
        raise ValueError("Program, pose and control lengths must match")
    if not all(
        np.isfinite(z).all() for z in (p.root, p.local, p.goals, p.residual, curves)
    ):
        raise ValueError("Non-finite animation")
    if n < 5 or curves[:, CORE:].any() or not set(program.tracks).issubset(CORE_TRACKS):
        return animation
    _, relative = constraints(program)
    free = ~relative.any(1)
    for budget in (float(pelvis_mm), 0.0) if pelvis_mm else (0.0,):
        trial = _candidate(p, rig, curves, free, budget)
        out = _certify(p, trial, rig, program, curves, free, budget)
        if out is not None:
            return replace(animation, final=out)
    return animation
