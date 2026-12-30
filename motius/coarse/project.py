"""Kinematic task bindings. The network never sees an annotation confidence or rig token."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, maximum_filter1d

from .continuity import (
    ease_rotation,
    feasible_pole,
    floor_tuck,
    ground_hands,
    orthogonalize,
    relax_limb,
    smooth_ends,
    smooth_limb_twist,
    transport_pole,
    tuck,
)
from .ground import Ground
from .kinematics import (
    BASES,
    BENDS,
    BODY73,
    FPS,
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
from .program import (
    CORE,
    CORE_TRACKS,
    EFFECTORS,
    POLES,
    WIDTH,
    Program,
    positions,
    sample_track,
)
from .sole import above_plane as _above_plane
from .sole import settle


@dataclass
class Result:
    root: np.ndarray
    local: np.ndarray
    goals: np.ndarray
    required: np.ndarray
    support: np.ndarray
    residual: np.ndarray
    marker_error: np.ndarray | None = None
    angle_error: np.ndarray | None = None
    grip_penetration: float = 0.0
    surface_hits: int = 0

    def check(self, tolerance=0.001):
        bad = np.argwhere(self.required & (self.residual > tolerance))
        if len(bad):
            frame, joint = bad[0]
            raise ValueError(
                f"Unreachable binding at frame {frame}, {EFFECTORS[joint]}, "
                f"residual={self.residual[frame, joint]:.6f} m"
            )
        if self.marker_error is not None and self.marker_error.max() > tolerance:
            raise ValueError("Infeasible contact marker")
        if self.angle_error is not None and self.angle_error.max() > np.radians(0.1):
            raise ValueError("Infeasible grip orientation")
        if self.surface_hits:
            raise ValueError(f"Unresolved surface collisions ({self.surface_hits})")
        if self.grip_penetration > tolerance:
            raise ValueError("Explicit grip conflicts with the ground plane")
        return self


def runs(active):
    starts, ends = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2).T
    return zip(starts, ends)


def planted(tips, height=0.115, speed=0.045, duration=3):
    """Conservative stationary ankle detection. No object trajectories are inferred."""
    # The same stored 0.115 m is just above the Python float threshold
    # after a float32 request is promoted for IK. Measure and solve in
    # the same precision with a 0.1 micrometre tolerance on displacements.
    tips = np.asarray(tips, dtype=np.float64)
    tolerance = 1e-7
    mask = np.zeros(tips.shape[:2], bool)
    goals = tips.copy()
    for j in (2, 3):
        x = tips[:, j]
        distance = norm(np.diff(x, axis=0)) * FPS
        still = (
            np.minimum(np.r_[np.inf, distance], np.r_[distance, np.inf])
            <= speed + tolerance * FPS
        )
        for a, b in runs(still & (x[:, 1] <= height + tolerance)):
            if b - a < duration:
                continue
            center = np.median(x[a:b], axis=0)
            if norm(x[a:b] - center).max() <= 0.012 + tolerance:
                goals[a:b, j] = center
                mask[a:b, j] = True
    return goals, mask


def smooth(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest") if sigma else x.copy()


def fade(mask, window=6):
    if not mask.any():
        return np.zeros(len(mask))
    d = distance_transform_edt(~mask)
    u = (1 - d / (window + 1)).clip(0, 1)
    return u * u * (3 - 2 * u)


def _root_delta(x, bones, target, required, cap, minimum=None):
    # The feasible pelvis translations form an intersection of balls. Use
    # shoulder-to-wrist reach here; clavicles can rotate before the arm IK.
    centers = target - x[:, [12, 8, 20, 16]]
    reach = norm(bones[BENDS]) + norm(bones[TIPS])
    reach[:2] += norm(bones[BASES[:2]])
    # Leave slight knee flexion at an otherwise singular straight stance.
    radius = reach - np.array([0.00005, 0.00005, 0.002, 0.002])
    delta = np.zeros_like(x[:, 0])
    for turn in range(24):
        if minimum is not None:
            delta[:, 1] = np.maximum(delta[:, 1], minimum)
        for j in [2, 3, 0, 1]:
            if not required[:, j].any():
                continue
            d = centers[:, j] - delta
            move = np.maximum(0, norm(d) - radius[j]) * required[:, j]
            delta += unit(d) * move[:, None]
        delta *= np.minimum(1.0, cap / np.maximum(1e-9, norm(delta)))[:, None]
        if turn < 12:
            delta = smooth(delta, 1.7)
    return delta


def _lift_bound(g, x, rig):
    crown = x[:, 7] + vec(g[:, 7], rig.offsets[8])
    low = np.minimum(x[:, [*range(10), 12, 13, 16, 20], 1].min(1), crown[:, 1])
    need = np.maximum(0.0, 0.009 - low)
    return np.maximum(need, smooth(need, 2.0)) - np.maximum(0.0, low - 0.009)


def _palm_floor(g, x, root, rig, goals, pinned, limit, delta):
    """Use a small spine turn when spread hands would pull the hips underground."""
    from .continuity import matrix

    b = rig.body
    reach = norm(b[BENDS]) + norm(b[TIPS])
    reach[:2] += norm(b[BASES[:2]])

    def residual(z, d, minimum):
        radius = norm(goals - z[:, [12, 8, 20, 16]] - d[:, None])
        return np.maximum(minimum - d[:, 1], ((radius - reach) * pinned).max(-1))

    minimum = _lift_bound(g, x, rig)
    fail = residual(x, delta, minimum) > 1.0e-5
    if fail.any():
        # Keep the upper and lower body poses internally coherent. Test
        # the whole interval, including floor and feet, before accepting.
        weight = smooth(maximum_filter1d(fail.astype(float), 7), 1.65)
        axis = unit(np.cross(x[:, 4] - x[:, 1], [0.0, -1.0, 0.0]))
        for angle in (3.0, 6.0, 10.0, 15.0, 22.0):
            turn = matrix(axis * (np.radians(angle) * weight)[:, None])
            trial = g.copy()
            trial[:, 1:16] = turn[:, None] @ g[:, 1:16]
            pos = fk(trial, b, root)
            bound = _lift_bound(trial, pos, rig)
            shift = _root_delta(pos, b, goals, pinned, limit, bound)
            if residual(pos, shift, bound).max() <= 1.0e-5:
                return trial, pos, shift, bound
    return g, x, delta, minimum


def _clavicle(g, x, b, j, goal, reserve=None):
    base = BASES[j]
    shoulder = base - 1
    a = x[:, shoulder]
    direction = unit(goal - a)
    v = unit(x[:, base] - a)
    pole = v - (v * direction).sum(-1, keepdims=True) * direction
    d = norm(goal - a)
    arm = norm(b[base + 1]) + norm(b[base + 2]) - 0.00002
    r = norm(b[base])
    if reserve is not None:
        # Avoid the full-extension singularity by engaging the clavicle
        # first. Keep all of its reach available for distant targets.
        arm = np.minimum(arm, np.maximum(arm - reserve, np.abs(d - r) + 0.00002))
    cosine = (d * d + r * r - arm * arm) / np.maximum(2 * d * r, 1e-9)
    c = np.maximum((direction * v).sum(-1), cosine).clip(-1, 1)
    out = c[:, None] * direction + np.sqrt(np.maximum(0, 1 - c * c))[:, None] * unit(
        pole
    )
    g[:, shoulder] = shortest_arc(v, out) @ g[:, shoulder]
    x[:, base] = a + vec(g[:, shoulder], b[base])


def _two_bone(g, x, b, j, target, guide, weight, floor, continuity):
    base, joint, tip = BASES[j], BENDS[j], TIPS[j]
    start = x[:, base]
    a, c = norm(b[joint]), norm(b[tip])
    raw = norm(target - start)
    d = np.clip(raw, abs(a - c) + 0.00001, a + c - 0.00001)
    direction = unit(target - start)
    direction = np.where((raw < 0.000001)[:, None], unit(x[:, tip] - start), direction)
    old = vec(g[:, base], b[joint])
    # Near straight legs, use neighbouring bend directions rather than
    # allowing a tiny angular error to flip the elbow or knee by 180 degrees.
    prior = old - (old * direction).sum(-1, keepdims=True) * direction
    hint = guide - (guide * direction).sum(-1, keepdims=True) * direction
    # A weighted Euclidean average of two opposite, different-length poles
    # can cross zero although both directions are smooth. Blend unit poles.
    # The model already observes bend tracks. Do not override its branch
    # choice when the supplied pole is on the far side of the limb.
    has_hint = (weight > 0) & (norm(hint) > 0.008)[:, None]
    mixture = unit(prior) * (1 - weight) + unit(hint) * weight
    pole = np.where(has_hint, unit(mixture) * norm(hint)[:, None], prior)
    length = norm(pole)
    blended = smooth(unit(pole) * np.minimum(1, length[:, None] / 0.03), 1.25)
    strength = np.clip(1 - length[:, None] / 0.1, 0, 1)
    pole = unit(pole) * (1 - strength) + blended * strength
    pole -= (pole * direction).sum(-1, keepdims=True) * direction
    fallback = np.cross(direction, np.eye(3)[np.argmin(abs(direction), -1)])
    pole = unit(np.where((norm(pole) < 1e-7)[:, None], fallback, pole))
    if continuity:
        pole = transport_pole(pole, direction)
    u = (d * d + a * a - c * c) / (2 * d)
    height = np.sqrt(np.maximum(0, a * a - u * u))
    if floor:
        center = start + u[:, None] * direction
        pole = feasible_pole(pole, direction, center, height, x[:, joint])
    first = direction * u[:, None] + pole * height[:, None]
    second = direction * d[:, None] - first
    g[:, base] = shortest_arc(old, first) @ g[:, base]
    g[:, joint] = shortest_arc(vec(g[:, joint], b[tip]), second) @ g[:, joint]


def corrective_weight(current, goal, base, length):
    """Limit large *avoidable* excursions in the endpoint residual.

    An unreachable goal cannot be evidence of a discontinuous prediction.
    Subtract the distance to the reach envelope before detecting outliers.
    Spread the response over neighboring frames, keeping ordinary changes free.
    """
    radius = norm(goal - base)
    excess = np.maximum(0.0, radius - length)
    avoidable = np.maximum(0.0, norm(current - goal) - excess)
    if avoidable.max() < 0.033:
        return np.zeros(len(current))
    # Detect a local failure, not a smooth deviation from an imperfect sketch.
    residual = current - goal
    impulse = norm(residual - smooth(residual, 2.0))
    peak = np.minimum(avoidable, 2.5 * impulse)
    gate = np.clip((peak - 0.033) / 0.08, 0.0, 1.0)
    gate = gate * gate * (3.0 - 2.0 * gate)
    return 0.93 * smooth(maximum_filter1d(gate, 5, mode="nearest"), 1.15)


def _stable_chain(reference, adjusted, rig, altered):
    """Use an adjusted chain only if contact, speed and smoothness are protected.

    Whole-chain selection keeps constant bone lengths and never switches
    between IK branches midway through a swing. The four chains share the
    same root and trunk, so each decision is independent.
    """
    if not np.array_equal(reference.root, adjusted.root):
        raise ValueError("Expected the same root for the two projections")
    a, b = reference.local, adjusted.local
    pa = rig.positions(a, reference.root)
    pb = rig.positions(b, adjusted.root)
    chains = ((36, 40), (9, 13), (68, 72), (63, 67))

    def costs(v, xyz, lo, hi):
        r = v[:, lo:hi]
        cosine = (np.sum(r[1:] * r[:-1], axis=(-1, -2)) - 1) * 0.5
        smooth = norm(np.diff(xyz[:, lo:hi], n=3, axis=0)).sum()
        return np.arccos(cosine.clip(-1, 1)).max(initial=0), smooth

    for j in altered:
        lo, hi = chains[j]
        end = (63, 36, 73, 68)[j]
        av, aj = costs(a, pa, lo, hi)
        bv, bj = costs(b, pb, lo, hi)
        worse = (
            bv > av + 1e-4
            or bj > aj + 1.0e-5
            or adjusted.residual[:, j].mean() > reference.residual[:, j].mean() + 1e-7
            or pb[:, lo:end, 1].min() < min(0.0, pa[:, lo:end, 1].min()) - 1e-6
        )
        if worse:
            b[:, lo:hi] = a[:, lo:hi]
            adjusted.residual[:, j] = reference.residual[:, j]
    return adjusted


def _free_arms(output, rig, floor):
    """Leave every bound wrist and all other chains bitwise intact."""
    from .continuity import soften_fold

    action = output.local
    full = None
    for j in range(2):
        base, tip = BASES[j], TIPS[j]
        idx = BODY73[base : tip + 1]
        rot = action[:, idx].astype(float)
        cosine = (np.sum(rot[1:] * rot[:-1], axis=(-1, -2)) - 1) * 0.5
        if not (cosine < np.cos(np.radians(48))).any():
            continue
        if full is None:
            g = to_global(orthogonalize(action[:, BODY73]))
            full = rig.positions(action, output.root)
        lo, hi = ((39, 63), (12, 36))[j]
        allowance = np.maximum(0.043, full[:, lo, 1] - full[:, lo:hi, 1].min(1) + 0.002)
        result = soften_fold(
            g[:, base - 1],
            g[:, base : tip + 1],
            rig.body[base + 1 : tip + 1],
            full[:, idx[0]],
            output.goals[:, j],
            ~output.required[:, j],
            allowance,
            floor,
        )
        if result is None:
            continue
        use, *local = result
        for k, value in zip(idx, local):
            action[use, k] = orthogonalize(value[use])
        final = rig.positions(action[use], output.root[use])[:, lo]
        output.residual[use, j] = norm(final - output.goals[use, j])


def project(
    local,
    curves,
    rig: Rig,
    program: Program | None = None,
    *,
    auto_support=True,
    root_limit=0.14,
    soft=0.18,
    floor=True,
    strict=False,
    frozen_upper=False,
    continuity=True,
    guard=True,
    frozen_digits=False,
    prop_offset=None,
    reach=False,
    turn_prior=None,
    support_repair=0.0,
):
    """Resolve only executable constraints exactly; leave ordinary trajectory points soft.

    The result carries a residual for every frame. strict=True rejects violations
    instead of stretching bones or silently moving a prescribed contact.
    """
    if (
        isinstance(support_repair, (bool, np.bool_))
        or not isinstance(support_repair, (int, float, np.integer, np.floating))
        or not np.isfinite(support_repair)
        or support_repair < 0.0
    ):
        raise ValueError("Expected a nonnegative support repair limit in metres")
    if reach not in (False, True, "all"):
        raise ValueError("Expected a boolean or 'all' for reach")
    if not 0 <= soft <= 1 or root_limit < 0:
        raise ValueError("Invalid projection parameters")
    n = len(curves)
    if local.shape != (n, 73, 3, 3) or (program is not None and n != program.frames):
        raise ValueError("Inconsistent articulated timeline")
    if program is not None:
        for bind in program.bindings:
            if bind.get("toe_support"):
                toe = TIPS[EFFECTORS.index(bind["joint"])] + 1
                if not np.allclose(
                    rig.body[toe], bind["marker"], rtol=0.0, atol=1.0e-6
                ):
                    raise ValueError("Compile the toe roll for the target skeleton")
    if curves.shape == (n, CORE):
        curves = np.pad(curves, ((0, 0), (0, WIDTH - CORE)))
    elif curves.shape != (n, WIDTH):
        raise ValueError("Expected core or full executable curves")
    dy = None
    if isinstance(floor, Ground):
        active = floor.active(n, program)
        if not active.any():
            auto_support = False
        elif not active.all():
            curves, dy, prop_offset = floor.lift(
                curves, rig, program, active, root_limit, prop_offset
            )
        floor = bool(active.any())
    original = local[:, BODY73].astype(np.float64)
    g = to_global(orthogonalize(original))
    root = curves[:, :3].astype(np.float64)
    b = rig.body.astype(np.float64)
    x = fk(g, b, root)
    intended = positions(curves).astype(np.float64)
    goals, support = (
        planted(intended) if auto_support else (intended.copy(), np.zeros((n, 4), bool))
    )
    required = np.zeros_like(support)
    relative = np.zeros_like(support)
    if program is not None:
        for bind in program.bindings:
            j = EFFECTORS.index(bind["joint"])
            span = slice(bind["start"], bind["end"] + 1)
            required[span, j] = True
            relative[span, j] = bind.get("space", "world") == "actor"
            support[span, j] = False
            goals[span, j] = intended[span, j]
    if frozen_upper and required[:, :2].any():
        raise ValueError("Cannot bind wrists and freeze upper body simultaneously")
    hard = required | support
    pinned = hard & ~relative
    minimum = None
    if floor:
        if not frozen_upper:
            tuck(g, x, rig, curves[:, 33:39].any(-1))
            floor_tuck(g, x, rig, curves[:, 33:39].any(-1), root_limit)
        crown = x[:, 7] + vec(g[:, 7], rig.offsets[8])
        low = np.minimum(x[:, [*range(10), 12, 13, 16, 20], 1].min(1), crown[:, 1])
        if low.min() < 0.009:
            need = np.maximum(0.0, 0.009 - low)
            minimum = np.maximum(need, smooth(need, 2.0)) - np.maximum(0.0, low - 0.009)
    delta = _root_delta(x, b, goals, pinned, root_limit, minimum)
    if (
        floor
        and program is not None
        and any(bind.get("palm_support") for bind in program.bindings)
    ):
        g, x, delta, minimum = _palm_floor(
            g, x, root, rig, goals, pinned, root_limit, delta
        )
    # Spread necessary contact corrections into nearby free frames.
    active = pinned.any(-1)
    if minimum is not None:
        active |= minimum > 0.0
    if active.any():
        near = distance_transform_edt(
            ~active, return_distances=False, return_indices=True
        )[0]
        extra = delta[near] * fade(active)[:, None]
        delta[~active] = extra[~active]
    root += delta
    x += delta[:, None]
    goals += delta[:, None] * relative[..., None]
    auth = heading(curves[:, 3].astype(float))
    guides = curves[:, 21:33].reshape(n, 4, 3)
    altered = []
    for j in range(4):
        if frozen_upper and j < 2:
            continue
        # Even a completely free arm may hit the ground after a leg or
        # shoulder length change. Do not skip its height inequality.
        if (
            soft == 0.0
            and not hard[:, j].any()
            and (not floor or (j < 2 and x[:, TIPS[j], 1].min() >= 0.043))
        ):
            continue
        tip = TIPS[j]
        w = soft + (1 - soft) * fade(hard[:, j])
        if soft and continuity and guard:
            length = norm(b[BENDS[j]]) + norm(b[tip])
            adjust = corrective_weight(x[:, tip], goals[:, j], x[:, BASES[j]], length)
            if np.any(adjust * (1 - w) > 1e-6):
                altered.append(j)
                w += (1 - w) * adjust
        target = x[:, tip] + w[:, None] * (goals[:, j] - x[:, tip])
        if floor:
            target[:, 1] = np.where(
                hard[:, j], target[:, 1], np.maximum(target[:, 1], 0.043)
            )
        if j < 2:
            reserve = None
            if program is not None:
                wrap_mask = np.zeros(n, bool)
                for binding in program.bindings:
                    if (
                        binding["joint"] == EFFECTORS[j]
                        and "cylinder_radius" in binding
                    ):
                        wrap_mask[binding["start"] : binding["end"] + 1] = True
                if wrap_mask.any():
                    reserve = 0.008 * fade(wrap_mask)
            _clavicle(g, x, b, j, target, reserve)
            if floor:
                from .fold import unfold

                unfold(g, x, b, BASES[j], target)
        guide = root + vec(auth, guides[:, j]) - x[:, BASES[j]]
        use = 0.20 * (norm(guides[:, j]) > 0)[:, None]
        if (
            program is not None
            and j < 2
            and POLES[j] in program.tracks
            and not use.any()
        ):
            # Position relative to the actor gives a ray from the actual
            # shoulder. Use only its direction in the elbow swivel plane.
            points = sample_track(program.tracks[POLES[j]], np.arange(n))
            guide = root + vec(auth, points) - x[:, BASES[j]]
            ray = unit(target - x[:, BASES[j]])
            side = guide - (guide * ray).sum(-1, keepdims=True) * ray
            prior = vec(g[:, BASES[j]], b[BENDS[j]])
            prior -= (prior * ray).sum(-1, keepdims=True) * ray
            # Bound the change and fade near singular directions. A long
            # pole is no more authoritative than a short one.
            turn = (unit(side) * unit(prior)).sum(-1, keepdims=True)
            strength = np.clip((norm(side) - 0.01) / 0.05, 0.0, 1.0)[:, None]
            gain = 0.74 * np.clip((turn + 0.4) / 0.85, 0.0, 1.0) * strength
            guide = unit(side) * 0.15
            use = gain
        _two_bone(g, x, b, j, target, guide, use, floor, continuity)
    if continuity and (soft or hard.any() or floor):
        smooth_limb_twist(g, b, frozen_upper)
        smooth_ends(g, curves, frozen_upper)
        for base in BASES[2:] if frozen_upper else BASES:
            relax_limb(g, b, base, x[:, base, 1], 0.002 if floor else None)
    from .interaction import align, controls, errors

    locked, orientations, points = controls(program, curves)
    if locked.any():
        align(g, locked, orientations)
        wrap = {b["joint"] for b in program.bindings if "cylinder_radius" in b}
        if wrap:
            from .arm_grip import fit_elbows

            fit_elbows(g, b, x, program.bindings, floor)
        if continuity:
            for j, tip in enumerate(TIPS[:2]):
                if not locked[:, j].any():
                    continue
                base = BASES[j]
                relax_limb(
                    g,
                    b,
                    base,
                    x[:, base, 1],
                    0.002 if floor else None,
                    limit=35.0 if EFFECTORS[j] in wrap else 46.0,
                    rounds=100 if EFFECTORS[j] in wrap else 52,
                    swivel=EFFECTORS[j] in wrap,
                )
                lower = g[:, tip - 1]
                step = tr(lower) @ g[:, tip]
                g[:, tip] = lower @ ease_rotation(
                    step, 46.0, rounds=24, fixed=locked[:, j]
                )
                g[locked[:, j], tip] = orientations[locked[:, j], j]
    if floor:
        actual = fk(g, b, root)
        if not frozen_upper:
            ground_hands(g, rig, local, actual, continuity=continuity, locked=locked)
        for foot in TIPS[2:]:
            # Keep the whole foot on or above the plane without changing its
            # length. Toe end-sites extend beyond the toe-base joint.
            ankle = actual[:, foot]
            toe_end = 67 if foot == 18 else 72
            use = 57 if foot == 22 else 63
            free = not curves[:, use - 6 : use].any()
            lower = orthogonalize(g[:, foot - 1])
            for i in range(12 if continuity and free else 1):
                if i:
                    # Projection into the ground half-space can introduce
                    # an azimuth flip when the foot points straight down.
                    ankle_rot = tr(lower) @ g[:, foot]
                    toe_rot = tr(g[:, foot]) @ g[:, foot + 1]
                    which = locked[:, TIPS.index(foot)]
                    rr = ease_rotation(
                        ankle_rot, 43.0, fixed=which if which.any() else None
                    )
                    rt = ease_rotation(toe_rot, 38.0)
                    if np.max(abs(rr - ankle_rot)) + np.max(abs(rt - toe_rot)) < 0.001:
                        break
                    g[:, foot] = lower @ rr
                    g[:, foot + 1] = g[:, foot] @ rt
                toe = vec(g[:, foot], b[foot + 1])
                tip = vec(g[:, foot + 1], rig.offsets[toe_end])
                pitch = _above_plane(ankle, toe)
                pitch[locked[:, TIPS.index(foot)]] = np.eye(3)
                toe = vec(pitch, toe)
                tip = vec(pitch, tip)
                curl = _above_plane(ankle + toe, tip)
                g[:, foot] = pitch @ g[:, foot]
                g[:, foot + 1] = curl @ pitch @ g[:, foot + 1]
    result = local.copy()
    result[:, BODY73] = orthogonalize(to_local(g))
    if frozen_upper:
        result[:, BODY73[:16]] = local[:, BODY73[:16]]
    final = fk(to_global(result[:, BODY73]), b, root)
    residual = norm(final[:, TIPS] - goals)
    if not np.isfinite(residual).all():
        raise ValueError("Invalid projected trajectory")
    output = Result(root, result, goals, required, support, residual)
    if altered:
        reference = project(
            local,
            curves,
            rig,
            program,
            auto_support=auto_support,
            root_limit=root_limit,
            soft=soft,
            floor=floor,
            frozen_upper=frozen_upper,
            continuity=continuity,
            guard=False,
            frozen_digits=frozen_digits,
            prop_offset=prop_offset,
        )
        output = _stable_chain(reference, output, rig, altered)
    if guard and continuity and 0 < soft < 1 and not frozen_upper:
        _free_arms(output, rig, floor)
    if locked.any():
        if floor and not frozen_digits and not frozen_upper and locked[:, :2].any():
            from .clearance import clear_digits

            palms = any(b.get("palm_support") for b in program.bindings)
            if palms and continuity:
                from .palm import approach

                approach(output.local, root, rig, locked)
            clear_digits(
                output.local, rig, root, locked, clearance=0.006 if palms else 0.0002
            )
        if any("cylinder_radius" in b for b in program.bindings):
            if frozen_digits or frozen_upper:
                raise ValueError("Locked finger tracks conflict with cylinder wrapping")
            from .grasp import close_hands

            close_hands(output.local, rig, program.bindings)
        if any("box" in b for b in program.bindings):
            from .surface import geometry, solve

            if frozen_digits or frozen_upper:
                raise ValueError("Locked finger tracks conflict with box palm controls")
            box = geometry(program, prop_offset)
            output.local, output.surface_hits = solve(
                rig, output.local, output.root, box, floor
            )
            final = rig.positions(output.local, output.root)[:, BODY73]
            output.residual = norm(final[:, TIPS] - output.goals)
            if floor:
                output.grip_penetration = max(0.0, -float(box.gap.min()))
        output.marker_error, output.angle_error = errors(output, rig, curves, program)
        if floor:
            xyz = rig.positions(output.local, output.root)
            marker = final[:, TIPS] + vec(orientations, points)
            output.grip_penetration = max(
                output.grip_penetration, -float(marker[locked, 1].min(initial=0.0))
            )
            for j, (lo, hi) in enumerate(((39, 63), (12, 36), (70, 73), (65, 68))):
                low = xyz[locked[:, j], lo:hi, 1].min(initial=0.0)
                output.grip_penetration = max(output.grip_penetration, -float(low))
    if guard and floor and continuity:
        settle(output.local, local, output.root, rig, curves, locked, support)
    if (
        guard
        and continuity
        and floor
        and 0 < soft < 1
        and not frozen_upper
        and not frozen_digits
        and (program is None or all(b.get("palm_support") for b in program.bindings))
    ):
        from .recover import rescue

        rescue(output, rig)
        from .hinge import settle_twist

        settle_twist(output.local, local, rig)
        # Even absent-valued poles may carry explicit control tracks.
        # Only core curves have the unobserved rotations used by balance.
        if not np.any(curves[:, CORE:]) and (
            program is None or set(program.tracks).issubset(CORE_TRACKS)
        ):
            from .balance import balance

            balance(output, rig)
    if program is not None and any(
        "shaft_length" in v or "head_radius" in v for v in program.bindings
    ):
        from .shaft_clearance import avoid
        from .shaft_clearance import geometry as shaft_geometry

        tool = shaft_geometry(program, prop_offset)
        output.local, hits = avoid(
            rig, output.local, output.root, tool, floor, neck=not frozen_upper
        )
        output.surface_hits += hits
        if floor:
            base, head, r, h = tool
            output.grip_penetration = max(
                output.grip_penetration,
                r - float(base[:, 1].min()),
                h - float(head[:, 1].min()),
            )
        output.residual = norm(
            rig.positions(output.local, output.root)[:, BODY73[TIPS]] - output.goals
        )
    # Residual wrist corrections require unobserved elbows. The scene
    # solvers have their own collision checks. Explicit digits and upper
    # body tracks take precedence over both optional post-processes.
    if (reach or turn_prior is not None) and (
        guard
        and continuity
        and floor
        and 0 < soft < 1
        and not frozen_upper
        and not frozen_digits
        and (program is None or all(b.get("palm_support") for b in program.bindings))
    ):
        anchor = None
        if (
            reach
            and not np.any(curves[:, CORE:])
            and (program is None or set(program.tracks).issubset(CORE_TRACKS))
        ):
            from .reach import improve

            if (
                reach == "all"
                and len(output.root) >= 6
                and output.residual.max() > 0.030
            ):
                anchor = rig.positions(output.local, output.root)[:, 7].copy()
            improve(output, rig)
        if turn_prior is not None:
            turn_prior.apply(output.local, curves, output.root, rig, program)
        if anchor is not None:
            from .trajectory import reduce_excursions

            reduce_excursions(output, rig, anchor)

    # No correction may supersede explicit contacts, optional bend or facing
    # channels, protected edits, or a different floor convention.
    if (
        support_repair
        and auto_support
        and floor
        and guard
        and continuity
        and not frozen_upper
        and not frozen_digits
        and prop_offset is None
        and 0 < soft < 1
        and not np.any(curves[:, CORE:])
        and (
            program is None
            or (not program.bindings and set(program.tracks).issubset(CORE_TRACKS))
        )
    ):
        from .repair import repair_support

        output = repair_support(output, rig, support_repair, strict=strict)
    if guard and not frozen_upper and program is not None and program.arcs:
        from .arcs import apply

        output = apply(output, curves, program, rig, floor=floor, offset=prop_offset)
    if dy is not None:
        Ground.restore(output, dy, rig)
    return output.check() if strict else output


def bind_object(program, joint, start, end, translations, local_point, rotations=None):
    """Attach a task-space point to the pose track of a prop. All units are metres."""
    from .interaction import bind_socket

    return bind_socket(program, joint, start, end, translations, local_point, rotations)
