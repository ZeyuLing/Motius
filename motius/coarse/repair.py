"""Restore feasibility without moving an authored point or an inferred footprint.

Work with the final FK and the original world goals. A verified output is
returned by identity. No rotation is regenerated outside a corrected chain.
"""

from dataclasses import replace

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize

from .kinematics import (
    BASES,
    BENDS,
    BODY73,
    TIPS,
    fk,
    norm,
    shortest_arc,
    to_global,
    to_local,
    unit,
    vec,
)


def _factor(n, w, j):
    """Lower pentadiagonal storage of w I + 0.1 j D1'D1 + j D2'D2."""
    b = np.zeros((3, n), float)
    b[0] = w
    if n > 1:
        b[0, :-1] += 0.1 * j
        b[0, 1:] += 0.1 * j
        b[1, :-1] -= 0.1 * j
    if n > 2:
        b[0, :-2] += j
        b[0, 1:-1] += 4 * j
        b[0, 2:] += j
        b[1, :-2] -= 2 * j
        b[1, 1:-1] -= 2 * j
        b[2, :-2] += j
    return cholesky_banded(b[: min(n, 3)], lower=True, check_finite=False)


def _world(pose, rig):
    g = to_global(pose.local.astype(float), rig.parents)
    return g, fk(g, rig.offsets.astype(float), pose.root.astype(float), rig.parents)


def _peak(a):
    return float(np.max(a, initial=0.0))


def _safety(y, required, support, goals, ground):
    pts = y[:, BODY73[TIPS]]
    d = norm(pts - goals)
    return np.maximum(0.0, ground - y[:, :, 1].min(1)), d * required, d * support


def _shift(size, limit, active, low, offset, radii, hard, stiffness):
    # Project in the product of a vertical half-space, the root budget ball
    # and the reach balls. Temporal coupling uses a five-diagonal solve.
    n = len(active)
    allow = distance_transform_edt(~active) <= size
    bound = allow[:, None] * limit
    rho = 8.0
    factor = _factor(n, 1.0 + rho, stiffness)
    d = np.zeros((n, 3))
    u = np.zeros_like(d)
    positive = np.flatnonzero(hard.any(0))
    for k in range(225):
        mid = cho_solve_banded((factor, True), rho * (d - u), check_finite=False)
        b = mid + u
        p = b.copy()
        for j in positive:
            step = offset[:, j] - p
            excess = (norm(step) - radii[:, j]).clip(min=0) * hard[:, j]
            p += unit(step) * excess[:, None]
        p[:, 1] = np.maximum(p[:, 1], low)
        p *= np.minimum(1.0, bound / np.maximum(1.0e-14, norm(p))[:, None])
        u += mid - p
        diff = max(np.abs(mid - p).max(), np.abs(p - d).max())
        d = p
        if k % 10 == 9 and diff < 1.0e-7:
            break
    return d


def _move_tip(g, x, body, j, target, mask):
    """Transport the old bend direction, preserving global foot attitude."""
    a, b, t = BASES[j], BENDS[j], TIPS[j]
    before = x[mask, t] - x[mask, a]
    axis = unit(before)
    after = target[mask] - x[mask, a]
    direc = unit(after)
    first = x[mask, b] - x[mask, a]
    second = before - first
    pole = first - axis * (first * axis).sum(-1, keepdims=True)
    pole = vec(shortest_arc(axis, direc), pole)
    fallback = np.cross(direc, np.eye(3)[np.argmin(abs(direc), axis=1)])
    pole = unit(np.where((norm(pole) < 1.0e-8)[:, None], fallback, pole))
    u = norm(body[b])
    v = norm(body[t])
    d = np.clip(norm(after), abs(u - v) + 1.0e-6, u + v - 1.0e-7)
    reach = (d * d + u * u - v * v) / (2 * d)
    tip = d[:, None] * direc
    bend = (
        reach[:, None] * direc
        + np.sqrt(np.maximum(0.0, u * u - reach * reach))[:, None] * pole
    )
    g[mask, a] = shortest_arc(first, bend) @ g[mask, a]
    g[mask, b] = shortest_arc(second, tip - bend) @ g[mask, b]


def _correct(pose, rig, *, limit, stiffness, radius, tolerance):
    """Abort a tentative solve if any contact or clearance check fails."""
    ground = 0.0
    if (
        not np.isfinite([limit, ground, stiffness, radius, tolerance]).all()
        or min(limit, radius, stiffness, tolerance) < 0
    ):
        raise ValueError("Invalid clearance options")
    g, y = _world(pose, rig)
    if not np.isfinite(y).all() or not np.isfinite(pose.goals).all():
        return pose
    req = pose.required
    sup = pose.support
    contacts = req | sup
    goals = pose.goals
    fail, old_pin, old_s = _safety(y, req, sup, goals, ground)
    score = np.maximum(fail, np.maximum(old_pin, old_s).max(1))
    bad = score > tolerance
    if not bad.any():
        return pose
    body = rig.body.astype(float)
    raw = y[:, BODY73]
    offset = goals - raw[:, BASES]
    reach = norm(body[BENDS]) + norm(body[TIPS])
    margin = np.where((old_pin + old_s) > tolerance, 0.00010, 0.0)
    radii = reach - margin
    dof = contacts & (norm(offset) > radii)
    # A vertical repair outside a plant keeps the complete pose. In a stance
    # the ankle and toe heights come from exact FK at the same orientation.
    anchor = (
        (contacts.any(1) & ~dof.any(1)) if not dof.any() else contacts[:, :2].any(1)
    )
    if not dof.any():
        low = np.where(fail > tolerance, fail + 0.00025, 0.0)
    else:
        free = np.ones_like(y[:, :, 1], bool)
        for j in (2, 3):
            end = BODY73[TIPS[j]]
            free[:, end : end + 3] = ~contacts[:, j, None]
        low = np.maximum(
            ground - np.where(free, y[:, :, 1], np.inf).min(1),
            np.where(fail > tolerance, fail + 0.00025, -np.inf),
        )
    cap = np.where(anchor, 0.0, limit)[:, None]
    d = _shift(radius, cap, bad, low, offset, radii, contacts, stiffness)
    changed = norm(d) > 1.0e-9
    d[~changed] = 0.0
    root = pose.root + d
    q = pose.local.copy()
    segment = g[:, BODY73].copy()
    marks = []
    for j in range(4):
        mask = (changed | bad) & contacts[:, j]
        if not mask.any():
            continue
        _move_tip(segment, raw, body, j, goals[:, j] - d, mask)
        marks.append((mask, j))
    if marks:
        from .sole import above_plane

        for mask, j in marks:
            if j < 2:
                continue
            p = TIPS[j]
            ix = mask & ~req[:, j]
            if not ix.any():
                continue
            ankle = goals[ix, j].copy()
            ankle[:, 1] -= ground
            toe = vec(segment[ix, p], body[p + 1])
            tip = vec(segment[ix, p + 1], rig.offsets[BODY73[p + 1] + 1])
            align = above_plane(ankle, toe + tip)
            pitch = above_plane(ankle, vec(align, toe)) @ align
            curl = above_plane(ankle + vec(pitch, toe), vec(pitch, tip))
            segment[ix, p] = pitch @ segment[ix, p]
            segment[ix, p + 1] = curl @ pitch @ segment[ix, p + 1]
        rotation = to_local(segment)
        for mask, j in marks:
            for idx in (BASES[j], BENDS[j], TIPS[j]):
                q[mask, BODY73[idx]] = rotation[mask, idx]
            if j >= 2:
                idx = TIPS[j] + 1
                q[mask, BODY73[idx]] = rotation[mask, idx]
    out = replace(pose, local=q, root=root)
    _, replay = _world(out, rig)
    plane, locked, held = _safety(replay, req, sup, goals, ground)
    if any(_peak(x) > max(1.0e-6, tolerance) for x in (plane, locked, held)):
        return pose
    if _peak(norm(d)) > limit + 1.0e-7:
        return pose
    if _peak(locked - old_pin) > 1.0e-6 or _peak(held - old_s) > 1.0e-6:
        return pose
    out.residual = norm(replay[:, BODY73[TIPS]] - goals)
    return out


def _robust(x, epsilon=0.0015):
    d = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + epsilon**2)
    return float(d.sum()), x / d


def _jerk(x, weight):
    a = np.diff(x, n=3, axis=0)
    u, g = _robust(a, epsilon=0.003)
    h = np.zeros_like(x)
    for j, w in enumerate([-1.0, 3.0, -3.0, 1.0]):
        h[j : j + len(g)] += w * g
    return u * weight, h * weight


def _retract(unit, v, active, base, lengths, y, lo):
    # A soft floor penalty can miss the boundary by micrometres. Restoring
    # an entire pose on that frame would introduce a visible one-frame pop.
    # Keep the safe fraction of the update in the original direction.
    bad = active & (y[..., 1] < lo - 1.0e-8).any(-1)
    if bad.any():
        start = unit[bad]
        advance = v[bad] - start
        lower = np.zeros((len(start), 1, 1))
        upper = np.ones_like(lower)
        for _ in range(22):
            progress = (lower + upper) * 0.5
            trial = start + progress * advance
            trial /= norm(trial)[..., None]
            height = base[bad, ..., 1] + np.cumsum(
                trial[..., 1] * lengths[bad, ..., 0], axis=1
            )
            allowed = (height >= lo[bad] - 1.0e-8).all(axis=1)[:, None, None]
            lower = np.where(allowed, progress, lower)
            upper = np.where(allowed, upper, progress)
        chosen = start + lower * advance
        v[bad] = chosen / norm(chosen)[..., None]
    return v


def _smooth(old, result, rig, *, penalty=0.12, span=12, angle=0.075, ground=0.0):
    if result is old:
        return old
    goals = result.goals
    g, x = _world(result, rig)
    _, prior = _world(old, rig)
    moved = norm(old.root - result.root) > 1.0e-4
    if not moved.any():
        return result
    weight = np.maximum(0.0, 1.0 - distance_transform_edt(~moved) / span)
    free = ~(result.required | result.support)
    a, b, c = BODY73[BASES], BODY73[BENDS], BODY73[TIPS]
    base = x[:, a, None]
    body = x[:, np.stack((b, c), 1)]
    target = prior[:, np.stack((b, c), 1)]
    edges = np.diff(np.concatenate((base, body), 2), axis=2)
    lengths = norm(edges)[..., None]
    if np.any(lengths < 1.0e-7):
        return result
    unit = edges / lengths
    # End orientation stays fixed, so all the fingers or the toe segment
    # translate identically with the centre of the wrist or ankle.
    h = np.stack(
        [x[:, i : i + (24 if j < 2 else 3), 1].min(1) for j, i in enumerate(c)], axis=1
    )
    lo = np.stack(
        (
            np.full_like(h, ground),
            body[:, :, 1, 1] - np.maximum(0, h - ground - 0.00001),
        ),
        axis=-1,
    )
    active = (weight[:, None] > 0) & free
    scale = (weight[:, None] * free)[:, :, None, None]
    full = 0.0
    pressure = 2.0e5
    distal = [
        np.stack([x[:, i : i + size] for i in block], axis=1)
        for size, block in [(24, c[:2]), (3, c[2:])]
    ]

    def value(z, want=False):
        before = unit + z.reshape(unit.shape) * scale
        r = norm(before)[..., None]
        v = before / r
        y = base + np.cumsum(v * lengths, axis=2)
        if want:
            return v, y
        # Robust distances are linear far from zero. A large change in
        # heading or an intentional impact cannot dominate the fit.
        q, grad = _robust(y - target, epsilon=0.004)
        q *= 0.15
        grad *= 0.15
        f, g1 = _robust(y[:, :, 1] - goals)
        q += f
        grad[:, :, 1] += g1
        for t in (y, y - result.root[:, None, None]):
            f, g1 = _jerk(t, 0.5 * penalty)
            q += f
            grad += g1
        # A free wrist moves an entire hand with it, including fingertips.
        # Use the actual distal paths, not a multiple of wrist jerk.
        if full > 0.0:
            for group, indices in enumerate(((0, 1), (2, 3))):
                subtree = distal[group]
                correction = y[:, indices, 1] - body[:, indices, 1]
                trajectory = subtree + correction[:, :, None, :]
                f, g1 = _jerk(trajectory, full * penalty / subtree.shape[2])
                q += f
                grad[:, indices, 1] += g1.sum(axis=2)
        d = np.minimum(0.0, y[..., 1] - lo)
        q += pressure * float(np.sum(d**2))
        grad[..., 1] += 2.0 * pressure * d
        grad[:, :, 0] += grad[:, :, 1]
        du = grad * lengths
        delta = (du - v * (du * v).sum(-1, keepdims=True)) * scale / r
        return q + 0.04 * (z @ z), delta.ravel() + 0.08 * z

    def fit(steps):
        opt = minimize(
            value,
            np.zeros(unit.size),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-angle, angle)] * unit.size,
            options={"maxiter": steps, "ftol": 1.0e-11, "maxcor": 9},
        )
        if not np.isfinite(opt.x).all():
            return None
        return value(opt.x, True)

    candidate = fit(90)
    if candidate is None:
        return result
    v, y = candidate
    if np.any(active[..., None] & (y[..., 1] < lo - 1.0e-8)):
        # When a distal point reaches the floor the first fit may be
        # ill-conditioned. Refit with an explicit distal jerk
        # term and lower barrier curvature, then enforce the boundary below.
        full = 0.5
        penalty *= 0.8
        pressure = 1.0e4
        candidate = fit(210)
        if candidate is None:
            return result
        v, y = candidate
    v = _retract(unit, v, active, base, lengths, y, lo)
    valid = active
    for j, k in enumerate((a, b)):
        change = shortest_arc(unit[:, :, j], v[:, :, j])
        g[:, k] = np.where(valid[..., None, None], change @ g[:, k], g[:, k])
    local = to_local(g, rig.parents)
    q = result.local.copy()
    for k in (a, b, c):
        q[:, k] = np.where(valid[..., None, None], local[:, k], q[:, k])
    out = replace(result, local=q)
    _, final = _world(out, rig)
    out.residual = norm(final[:, c] - goals)
    if (
        not np.isfinite(final).all()
        or np.min(final[..., 1]) < ground - 1.0e-6
        or np.max(out.residual[~free], initial=0) > 1.0e-5
    ):
        return result
    return out


def repair_support(pose, rig, limit, *, strict=False):
    """Repair an unbound, level-floor result. The extra root budget is in metres.

    Leave the result untouched if the correction does not fit the budget,
    a foot would lose its support, or a new ground violation is introduced.
    This routine is called only after checking authored tracks in project().
    """
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("Invalid support repair limit")
    if not limit or pose.required.any() or pose.support[:, :2].any():
        return pose
    if pose.surface_hits or pose.grip_penetration:
        return pose
    radius = 7
    tolerance = 0.0001
    plant = _peak(pose.residual[pose.support]) > tolerance
    base = _correct(
        pose,
        rig,
        stiffness=1.0 if plant else 2.0,
        limit=limit,
        radius=radius,
        tolerance=tolerance,
    )
    best = base
    if base is not pose:
        best = _smooth(pose, base, rig, penalty=0.8 if plant else 0.12, span=radius + 5)
    if strict:
        _, y = _world(best, rig)
        floor, _, foot = _safety(y, best.required, best.support, best.goals, 0.0)
        if (
            not np.isfinite(y).all()
            or not np.isfinite(foot).all()
            or max(_peak(floor), _peak(foot)) > 0.001
        ):
            raise ValueError(
                "Support or floor violation after the extra root correction"
            )
    return best


def _translation(y, required, support, visible, limit):
    """Vertical correction bounded by the nearest locked sample and a reach budget."""
    height = y[..., 1]
    radius = 8
    mark = np.min(height, axis=-1)
    bad = visible & (mark < -0.0001)
    if not bad.any():
        return None
    low = np.where(bad, 0.00025 - mark, 0.0)
    near = distance_transform_edt(~bad) <= radius
    allow = near & visible & ~(required | support).any(1)
    high = allow * min(limit, float(low.max()) + 1.0e-9)
    if np.any(high < low):
        return None
    n = len(low)
    d = low.copy()
    rho = 6.0
    band = np.zeros((4, n))
    band[0] = 1.0 + rho
    rhs = np.zeros(n)
    # A common vertical displacement can only affect the mean vertical jerk.
    # The rotational contribution and individual limb offsets are invariant.
    scale = 3.0
    coeff = [-1.0, 3.0, -3.0, 1.0]
    if n > 3:
        m = n - 3
        mean = height[:, BODY73].mean(1)
        jerk = np.diff(mean, n=3)
        for i, v in enumerate(coeff):
            rhs[i : i + m] -= v * scale * jerk
            for order, u in enumerate(coeff[i:]):
                band[order, i : i + m] += v * u * scale
    factor = cholesky_banded(band[: min(4, n)], lower=True, check_finite=False)
    u = np.zeros(n)
    for k in range(340):
        before = d
        mid = cho_solve_banded((factor, True), rhs + rho * (d - u), check_finite=False)
        d = np.clip(mid + u, low, high)
        u += mid - d
        if k % 10 == 9 and max(np.max(abs(d - mid)), np.max(abs(d - before))) < 5.0e-8:
            break
    return d


def clear_free(pose, rig, limit, *, active=None, smooth=True, strict=False):
    """Resolve small intrusions during a free interval between contacts.

    Additional vertical travel is limited in metres. Freeze the root at
    every world, actor or inferred contact. Use only the translation if a
    finite platform, extra pose controls or locked digits are present.
    Call after solving explicit contacts, without any external collider.
    """
    if (
        isinstance(limit, (bool, np.bool_))
        or not isinstance(limit, (int, float, np.integer, np.floating))
        or not np.isfinite(limit)
        or limit < 0
    ):
        raise ValueError("Expected a nonnegative floor clearance budget in metres")
    n = len(pose.root)
    if active is None:
        active = np.ones(n, bool)
    if (
        not isinstance(active, np.ndarray)
        or active.shape != (n,)
        or active.dtype != bool
    ):
        raise ValueError("Expected one ground flag per frame")
    if not np.any(active):
        return pose
    y = rig.positions(pose.local.astype(float), pose.root.astype(float))
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite pose")
    if np.min(y[active, :, 1]) >= -0.0001:
        return pose
    move = _translation(y, pose.required, pose.support, active, limit)
    # FK of a level wrist can cross zero by a fraction of a micrometre.
    # Only unbound frames move. Keep the original contact diagnostic and
    # exclude genuine collider conflicts, even when strict=False.
    if (
        move is not None
        and not pose.surface_hits
        and 0.0 <= pose.grip_penetration <= 1.0e-6
    ):
        root = pose.root.copy()
        root[:, 1] += move
        z = y + (root - pose.root)[:, None]
        if (
            np.min(z[active, :, 1]) >= -0.0001
            and np.max(root[:, 1] - pose.root[:, 1]) <= limit + 1.0e-7
        ):
            out = replace(
                pose, root=root, residual=norm(z[:, BODY73[TIPS]] - pose.goals)
            )
            if smooth and active.all():
                out = _smooth(pose, out, rig, span=3, angle=0.03)
            return out
    if strict:
        raise ValueError(
            "Ground violation cannot be cleared within the free frames and travel budget"
        )
    return pose
