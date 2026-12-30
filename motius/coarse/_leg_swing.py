"""Articulated trajectory solve in the tangent planes of adjacent links.
All contact frames and the complete upper body stay fixed. No action labels.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .kinematics import (
    BASES,
    BENDS,
    BODY73,
    TIPS,
    norm,
    shortest_arc,
    to_global,
    tr,
    unit,
    vec,
)


def hinge(r, a, b):
    return np.arccos(np.clip((r * r - a * a - b * b) / (2 * a * b), -1.0, 1.0))


def difference(x, n):
    if n == 0:
        return x
    if n == 1:
        return x[1:] - x[:-1]
    return x[3:] - x[:-3] + 3.0 * (x[1:-2] - x[2:-1])


def adjoint(z, x, n):
    if n == 0:
        z += x
    elif n == 1:
        z[1:] += x
        z[:-1] -= x
    else:
        z[3:] += x
        z[:-3] -= x
        z[1:-2] += 3.0 * x
        z[2:-1] -= 3.0 * x


def velocity_cap(g, j, links, cap=np.inf, smooth=0.0):
    # Compute the derivative of local angular excursions with respect to
    # the world link directions, holding wrist/ankle orientation fixed.
    i = BASES[j]
    n = len(g)
    old = unit(links)
    parent = g[:, 0]
    end = g[:, i + 2]
    q0 = g[:, i : i + 2].copy()

    def omega(x):
        q = shortest_arc(old, x) @ q0
        base = np.concatenate([parent[:, None], q], 1)
        local = tr(base) @ np.concatenate([q, end[:, None]], 1)
        turns = local[1:] @ tr(local[:-1])
        rv = (
            Rotation.from_matrix(turns.reshape(-1, 3, 3))
            .as_rotvec()
            .reshape(n - 1, 3, 3)
        )
        return norm(rv), rv, base

    vel = omega(old)[0]
    top = min(vel.max(), cap)
    # At an active tail use a hinge relative to the measured per-joint
    # speed, rather than trying to slow all of the character's fast motion.
    if np.isfinite(cap):
        top = np.maximum(top, vel * 0.987)
    if smooth:
        margin = 0.002 + smooth * np.maximum(vel, 0.025)
        # Penalize any increase near the clip tail. A speed below the
        # active band sees no impulse, except when crossing that band.
        limit = np.maximum(top * 0.92, vel - margin)

    def constraint(x):
        rate, rv, base = omega(x)
        h = np.maximum(0.0, rate - (limit if smooth else 0.962 * top))
        grad = rv * (h / np.maximum(1.0e-10, rate))[..., None]
        pull = np.zeros((n, 3, 3), dtype=float)
        pull[1:] += grad
        pull[:-1] -= grad
        stack = vec(base, pull)
        r = stack[:, :-1] - stack[:, 1:]
        d = np.sum(old * x, axis=-1, keepdims=True)
        slope = np.cross(r, x) - np.cross(old, x) * (
            np.sum(r * x, axis=-1, keepdims=True) / np.maximum(1.0e-6, 1.0 + d)
        )
        return np.sum(h * h), 2.0 * slope

    return constraint


def within(p, s, t, old, free, a, b, floor):
    # Project the candidate onto the reach/target intersection. If the foot
    # was already at the reach limit, the lens can degenerate to a single point.
    maxerr = norm(old - t).max()
    cur = s + p.sum(1)
    offset = cur - t
    where = free & ((norm(offset) > maxerr - 2.0e-6) | (cur[:, 1] < floor))
    if not where.any():
        return p
    v = offset[where]
    o = t[where] - s[where]
    r = np.full(len(o), a + b - 0.000001)
    d = norm(o)
    tol = np.maximum(d - r, maxerr - 2.0e-6)
    # Closest point in the tracking sphere.
    cand = o + unit(v) * np.minimum(norm(v), tol)[:, None]
    # Where the projection violates reach, move it to the common circle.
    mask = norm(cand) > r
    if mask.any():
        e = unit(o)
        u = (d * d + r * r - tol * tol) / (2.0 * np.maximum(1.0e-10, d))
        perp = v - e * np.sum(v * e, -1, keepdims=True)
        side = np.sqrt((r * r - u * u).clip(min=0.0))
        alt = e * u[:, None] + unit(perp) * side[:, None]
        cand[mask] = alt[mask]
    bad = (norm(cand) < abs(a - b) + 0.0001) | (cand[:, 1] + s[where, 1] < floor[where])
    cand[bad] = (old - s)[where][bad]
    length = norm(cand)
    e = unit(cand)
    pole = p[where, 0] - e * (p[where, 0] * e).sum(1, keepdims=True)
    u = (length * length + a * a - b * b) / (2.0 * length.clip(min=1.0e-8))
    height = np.sqrt(np.maximum(0.0, a * a - u * u))
    left = e * u[:, None] + unit(pole) * height[:, None]
    val = (norm(pole) > 1.0e-7) & (length > abs(a - b) + 1.0e-6)
    idx = np.flatnonzero(where)[val]
    p[idx, 0] = left[val]
    p[idx, 1] = (cand - left)[val]
    return p


def evaluate(
    g,
    r,
    xyz,
    out,
    rig,
    j,
    *,
    scale=0.085,
    dynamic=0.4,
    fit=0.05,
    regular=0.15,
    margin=0.015,
    steps=78,
    turn=0.16,
    pressure=1.0,
    cap=None,
    smooth=0.0,
):
    i, m, t = BASES[j], BENDS[j], TIPS[j]
    ids = BODY73[[i, m, t]]
    orig = xyz[:, ids]
    links = orig[:, 1:] - orig[:, :-1]
    a, b = norm(rig.body[[m, t]].astype(float))
    lens = np.asarray([a, b])
    start = orig[:, 0]
    frozen = out.required[:, j] | out.support[:, j]
    free = ~frozen
    if not free.any():
        return r
    raw = orig[:, 2]
    target = out.goals[:, j]
    zero = raw - target
    c = raw[:, 1] - np.maximum(xyz[:, ids[2] : ids[2] + 3, 1].min(1) - 0.000002, 0.0)

    # Unit directions times measured segment lengths. A small physical radius
    # bounds trust without linearizing the FK map.
    def maps(u):
        v = links.copy()
        v[free] += u.reshape(-1, 2, 3)
        q = norm(v)
        x = v / q[..., None]
        p = x * lens[None, :, None]
        ca = np.sum(x[:, 0] * x[:, 1], axis=-1)
        si = norm(np.cross(x[:, 0], x[:, 1]))
        bend = np.arctan2(si, ca)
        k = start + p[:, 0]
        f = k + p[:, 1]
        return x, p, q, ca, si, bend, k, f

    size = 6 * int(free.sum())
    init = np.zeros(size)
    *_, theta, k0, f0 = maps(init)

    # Concentrate on extension impulses, not ordinary acceleration.
    def metric(x):
        return np.sqrt(np.sum(x * x, -1) + 2.5e-10)

    records = {}
    spin = (
        velocity_cap(g, j, links, np.inf if cap is None else cap, smooth)
        if turn
        else None
    )

    def term(name, x, level, order, goal, cost, lim=0.0, h=0.0):
        d = difference(x, order)
        m = metric(d)
        if name not in records:
            records[name] = (m.sum(), m.max(initial=0.0))
        avg, top = records[name]
        # Penalty on mean and maximum, plus a robust first derivative.
        threshold = np.maximum(0.0, m - top * (1.0 - lim))
        d_mean = max(0.0, m.sum() - (1.0 - lim) * avg) / len(m)
        value = level * (
            cost * (m.sum() - avg)
            + h * (threshold @ threshold + d_mean * d_mean * len(m))
        )
        pull = level * (cost + 2 * h * (threshold + d_mean))
        adjoint(goal, (pull / m)[..., None] * d, order)
        return value

    def objective(u):
        x, _, q, ca, si, bend, k, f = maps(u)
        delta = f - target
        gk = regular * (k - k0)
        gf = 2.0 * regular * (f - f0)
        v = (bend - theta)[:, None] * scale
        gb = 0.5 * v
        z = 0.5 * (np.sum((k - k0) * gk) + np.sum((f - f0) * gf) + np.sum(gb * v))
        d = scale * bend[:, None]
        # Reduce curvature by repairing both leg directions, not by moving only the foot.
        for name, var, zg, lvl, rate in [
            ("knee", k, gk, dynamic, 0.007),
            ("foot", f, gf, dynamic, 0.005),
            ("bend", d, gb, 1.0, 0.008),
        ]:
            z += term(name, var, lvl, 3, zg, rate, 0.04, 1.0)
            curvature = difference(var, 3)
            coeff = lvl * 0.22
            z += 0.5 * coeff * np.sum(curvature * curvature)
            adjoint(zg, coeff * curvature, 3)
        z += term("velocity", f, 0.18, 1, gf, 0.0, 0.01, 65.0)
        z += term(
            "angular",
            d,
            0.32,
            1,
            gb,
            0.0 if cap is None else 0.012 + smooth * 0.45,
            0.025,
            7.0 if cap is None else 25.0 + smooth * 130.0,
        )
        z += term("position", delta, fit, 0, gf, 0.05, 0.02, 55.0)
        z += term("track", delta, fit, 1, gf, 0.085, 0.04, 55.0)
        e = norm(delta)
        # The maximum reach deficit may be impossible to improve. Keep a
        # small reserve only where shortening the residual is feasible.
        feasible = (norm(target - start) - a - b).clip(0.0)
        initial = norm(zero).max()
        wish = np.maximum(feasible + 0.00001, initial - 0.0005)
        peak = np.maximum(e - wish, 0.0)
        z += pressure * 500.0 * (peak @ peak)
        gf += pressure * 1000.0 * unit(delta) * peak[:, None]
        # The end orientation is transported unchanged, bounding all distal toes.
        under = np.minimum(0.0, f[:, 1] - c)
        low = np.minimum(0.0, k[:, 1] - np.minimum(k0[:, 1], 0.00001))
        z += 50.0 * (np.sum(under * under) + np.sum(low * low))
        gf[:, 1] += 100.0 * under
        gk[:, 1] += 100.0 * low
        tangent = (x * ca[:, None, None] - x[:, ::-1]) / np.maximum(
            si[:, None, None], 1.0e-8
        )
        grad = (
            np.stack((gk + gf, gf), 1) * lens[None, :, None]
            + gb[:, :, None] * scale * tangent
        )
        if spin is not None:
            add, pull = spin(x)
            z += add * turn
            grad += pull * turn
        grad -= np.sum(grad * x, -1, keepdims=True) * x
        grad /= q[..., None]
        return z, grad[free].ravel()

    base = objective(init)
    out0 = minimize(
        objective,
        init,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-margin, margin)] * size,
        options={"maxiter": steps, "ftol": 1.0e-11, "gtol": 1.0e-7},
    )
    if out0.fun >= base[0] or not np.isfinite(out0.x).all():
        return r
    p = maps(out0.x)[1]
    p = within(p, start, target, raw, free, a, b, c)
    g0 = shortest_arc(links[:, 0], p[:, 0]) @ g[:, i]
    g1 = shortest_arc(links[:, 1], p[:, 1]) @ g[:, m]
    new = np.stack((tr(g[:, 0]) @ g0, tr(g0) @ g1, tr(g1) @ g[:, t]), 1)
    new[frozen] = r[frozen]
    return new


def stack_metrics(p, j, y, xyz, rig):
    i, m, t = BODY73[[BASES[j], BENDS[j], TIPS[j]]]
    chain = xyz[:, i : i + 5]
    rel = xyz[:, t] - p.goals[:, j]
    tang = tr(y[:-1, i : t + 1]) @ y[1:, i : t + 1]
    a, b = norm(rig.offsets[[m, t]].astype("d"))
    angle = np.rad2deg(hinge(norm(xyz[:, t] - xyz[:, i]), a, b))
    v = np.abs(np.diff(angle))
    d3 = np.abs(np.diff(angle, n=3))
    q = norm(np.diff(chain, n=3, axis=0)) * 1000.0

    def peak(v):
        return float(v.max(initial=0))

    def mean(v):
        return float(np.mean(v))

    movement = np.rad2deg(
        np.arccos(((np.trace(tang, axis1=-1, axis2=-2) - 1.0) * 0.5).clip(-1.0, 1.0))
    )
    lock = p.required[:, j] | p.support[:, j]
    return {
        "kvm": mean(v),
        "kp": peak(d3),
        "km": mean(d3),
        "kv": peak(v),
        "mj": mean(q),
        "pj": peak(q),
        "kj": mean(q[:, 1]),
        "pjk": peak(q[:, 1]),
        "ramp": peak(movement),
        "swing": peak(norm(np.diff(xyz[:, t], axis=0))),
        "ankle": mean(norm(rel)) * 1000.0,
        "dv": mean(norm(np.diff(rel, axis=0))) * 1000.0,
        "worst": peak(norm(rel)) * 1000.0,
        "exact": peak(norm(rel[lock])) * 1000.0,
        "floor": -min(0.0, float(chain[:, :, 1].min())) * 1000.0,
    }


_SOLVERS = {
    "full": {
        "scale": 0.125,
        "fit": 0.21,
        "dynamic": 0.34,
        "regular": 0.18,
        "margin": 0.018,
        "turn": 2.3,
    },
    "tail": {
        "scale": 0.12,
        "fit": 0.22,
        "dynamic": 0.34,
        "regular": 0.16,
        "margin": 0.018,
        "turn": 1.4,
    },
    "smooth": {
        "scale": 0.125,
        "fit": 0.23,
        "dynamic": 0.32,
        "regular": 0.2,
        "margin": 0.017,
        "turn": 5.2,
        "smooth": 0.046,
    },
    "light": {
        "scale": 0.118,
        "fit": 0.19,
        "dynamic": 0.3,
        "regular": 0.2,
        "margin": 0.016,
        "turn": 0.0,
    },
}


def gate(a, b):
    eps = 1.0e-5
    strict = [
        "kvm",
        "dv",
        "kp",
        "km",
        "kv",
        "kj",
        "mj",
        "ankle",
        "worst",
        "pj",
        "pjk",
        "ramp",
        "swing",
    ]
    if not all(b[k] <= a[k] + eps for k in strict):
        return False
    return not (b["floor"] > a["floor"] + 0.0001 or b["exact"] > a["exact"] + eps)


def rotation_speed(y):
    rel = tr(y[:-1]) @ y[1:]
    return (
        Rotation.from_matrix(rel.reshape(-1, 3, 3)).magnitude().reshape(rel.shape[:2])
    )


def _aim_shin(g, old, x, p, j):
    """Use the remaining degree of freedom when the knee path must stay unchanged.

    Project an isolated ankle error onto the sphere about the knee. The
    terminal rotation is transported unchanged. Flat or sustained errors
    are left for the trajectory solver.
    """
    i, m, t = BASES[j], BENDS[j], TIPS[j]
    knee, foot = BODY73[[m, t]]
    residual = norm(x[:, foot] - p.goals[:, j])
    valid = ~(p.required[:, j] | p.support[:, j])
    spike = (residual[1:-1] > 0.005) & (residual[1:-1] > residual[:-2] + residual[2:])
    src = x[:, foot] - x[:, knee]
    dst = p.goals[:, j] - x[:, knee]
    frame = np.flatnonzero(valid[1:-1] & spike & (norm(dst[1:-1]) > 1.0e-6)) + 1
    if not len(frame):
        return None
    turn = shortest_arc(src[frame], dst[frame])
    # Work by increments to retain the exact stored pose at zero correction.
    increment = turn - np.eye(3)
    y = old.copy()
    y[frame, 1] += tr(g[frame, i]) @ increment @ g[frame, m]
    y[frame, 2] += tr(g[frame, m]) @ tr(increment) @ g[frame, t]
    return y


def relax_swing(p, rig):
    """Change free frames in place and return the chosen solver for each leg."""
    if len(p.root) < 5:
        return {}
    original = p.local.astype("d")
    x = rig.positions(original, p.root)
    g = to_global(original[:, BODY73])
    choices = {}
    speeds = rotation_speed(original)
    for j in (2, 3):
        ids = BODY73[[BASES[j], BENDS[j], TIPS[j]]]
        before = stack_metrics(p, j, original, x, rig)
        if before["kp"] < 2.0 or before["worst"] < 0.005:
            continue
        if np.all(p.required[:, j] | p.support[:, j]):
            continue
        score = lambda v: v["kp"] + 0.3 * v["km"]
        cost = score(before)
        chosen = None
        limit = np.quantile(speeds, 0.99)
        body_limit = np.quantile(speeds[:, BODY73], 0.99)
        # A clip-wide peak can be hidden by distal toes omitted in a body rig.
        baseline = norm(difference(x[:, ids], 3))
        # A one-link solution cannot disturb the knee path. Try it first for
        # a stationary knee, or if the two-link solvers find no improvement.
        direct = _aim_shin(g, original[:, ids], x, p, j)
        order = list(_SOLVERS)
        if direct is not None:
            order.insert(0 if before["pjk"] < 0.001 else len(order), "shin")
        for tag in order:
            if tag == "shin":
                if chosen is not None:
                    continue
                r = direct
            else:
                cap = (
                    limit
                    if tag == "tail"
                    else min(limit, body_limit)
                    if tag == "smooth"
                    else None
                )
                r = evaluate(
                    g, original[:, ids], x, p, rig, j, **_SOLVERS[tag], cap=cap
                )
            now = original.copy()
            now[:, ids] = r.astype(p.local.dtype)
            z = rig.positions(now, p.root)
            after = stack_metrics(p, j, now, z, rig)
            if not gate(before, after) or score(after) >= cost - 1.0e-5:
                continue
            q = norm(difference(z[:, ids], 3))
            if q.max() > baseline.max() + 1.0e-7 or q.mean() > baseline.mean() + 1.0e-7:
                continue
            probe = speeds.copy()
            probe[:, ids] = rotation_speed(now[:, ids])
            if (
                np.quantile(probe, 0.99) > limit + 1.0e-6
                or np.quantile(probe[:, BODY73], 0.99) > body_limit + 1.0e-6
            ):
                continue
            chosen = (tag, now[:, ids], norm(z[:, ids[-1]] - p.goals[:, j]), probe)
            cost = score(after)
            if cost < 0.85 * score(before):
                break
        if chosen:
            k, v, e, speeds = chosen
            choices[j] = k
            p.local[:, ids] = v
            unbound = ~(p.required[:, j] | p.support[:, j])
            p.residual[unbound, j] = e[unbound]
    return choices
