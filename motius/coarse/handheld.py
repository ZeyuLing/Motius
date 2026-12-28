"""Optional single-hand prop with timed turns around one heading-local axis.

The editable program supplies reversal times. Solve for a change in the
projected tip coordinate in metres. A shortest-arc wrist rotation realizes
that coordinate exactly. The swing objective linearizes only angular costs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import splu

from .continuity import matrix, rotvec
from .grasp import BASES, distances, fit, hand
from .kinematics import (
    angles,
    axis_angle,
    heading,
    norm,
    shortest_arc,
    to_global,
    tr,
    unit,
    vec,
)
from .shaft_clearance import BODY, segments


def _step(x, dx):
    return 1.0 / max(1.0, float(np.max(-dx / x)))


def _bounded(h, g, a, b, lower, upper):
    """Minimize x'Hx/2 - g'x with Ax >= b and angular bounds in tip space.

    A sparse primal-dual predictor-corrector keeps distant, unrelated frames
    out of the same dense system. Equality bounds at untouched frames are
    zero. Every inequality is checked again in physical units.
    """
    use = np.flatnonzero(upper - lower > 1e-10)
    if not len(use):
        if np.max(b) > 1e-8:
            raise ValueError("No wrist rotation available")
        return np.zeros(len(g))
    q = h.tocsc()[use][:, use]
    scale = float(np.median(q.diagonal()))
    q = q / scale
    v = g[use] / scale
    eye = sparse.eye(len(use))
    c = sparse.vstack([a.tocsc()[:, use], eye, -eye], format="csc")
    d = np.r_[b, lower[use], -upper[use]]
    x = np.zeros(len(use))
    z = np.full(len(d), 0.01)
    slack = np.maximum(-d, 0.02)

    for _ in range(55):
        primal = c @ x - d - slack
        dual = q @ x - v - c.T @ z
        mu = float(slack @ z) / len(d)
        if max(np.abs(primal).max(), np.abs(dual).max(), mu) < 1e-11:
            out = np.zeros(len(g))
            out[use] = x
            if np.min(c @ x - d) > -1e-8:
                return out
            break
        if max(np.max(z), np.max(slack)) > 1e12:
            break
        try:
            fac = splu((q + c.T @ sparse.diags(z / slack) @ c).tocsc())
        except RuntimeError:
            break

        def direction(shift, dual=dual, primal=primal, z=z, slack=slack, fac=fac):
            rhs = -dual - c.T @ ((shift + z * primal) / slack)
            dx = fac.solve(rhs)
            ds = c @ dx + primal
            dz = -(shift + z * ds) / slack
            return dx, ds, dz

        rc = slack * z
        _, ds, dz = direction(rc)
        predicted = (slack + _step(slack, ds) * ds) @ (z + _step(z, dz) * dz)
        sigma = np.clip(predicted / (mu * len(d)), 0.0, 1.0) ** 3
        dx, ds, dz = direction(rc + ds * dz - sigma * mu)
        alpha = 0.995 * _step(slack, ds)
        x += alpha * dx
        slack += alpha * ds
        z += 0.995 * _step(z, dz) * dz
    raise ValueError("Timed tip constraints are infeasible or unresolved")


def _turns(time, curve):
    """Require a genuine change of direction of the named wrist."""
    travel = np.diff(curve[time])
    if np.any(abs(travel) < 0.04) or np.any(travel[1:] * travel[:-1] >= 0):
        raise ValueError("Need alternating wrist excursions")
    signs = np.r_[-np.sign(travel[0]), np.sign(travel)]
    min_gap = min(0.20, 0.23 * float(np.median(abs(travel))))
    rows = []
    for i, (j, s) in enumerate(zip(time, signs, strict=True)):
        for side in (-1, 1):
            edge = not 0 <= i + side < len(time)
            width = abs(time[i - side if edge else i + side] - j)
            length = min(15, 2 * width) if edge else (1 + width) // 2
            for k in range(1, length + 1):
                r = j + side * k
                if not 0 <= r < len(curve):
                    break
                threshold = min_gap * min(1.0, (2 * k / width) ** 1.8)
                if edge:
                    # Ease into and out of the stroke at a lower acceleration.
                    threshold = 0.194 * min(1.0, (k / (width + 1)) ** 1.8)
                    if k > width + 1:
                        threshold *= np.exp(-0.5 * ((k - width - 1) / 3.5) ** 2)
                rows.append((j, r, s, max(0.012, threshold)))
    j, r, sign, bound = np.array(rows).T
    a = sparse.coo_matrix(
        (
            np.r_[sign, -sign],
            (np.tile(np.arange(len(rows)), 2), np.r_[j, r].astype(int)),
        ),
        shape=(len(rows), len(curve)),
    ).tocsr()
    return a, bound


def _rotate(wrist, local, direction, y, arm, t, budget):
    axis = direction
    length = norm(arm)
    z = unit(vec(wrist, arm))
    dot = (z * axis).sum(-1).clip(-1.0, 1.0)
    rad = np.arcsin(dot)
    edge = np.maximum(t[0] - np.arange(len(y)), np.arange(len(y)) - t[-1]).clip(0)
    active = np.cos(np.pi / 2 * np.minimum(1, edge / 20)) ** 2
    upper = length * (np.sin(np.minimum(np.pi / 2, rad + active * budget)) - dot)
    lower = length * (np.sin(np.maximum(-np.pi / 2, rad - active * budget)) - dot)
    g = (
        active
        * 0.13
        * ((y - np.mean(y[t])) * 0.20 + length * (np.median(dot[t]) - dot))
    )
    h = diff = sparse.eye(len(y), format="csr")
    ref = gaussian_filter1d(length * dot, 1.0, mode="nearest")
    smooth = (length * dot - ref) * active
    basis = (
        unit(np.cross(z, axis)) / np.sqrt((1.0 - dot**2).clip(0.03))[:, None] / length
    )
    tangent = vec(tr(wrist), basis)
    speed = rotvec(tr(local[:-1]) @ local[1:])
    weights = [(0.13, 0.2, 0.0), (0.5, 0.25, 10.0), (2.5, 0.42, 12.0), (2.0, 0.27, 5.0)]
    for k, (c, f, angular) in enumerate(weights):
        if k:
            diff = diff[1:] - diff[:-1]
        penalty = diff.T @ diff
        h = h + (c * c) * penalty
        g -= c * c * f * (penalty @ smooth)
        if k:
            base = np.diff(speed, n=k - 1, axis=0)
            for v, delta in zip(tangent.T, base.T, strict=True):
                m = diff @ sparse.diags(v)
                weight = 0.42 * angular**2
                h = h + weight * (m.T @ m)
                g -= 0.9 * weight * (m.T @ delta)
    a, b = _turns(t, y)
    end = y + length * dot
    shift = _bounded(h, g, a, b - a @ end, lower, upper)
    xn = (dot + shift / length).clip(-1.0, 1.0)
    tangent = z - axis * dot[:, None]
    # If the tip is exactly parallel, pick a deterministic transverse axis.
    fallback = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis), axis=-1)])
    side = unit(np.where((norm(tangent) < 1e-9)[:, None], fallback, tangent))
    dest = xn[:, None] * axis + np.sqrt(1 - xn * xn)[:, None] * side
    change = shortest_arc(z, dest)
    if np.max(norm(rotvec(change)) - budget * active) > 1e-6:
        raise ValueError("Wrist rotation exceeds the requested range")
    actual = y + (vec(change @ wrist, arm) * axis).sum(-1)
    if np.min(a @ actual - b) < -1e-6:
        raise ValueError("Could not realize the requested tip extrema")
    return change @ wrist


@dataclass(frozen=True)
class Swing:
    local: np.ndarray
    center: np.ndarray
    butt: np.ndarray
    tip: np.ndarray
    clearance: float
    contact_error: float


def _gaps(points, wrist, butt, tip, radius):
    other = 51 - wrist
    a, b, r = np.array(BODY + ((other - 1, other, 0.034), (other, other + 1, 0.042))).T
    ids = other + BASES[:, None] + np.arange(3)
    forearm = points[:, [wrist - 1]] * 0.28 + points[:, [wrist]] * 0.72
    left = np.concatenate(
        (points[:, a.astype(int)], points[:, ids.ravel()], points[:, [wrist - 1]]),
        axis=1,
    )
    right = np.concatenate(
        (points[:, b.astype(int)], points[:, ids.ravel() + 1], forearm), axis=1
    )
    radii = np.r_[r, np.full(ids.size, 0.009), 0.033]
    gap = segments(left, right, butt[:, None], tip[:, None]) - radii - radius
    floor = np.minimum(butt[:, 1], tip[:, 1]) - radius
    return np.minimum(gap.min(axis=1), floor)


def _path(q, root, rig, wrist, unit_axis, grip, forward, tail, envelope):
    w = to_global(q, rig.parents)[:, wrist]
    x = rig.positions(q, root)
    center = x[:, wrist] + vec(w, grip.offset)
    direction = unit(vec(w, unit_axis))
    butt = center - tail * direction
    tip = center + forward * direction
    gap = _gaps(x, wrist, butt, tip, envelope)
    fingers = x[:, wrist + BASES[:, None] + np.arange(4)]
    radial = (
        distances(fingers, center[:, None], direction[:, None]) - grip.radius - grip.pad
    )
    # Check the finite handle as well as the infinite-cylinder contact.
    along = ((fingers - center[:, None, None]) * direction[:, None, None]).sum(-1)
    if np.min(along) < -tail or np.max(along) > forward:
        raise ValueError("Handle does not cover the hand")
    contact = np.abs(radial.min(-1))
    floor = fingers[..., 1].min((1, 2)) - grip.pad
    return center, butt, tip, float(min(gap.min(), floor.min())), float(contact.max())


def _check_path(q, root, rig, wrist, unit_axis, grip, forward, tail, envelope):
    n = len(q)
    result = []
    minimum, error = np.inf, 0.0
    # Local shortest-arc interpolation, including three interior samples
    # per frame interval. Bound the working set for long clips.
    for start in range(0, n, 128):
        a = slice(start, min(start + 128, n))
        block = q[a]
        b = slice(start, min(start + 128, n - 1))
        nxt = slice(start + 1, min(start + 129, n))
        delta = rotvec(tr(q[b]) @ q[nxt])
        for part in range(4):
            if part == 0:
                sample, origin = block, root[a]
            elif len(delta):
                t = part / 4
                sample = q[b] @ matrix(t * delta)
                origin = (1 - t) * root[b] + t * root[nxt]
            else:
                break
            center, butt, tip, gap, contact = _path(
                sample, origin, rig, wrist, unit_axis, grip, forward, tail, envelope
            )
            if not part:
                result.append((center, butt, tip))
            minimum = min(minimum, gap)
            error = max(error, contact)
    return Swing(
        q,
        *(np.concatenate(v, axis=0) for v in zip(*result, strict=True)),
        minimum,
        error,
    )


def _prepare(
    program,
    local,
    root,
    rig,
    joint,
    turns,
    axis,
    yaw,
    forward,
    tail,
    radius,
    envelope,
    slant,
    budget,
):
    i, _ = hand(joint)
    if (
        not program.tracks
        or joint + "Axis" in program.tracks
        or any(row["joint"] == joint for row in program.bindings)
    ):
        raise ValueError("Expected an unbound wrist with a free orientation")
    q = np.asarray(local, float).copy()
    r = np.asarray(root, float)
    t = np.asarray(turns)
    n = program.frames
    if (
        q.shape != (n, 73, 3, 3)
        or r.shape != (n, 3)
        or not np.isfinite(q).all()
        or not np.isfinite(r).all()
        or not np.allclose(tr(q) @ q, np.eye(3), atol=1e-4)
        or np.min(np.linalg.det(q)) < 0.999
    ):
        raise ValueError("Invalid Vicon73 sequence")
    if (
        axis not in (0, 1, 2)
        or not isinstance(axis, (int, np.integer))
        or t.ndim != 1
        or len(t) < 3
        or not np.issubdtype(t.dtype, np.integer)
        or t[0] < 1
        or t[-1] >= n - 1
        or np.any(t < 0)
        or np.any(t >= n)
        or np.any(np.diff(t.astype(int)) < 2)
    ):
        raise ValueError("Need separated interior turn frames and a valid axis")
    t = t.astype(int)
    if not np.isfinite([forward, tail, radius, envelope, slant, budget]).all() or not (
        0 < radius <= envelope and forward > 0 and tail > 0 and 0 <= budget <= np.pi / 2
    ):
        raise ValueError("Invalid tool dimensions or wrist budget")
    w = to_global(q, rig.parents)
    if yaw is None:
        yaw = angles(w[:, 0])[0]
    if np.shape(yaw) != (n,) or not np.isfinite(yaw).all():
        raise ValueError("Expected one heading per frame")
    direction = heading(np.asarray(yaw))[:, :, axis]
    grip = fit(rig, joint, radius, slant=slant)
    unit_axis = axis_angle(0, slant)[:, 1]
    arm = grip.offset + forward * unit_axis
    return q, r, t, n, i, w, direction, grip, unit_axis, arm


def _finish(q, r, rig, i, unit_axis, grip, forward, tail, envelope):
    q[:, i + 1 : i + 24] = grip.rotations
    result = _check_path(q, r, rig, i, unit_axis, grip, forward, tail, envelope)
    if result.clearance < 0.0:
        raise ValueError(
            f"Rigid tool intersects a body or floor proxy ({result.clearance:.5f} m)"
        )
    if result.contact_error > 1.0e-4:
        raise ValueError("Hand contact was lost")
    return result


def swing(
    program,
    local,
    root,
    rig,
    joint,
    turns,
    *,
    axis=0,
    yaw=None,
    forward=0.61,
    tail=0.105,
    radius=0.015,
    envelope=0.021,
    slant=np.pi / 5,
    budget=np.pi / 5,
):
    """Equip an unbound hand with a rigid tool and time its tip reversals.

    Inputs are Vicon73 local rotation matrices, pelvis XYZ, integer turn
    frames and a heading-relative axis (X, Y or Z). All lengths in metres
    and angles in radians. The whole clip uses one rigid grip. The caller
    must opt in before locking a layer containing these fingers or this
    wrist. A named orientation track or hand binding blocks the operation.
    The returned copy keeps the pelvis, wrist centres and other joints.
    Clearance measures skeletal proxies sampled at quarter frames.
    """
    q, r, t, n, i, w, direction, grip, unit_axis, arm = _prepare(
        program,
        local,
        root,
        rig,
        joint,
        turns,
        axis,
        yaw,
        forward,
        tail,
        radius,
        envelope,
        slant,
        budget,
    )
    pos = rig.positions(q, r)[:, i]
    lo, hi = max(0, t[0] - 22), min(n, t[-1] + 23)
    a = slice(lo, hi)
    travel = ((pos[a] - r[a]) * direction[a]).sum(-1)
    aligned = _rotate(w[a, i], q[a, i], direction[a], travel, arm, t - lo, budget)
    q[a, i] = tr(w[a, rig.parents[i]]) @ aligned
    return _finish(q, r, rig, i, unit_axis, grip, forward, tail, envelope)
