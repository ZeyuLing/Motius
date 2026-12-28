"""World-space cuts through fixed points with timed changes of direction.

A thin rigid segment extends from the handle in a constant wrist socket.
Choose the point on that segment analytically. A constrained orientation
spline steers it through every requested point, and a second optimization
shares the rotations with the arm without disturbing the working hand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation, RotationSpline

from .continuity import matrix, rotvec
from .handheld import Swing, _bounded, _finish, _prepare, _turns
from .kinematics import norm, shortest_arc, tr, unit, vec


def _dot(p, q):
    return (p * q).sum(-1)


def _block(v):
    a, b, c = v.shape
    return sparse.bsr_matrix(
        (v, np.arange(a), np.arange(a + 1)), shape=(a * b, a * c)
    ).tocsr()


def _angles(r):
    return np.degrees(norm(rotvec(r)))


@dataclass(frozen=True)
class Strike:
    swing: Swing
    frames: np.ndarray
    intersections: np.ndarray
    errors: np.ndarray
    along: np.ndarray
    wrist_change: float
    elbow_change: float


def _reach(points, world, offset, axis, guard, length, targets, hits, turns, slack):
    """Retract or extend the wrist at the pass, and transport the elbow plane.

    In the wrist frame a contact lies on offset + along * axis. Its length
    is independent of the wrist rotation. Intersect the radial interval with
    the usable part of the blade. Outside a turn, use a small fraction of
    the wrist budget to avoid severe flexion.
    """
    s, e, w = points.transpose(1, 0, 2)
    radius = _dot(offset, axis)
    edge = norm(offset[None] + np.array([guard, length])[:, None] * axis)
    if guard + radius <= 0.0 or edge[0] >= edge[1]:
        raise ValueError("The usable segment must extend away from the hand")
    raw = targets - w[hits]
    gap = norm(raw)

    def station(distance):
        return (
            np.sqrt((distance**2 - _dot(offset, offset) + radius**2).clip(0)) - radius
        )

    if np.min(gap) < 1.0e-7 or abs(gap - gap.clip(*edge)).max() > slack:
        raise ValueError("Target outside the usable part of the tool")
    axis_ref = unit(vec(world[hits, 1], offset + station(gap)[:, None] * axis))
    line = unit(raw)
    bend = np.arccos(_dot(axis_ref, line).clip(-1.0, 1.0))
    knots = np.sort(np.r_[0, turns, hits, len(w) - 1])
    d = unit(w - s)
    first = e - s
    second = w - e
    a, b = norm(first), norm(second)
    # When the chain is straight the previous elbow plane is undefined.
    # Reuse a forearm-local axis to obtain a continuous bend plane instead
    # of multiplying the new elbow-circle radius by a zero vector.
    fallback = world[:, 1, :, 1]
    d = np.where(
        (norm(w - s) < 1e-8)[:, None],
        unit(np.cross(first, np.eye(3)[np.argmin(abs(first), axis=1)])),
        d,
    )
    pole = first - _dot(d, first)[:, None] * d
    side = fallback - _dot(d, fallback)[:, None] * d
    side = np.where(
        (norm(side) < 1e-6)[:, None],
        np.cross(d, np.eye(3)[np.argmin(abs(d), axis=1)]),
        side,
    )
    mid = unit(np.where((norm(pole) < 1e-7)[:, None], side, pole))
    for allowance in (0.9 * slack, 0.0):
        tilt = np.minimum((bend - np.radians(76.0)).clip(0), allowance / gap)
        approach = vec(matrix(unit(np.cross(line, axis_ref)) * tilt[:, None]), line)
        spacing = min(0.0001, slack * 0.01, 0.01 * (edge[1] - edge[0]))
        safe = gap.clip(edge[0] + spacing, edge[1] - spacing)
        correction = targets - approach * safe[:, None] - w[hits]
        displacement = np.zeros_like(w)
        displacement[hits] = correction
        spline = CubicSpline(knots, displacement[knots], axis=0, bc_type="clamped")
        region = slice(turns[0], turns[-1] + 1)
        displacement[region] = spline(np.arange(turns[0], turns[-1] + 1))
        displacement[turns] = 0.0
        new = w + displacement
        length = norm(new - s)
        if np.any(
            abs(
                length[hits]
                - length[hits].clip(abs(a[hits] - b[hits]), a[hits] + b[hits])
            )
            > 1.0e-7
        ):
            continue
        length = length.clip(abs(a - b), a + b)
        ray = np.where((norm(new - s) < 1e-8)[:, None], d, unit(new - s))
        moved = norm(displacement) > 1.0e-7
        new[moved] = (s + length[:, None] * ray)[moved]
        if np.max(norm(new - w)) > slack + 1.0e-7:
            continue
        u = (length * length + a * a - b * b) / np.maximum(2.0 * length, 1.0e-9)
        u = np.where(length < 1.0e-8, 0.0, u)
        pole = vec(shortest_arc(d, ray), mid)
        candidate = (
            s + u[:, None] * ray + np.sqrt((a * a - u * u).clip(0))[:, None] * pole
        )
        elbow = np.where(moved[:, None], candidate, e)
        xy = targets - new[hits]
        along = station(norm(xy))
        align = shortest_arc(vec(world[hits, 2], offset + along[:, None] * axis), xy)
        arm = world.copy()
        arm[:, 0] = shortest_arc(first, elbow - s) @ world[:, 0]
        arm[:, 1] = shortest_arc(second, new - elbow) @ world[:, 1]
        return new, elbow, arm, unit(xy), align
    raise ValueError("Fixed target and arm cannot meet inside the wrist budget")


def _turn_path(ref, parent, prop, heading, ray, align, f, time, y):
    """Optimize rotation on the contact manifold. Only roll about the
    target ray is available at an impact. Away from impacts, all three
    angular degrees of freedom are available. Linearize the turn inequalities
    and realize each update by a rotation in SO(3).
    """
    n = len(ref)
    r = np.arange(n)
    lim = np.maximum(time[0] - r, r - time[-1]).clip(0)
    active = np.cos(np.pi / 2 * (lim / 20).clip(max=1.0)) ** 2
    bound = np.repeat(np.minimum(1.7, active * 3.0), 3)
    curve = RotationSpline(
        np.r_[0, f, n - 1],
        Rotation.from_matrix(np.concatenate([np.eye(3)[None], align, np.eye(3)[None]])),
    )
    h = curve(r).as_matrix() @ ref
    h[f] = align @ ref[f]
    frames = np.repeat(np.eye(3)[None], n, axis=0)
    frames[f] = ray[:, :, None] * ray[:, None, :]
    gap, rhs = _turns(time, y)
    diff = [sparse.eye(n, format="csr")]
    for _ in range(3):
        diff.append(diff[-1][1:] - diff[-1][:-1])
    D = [sparse.kron(e, sparse.eye(3), format="csr") for e in diff]
    for _ in range(6):
        local = tr(parent) @ h
        branch = rotvec(tr(ref) @ h)
        v = rotvec(tr(local[:-1]) @ local[1:])
        spin = rotvec(tr(h[:-1]) @ h[1:])
        jac = _block(tr(h) @ frames)
        H = sparse.eye(3 * n, format="csc") * 0.05
        g = np.zeros(n * 3)
        terms = [(1.0, jac, branch), (0.2, jac, rotvec(local))]
        for k, w in enumerate([0, 7.0, 9.0, 3.0]):
            if k:
                terms.append((w, D[k] @ jac, np.diff(v, n=k - 1, axis=0)))
                terms.append((w * 0.2, D[k] @ jac, np.diff(spin, n=k - 1, axis=0)))
        for w, J, b in terms:
            H += w * w * (J.T @ J)
            g -= w * w * (J.T @ b.ravel())
        z = vec(h, prop)
        dot = (heading * z).sum(-1)
        tangent = vec(tr(frames), np.cross(z, heading))
        coeff = _block(tangent[:, None, :])
        A = gap @ coeff
        b = rhs - gap @ (y + dot)
        trial = _bounded(H, g, A, b, -bound, bound)
        deltas = vec(frames, trial.reshape(n, 3))
        h = matrix(deltas) @ h
        if norm(deltas).max() < 1.0e-4:
            break
    final = y + _dot(heading, vec(h, prop))
    if (gap @ final - rhs).min() < -0.0005:
        raise ValueError("Turn timing conflicts with the requested impacts")
    return h


def _spread(initial, reference, base, wrist, bones, arm, twist, bend, carry=0.28):
    """Move the elbow on its reachable circle. Axial rolls of the upper
    and lower arm change local rotations while preserving all contacts.
    The Frobenius costs have a closed form torque gradient.
    """
    n = len(initial)
    raw = tr(reference[:, :-1]) @ reference[:, 1:]
    weight = np.array([arm, arm, 1.0])[None, :, None, None] ** 2
    W = np.array([1.0, 1.0, 1.0])[None, :, None, None]
    W[:, :2] *= twist
    old = raw.copy()
    old[:, :2] *= carry
    old[:, 2] = 0.0

    def energy(a, detail=False):
        theta = a.reshape(n, 3)
        pole = matrix(theta[:, 0:1] * bones[:, 0])
        rot = matrix(theta[:, 1:, None] * bones[:, 1:]) @ initial[:, 1:3]
        xf = pole[:, None] @ rot
        world = np.concatenate([initial[:, :1], xf, wrist[:, None]], axis=1)
        loc = tr(world[:, :-1]) @ world[:, 1:]
        dev = loc - raw
        val = (weight * dev**2).sum()
        grad = weight * dev
        basew = loc[:, 2] - np.eye(3)
        val += bend * bend * (basew**2).sum()
        grad[:, 2] += bend * bend * basew
        for j, fac in [(1, 3.5), (2, 4.7), (3, 2.2)]:
            d = np.diff(loc - old, n=j, axis=0)
            s = fac**2 * W * W * d
            val += (d * s).sum()
            for _ in range(j):
                tmp = np.zeros((len(s) + 1, *s.shape[1:]))
                tmp[:-1] -= s
                tmp[1:] += s
                s = tmp
            grad += s
        # Body-space torque for local right rotation. Transport to the
        # world and accumulate direct and child-parent effects.
        u = tr(loc) @ grad
        v = u - tr(u)
        torque = vec(world[:, 1:], v[:, :, [2, 0, 1], [1, 2, 0]])
        forces = torque[:, :2] - torque[:, 1:]
        tangent = vec(pole[:, None], bones[:, 1:])
        derivative = np.column_stack(
            [_dot(forces.sum(1), bones[:, 0]), _dot(forces, tangent)]
        )
        return world if detail else (0.5 * val, derivative.ravel())

    x0 = np.zeros((n, 3)).ravel()
    res = minimize(
        energy,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=np.column_stack([-base.ravel(), base.ravel()]),
        options={"maxiter": 180, "gtol": 1e-5, "ftol": 1e-9, "maxcor": 18},
    )
    if not res.success and res.status != 1:
        raise ValueError(res.message)
    return energy(res.x, True)


def strike(
    program,
    local,
    root,
    rig,
    joint,
    turns,
    targets,
    *,
    hits=None,
    axis=0,
    yaw=None,
    forward=0.61,
    tail=0.105,
    radius=0.015,
    envelope=0.021,
    guard=0.10,
    slant=np.pi / 4,
    wrist_slack=0.035,
    elbow_slack=0.060,
):
    """Hit one world point per stroke using the usable side of a rigid tool.

    Supply one shared (3,) target or an array of (strokes, 3) points in
    metres. Each hit frame must lie strictly between consecutive turn
    frames. By default take the earlier of the two possible midpoints.
    The blade extends from guard to forward in the grip frame. Targets
    are points on its centre line. This tests geometric intersections,
    without simulating impact forces or solid object penetration.

    Only the active shoulder, elbow, wrist and digits can change. Wrist
    centres remain fixed at the turns. Never apply over a locked layer.
    Positions, joint excursions, clearance and grip are checked after FK.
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
        np.pi / 2,
    )
    if any(k in program.tracks for k in (joint[0] + "elbow", joint[0] + "pole")):
        raise ValueError("An explicit pole or elbow prevents an impact correction")
    if not np.isfinite([wrist_slack, elbow_slack, guard]).all() or not (
        0.0 <= wrist_slack <= 0.10
        and 0.0 <= elbow_slack <= 0.15
        and 0.0 < guard < forward
    ):
        raise ValueError("Invalid impact geometry or edit budget")
    f = (t[:-1] + t[1:]) // 2 if hits is None else np.asarray(hits)
    if (
        f.dtype.kind not in "iu"
        or f.shape != t[:-1].shape
        or np.any(f <= t[:-1])
        or np.any(f >= t[1:])
    ):
        raise ValueError("Every stroke must have one interior hit frame")
    f = f.astype(int)
    goals = np.asarray(targets, float)
    if goals.shape == (3,):
        goals = np.broadcast_to(goals, (len(f), 3))
    if goals.shape != (len(f), 3) or not np.isfinite(goals).all():
        raise ValueError("Expected a 3D world target per stroke")
    # Work on the active interval and a bounded margin for entry and exit.
    lo, hi = max(0, t[0] - 21), min(t[-1] + 22, n)
    region = slice(lo, hi)
    v = t - lo
    j = f - lo
    frames = np.arange(hi - lo)
    points = rig.positions(q, r)
    initial = w[region, i - 3 : i + 1].copy()
    ref = initial.copy()
    pos, elbow, initial[:, 1:], ray, align = _reach(
        points[region, i - 2 : i + 1],
        ref[:, 1:],
        grip.offset,
        unit_axis,
        guard,
        forward,
        goals,
        j,
        v,
        wrist_slack,
    )
    y = _dot(pos - r[region], direction[region])
    wrist = _turn_path(
        initial[:, 3], initial[:, 2], arm, direction[region], ray, align, j, v, y
    )
    s = points[region, i - 2]
    chord = unit(pos - s)
    bones = np.stack([chord, unit(elbow - s), unit(pos - elbow)], axis=1)
    span = norm(np.cross(elbow - s, chord))
    remaining = elbow_slack - norm(elbow - points[region, i - 1])
    if np.min(remaining) < -1.0e-6:
        raise ValueError("Impact exceeds the elbow budget")
    cap = np.minimum(
        0.6, 2 * np.arcsin((0.5 * remaining / span.clip(0.001)).clip(0, 1))
    )
    outside = np.maximum(v[0] - frames, frames - v[-1]).clip(0)
    active = np.cos(np.pi / 2 * np.minimum(1, outside / 20)) ** 2
    limit = (
        np.column_stack([cap, np.full(len(frames), 0.65), np.full(len(frames), 0.76)])
        * active[:, None]
    )
    world = _spread(initial, ref, limit, wrist, bones, 1.8, 1.3, 2.05)
    q[region, i - 2 : i + 1] = tr(world[:, :-1]) @ world[:, 1:]
    result = _finish(q, r, rig, i, unit_axis, grip, forward, tail, envelope)
    edge = unit(result.tip[f] - result.center[f])
    along = _dot(goals - result.center[f], edge).clip(guard, forward)
    intersections = result.center[f] + along[:, None] * edge
    errors = norm(goals - intersections)
    if errors.max() > 1.0e-5:
        raise ValueError("Tool missed one or more required points")
    xyz = rig.positions(result.local, r)
    dw = norm(xyz[:, i] - points[:, i])
    de = norm(xyz[:, i - 1] - points[:, i - 1])
    if (
        dw[t].max() > 1.0e-5
        or dw.max() > wrist_slack + 1.0e-5
        or de.max() > elbow_slack + 1.0e-5
    ):
        raise ValueError("Impact exceeds the arm edit budget")
    projected = _dot(result.tip[region] - r[region], direction[region])
    constraints, rhs = _turns(v, y)
    if (constraints @ projected - rhs).min() < -0.00052:
        raise ValueError("Requested turns were lost")
    local_wrist = result.local[region, i]
    if (
        _angles(local_wrist).max() > 82.0
        or _angles(tr(local_wrist[:-1]) @ local_wrist[1:]).max() > 32.0
    ):
        raise ValueError("Excessive wrist rotation for this target")
    return Strike(
        result, f, intersections, errors, along, float(dw.max()), float(de.max())
    )
