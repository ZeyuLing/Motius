"""Differentiable residuals for a single static support on the Vicon73 rig.

Rotational updates are left increments. Step variables are grouped by
frame. An interval row updates two diagonal blocks and one off-diagonal
block. The self-contact projection uses a linearly blended endpoint
Jacobian and evaluates gaps on the locally interpolated rotations.
"""

from __future__ import annotations

import numpy as np

from .continuity import matrix, rotvec
from .kinematics import fk, norm, shortest_arc, to_global, tr, unit, vec
from .reach import _left, skew
from .swept import close_pairs

alpha = np.linspace(-np.pi / 2, np.pi / 2, 181)
fan = np.stack([alpha * 0, np.cos(alpha), np.sin(alpha)], -1)


def linkstep(
    band, position, cart, box, radius, parent, fan, margin, weight, locked=None
):
    # Both endpoints of a limb at both ends of an interval must stay inside
    # this half-space. The plane can move between intervals. The dense motion
    # is independently certified after solving.
    origin, R, near, far = box
    rays = fan @ R.T
    d = (
        (position - origin) @ rays.T
        - np.maximum(near * fan[:, 2], far * fan[:, 2])
        - radius[:, None]
        - margin[..., None]
    )
    if locked is not None:
        d = np.where(locked[..., None], np.where(d > -0.0001, 10.0, -10.0), d)
    z = np.minimum(d, d[:, parent])
    link = np.minimum(z[:-1], z[1:])
    f = link.argmax(-1)
    t, j = np.nonzero(link.max(-1) < 0.0009)
    if not len(t):
        return
    k = f[t, j]
    joints = np.stack([j, parent[j]], 1)
    for dt in [0, 1]:
        ti = t[:, None] + dt
        delta = d[ti, joints, k[:, None]]
        a, b = np.nonzero((delta < 0.0009) & (delta > -1.0))
        if not len(a):
            continue
        idx = t[a] + dt
        pt = joints[a, b]
        jac = np.einsum("ic,ick->ik", rays[k[a]], cart[idx, pt])
        np.add.at(band.g, idx, -(weight**2 * delta[a, b].clip(max=0))[:, None] * jac)
        np.add.at(band.b[0], idx, (weight**2 * jac[:, :, None]) * jac[:, None, :])


def barrier(sys, x, J, rig, query, goal, rate, q, radius, slices=4):
    p = np.asarray(rig.parents)
    z = np.arange(len(x) * slices - slices + 1)
    a = z // slices
    b = (a + 1).clip(max=len(x) - 1)
    f = (z % slices) / slices
    points = x[a].copy()
    hole = f > 0
    delta = rotvec(q[1:] @ tr(q[:-1]))
    h = a[hole]
    u = f[hole]
    Q = matrix(delta[h] * u[:, None, None]) @ q[h]
    points[hole] = rig.positions(Q, x[h, 0] + u[:, None] * (x[h + 1, 0] - x[h, 0]))
    t, i, j, d, n, u, v = close_pairs(
        points, rig, goal + 0.0005, query=query, radius=radius
    )
    same = np.isin(i, [64, 69]) & (j == 2)
    margin = np.where(same, 0.00235, goal)
    mask = d < margin + 0.00025
    if not mask.any():
        return d.min(initial=0.1)
    t, i, j, d, n, u, v, margin = [y[mask] for y in [t, i, j, d, n, u, v, margin]]

    def grad(k):
        A = (1.0 - u[:, None, None]) * J[k, p[i]] + u[:, None, None] * J[k, i]
        B = (1.0 - v[:, None, None]) * J[k, p[j]] + v[:, None, None] * J[k, j]
        return np.einsum("ic,ick->ik", n, A - B)

    r = a[t]
    s = b[t]
    alpha = f[t]
    A = grad(r) * (1.0 - alpha)[:, None]
    B = grad(s) * alpha[:, None]
    lam = rate * rate / slices
    scale = (np.minimum(1.0, norm(A + B) * 32.0) ** 2 * lam)[:, None]
    for k, U in [(r, A), (s, B)]:
        np.add.at(sys.g, k, U * (scale * np.maximum(0.0, margin - d)[:, None]))
        np.add.at(sys.b[0], k, scale[:, :, None] * U[:, :, None] * U[:, None, :])
    np.add.at(sys.b[1], s, scale[:, :, None] * B[:, :, None] * A[:, None, :])
    return d.min(initial=0.1)


def limit(sys, ang, K, cap, rate):
    # d ||log(R1 R0.T)|| = <axis, dR1 - dR0> for left increments.
    speed = norm(ang)
    limit = np.radians(cap)
    i, j = np.nonzero(speed > limit - 0.008)
    if not len(i):
        return
    vals = (speed[i, j] - limit).clip(min=0)
    normal = unit(ang[i, j])
    A = -np.einsum("ic,ick->ik", normal, K[i, j])
    B = np.einsum("ic,ick->ik", normal, K[i + 1, j])
    h = rate**2
    for k, u in [(i, A), (i + 1, B)]:
        np.add.at(sys.g, k, -h * u * vals[:, None])
        np.add.at(sys.b[0], k, h * u[:, :, None] * u[:, None, :])
    np.add.at(sys.b[1], i + 1, h * B[:, :, None] * A[:, None, :])


def acceleration(band, loc, ang, K, cap, rate):
    diff = ang[1:] - ang[:-1]
    length = norm(diff)
    i, j = np.nonzero(length > np.radians(cap - 0.65))
    if not len(i):
        return
    direction = unit(diff[i, j])

    def block(t):
        g = loc[t + 1, j] @ tr(loc[t, j])
        h = np.linalg.solve(tr(_left(ang[t, j])), direction[..., None])[..., 0]
        return -np.einsum("bi,bij->bj", h, g @ K[t, j]), np.einsum(
            "bi,bij->bj", h, K[t + 1, j]
        )

    a, b = block(i)
    c, d = block(i + 1)
    rows = [-a, c - b, d]
    residual = (length[i, j] - np.radians(cap)).clip(min=0)
    for k, x in enumerate(rows):
        np.add.at(band.g, i + k, -(rate**2) * x * residual[:, None])
        for l, y in enumerate(rows[: k + 1]):
            np.add.at(band.b[k - l], i + k, rate**2 * x[:, :, None] * y[:, None, :])


def weights(r):
    a = rotvec(r)
    H = matrix(a * 0.5)
    b = 0.5 * _left(0.5 * a) @ np.linalg.inv(_left(a))
    return H, H - b @ r, b


def mid(q, root, rig):
    H, a, b = weights(q[1:] @ tr(q[:-1]))
    G = to_global(H @ q[:-1], rig.parents)
    return fk(G, rig.offsets, (root[:-1] + root[1:]) * 0.5, rig.parents), G, a, b


def derivative(joint, off, rig, M, frames, G, J, S):
    p, H, a, b = M
    t = frames
    parent = rig.parents
    # Stack spatial Jacobians at the two keys, converting a world
    # perturbation to a local perturbation at each ancestor.
    x = p[t, joint] + vec(H[t, joint], off)
    U = J[t, 0] * 0.5
    V = J[t + 1, 0] * 0.5
    i = joint
    while i >= 0:
        y = skew(x - p[t, i])
        h = parent[i]
        if h < 0:
            A = S[t, i]
            B = S[t + 1, i]
        else:
            y = y @ H[t, h]
            A = tr(G[t, h]) @ (S[t, i] - S[t, h])
            B = tr(G[t + 1, h]) @ (S[t + 1, i] - S[t + 1, h])
        U += (y @ a[t, i]) @ A
        V += (y @ b[t, i]) @ B
        i = h
    return x, U, V


def couple(band, t, a, b, dist, c):
    w = np.asarray(c) ** 2
    if w.ndim:
        w = w[:, None, None]
    for k, K in ((t, a), (t + 1, b)):
        np.add.at(band.g, k, -((tr(K) * w) @ dist[..., None])[..., 0])
        np.add.at(band.b[0], k, (tr(K) * w) @ K)
    np.add.at(band.b[1], t + 1, (tr(b) * w) @ a)


def control(band, q, rig, x, J, S, G, box, hold, penalty, pad, radius):
    M = mid(q, x[:, 0], rig)
    o, R, near, far = box
    for e, j in enumerate([39, 12]):
        t = np.flatnonzero(hold[:-1, e] & hold[1:, e])
        if not len(t):
            continue
        for off in (np.zeros(3), np.array([-0.025 if e == 0 else 0.025, 0.0, 0.095])):
            p, A, B = derivative(j, off, rig, M, t, G, J, S)

            def end(tt, j=j, off=off):
                h = vec(G[tt, j], off)
                return x[tt, j] + h, J[tt, j] + skew(h) @ S[tt, j]

            left, U = end(t)
            right, V = end(t + 1)
            diff = p - 0.5 * (left + right)
            couple(band, t, A - 0.5 * U, B - 0.5 * V, diff, penalty)
        t = np.flatnonzero(hold[:-1, e] | hold[1:, e])
        j -= 1
        p, A, B = derivative(j, np.zeros(3), rig, M, t, G, J, S)
        # Elbow over the near edge. The support plane is updated during
        # the solve, the continuous path is checked independently afterwards.
        u = (p - o) @ R
        z = np.maximum(near - u[:, 2], u[:, 2] - far)
        gap = np.hypot(np.maximum(0.0, u[:, 1]), np.maximum(0.0, z))
        rad = radius[j] + 0.004
        s = np.where(gap < rad + 0.0007)[0]
        if len(s):
            d = np.zeros((len(s), 3))
            d[:, 1] = np.maximum(0.0, u[s, 1])
            d[:, 2] = np.maximum(0.0, z[s]) * np.sign(u[s, 2] - (near + far) / 2.0)
            d /= np.maximum(gap[s, None], 1.0e-8)
            d[gap[s] <= 1.0e-8, 1] = 1.0
            axis = (d @ R.T)[:, None]
            couple(
                band,
                t[s],
                axis @ A[s],
                axis @ B[s],
                (gap[s, None] - rad).clip(max=0.0),
                pad,
            )


def point(q, root, rig, alpha):
    r = q[1:] @ tr(q[:-1])
    a = rotvec(r)
    H = matrix(a * alpha)
    V = alpha * _left(alpha * a) @ np.linalg.inv(_left(a))
    G = to_global(H @ q[:-1], rig.parents)
    return (
        fk(G, rig.offsets, root[:-1] * (1 - alpha) + root[1:] * alpha, rig.parents),
        G,
        H - V @ r,
        V,
    )


def digits(band, q, x, J, S, G, rig, box, hold, rad, w):
    org, R, a, b = box
    # Use the supporting plane, tighter near load transfer. When a digit
    # is outside a vertical edge use the appropriate edge normal instead.
    for alpha in [0.25, 0.5, 0.75]:
        for side, j in enumerate([39, 12]):
            sel = hold[1:, side] ^ hold[:-1, side]
            times = np.flatnonzero(sel)
            if not len(times):
                continue
            ts = np.stack([times, times + 1], 1).ravel()
            m = point(q[ts], x[ts, 0], rig, alpha)
            ind = np.arange(len(times)) * 2
            xyz = m[0][ind, j : j + 24]
            u = (xyz - org) @ R
            z = np.maximum(a - u[..., 2], u[..., 2] - b)
            y = u[..., 1]
            gap = np.hypot(np.maximum(0.0, z), np.maximum(0.0, y)) + np.minimum(
                np.maximum(y, z), 0.0
            )
            dist = gap - rad[None, j : j + 24]
            ij, k = np.nonzero(dist < 0.0024)
            if not len(k):
                continue
            t = times[ij]
            sub = ind[ij]
            child = j + k
            off = vec(tr(m[1][sub, j]), m[0][sub, child] - m[0][sub, j])
            _, A, B = derivative(j, off, rig, m, sub, G[ts], J[ts], S[ts])
            A += (0.5 - alpha) * J[t, 0]
            B += (alpha - 0.5) * J[t + 1, 0]
            normal = np.zeros((len(t), 3))
            normal[:, 1] = np.maximum(y[ij, k], 0.0)
            normal[:, 2] = np.maximum(z[ij, k], 0.0) * np.sign(
                u[ij, k, 2] - (a + b) / 2.0
            )
            zero = np.linalg.norm(normal, axis=-1) < 1.0e-8
            normal[zero, 1] = 1.0
            normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
            h = (normal @ R.T)[:, None, :]
            couple(band, t, h @ A, h @ B, (dist[ij, k, None] - 0.00185).clip(max=0), w)


def restore(before, x, g, h):
    # Keep the optimized clavicle, matching the old wrist exactly.
    if not h.any():
        return
    av = x[h, 2] - x[h, 1]
    bv = x[h, 3] - x[h, 2]
    target = before[h, 3] - x[h, 1]
    a, b = norm(av), norm(bv)
    n = unit(target)
    ell = norm(target)
    if np.any(ell >= a + b) or np.any(ell <= abs(a - b)):
        raise ValueError("Wrist contact outside the corrected arm workspace")
    center = (a * a - b * b + ell**2) / (2 * ell)
    side = av - (av * n).sum(-1, keepdims=True) * n
    if (norm(side) < 1.0e-8).any():
        raise ValueError("Singular elbow direction")
    first = center[:, None] * n + np.sqrt(np.maximum(0, a * a - center**2))[
        :, None
    ] * unit(side)
    g[h, 1] = shortest_arc(av, first) @ g[h, 1]
    g[h, 2] = shortest_arc(bv, target - first) @ g[h, 2]
