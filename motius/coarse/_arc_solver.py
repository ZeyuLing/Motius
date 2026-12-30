"""Sparse directions on a fixed shoulder–wrist or hip–ankle circle.

Each unknown is one angle. The normal matrix has seven diagonals,
independent of take length. All positions are in metres, time in frames.
"""

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.spatial.transform import Rotation

from .kinematics import (
    BASES,
    BENDS,
    BODY73,
    REST,
    TIPS,
    norm,
    shortest_arc,
    tr,
    trunk,
    unit,
    vec,
)


def axes(c):
    hips = trunk(c[:, 3], c[:, 6], c[:, 8])
    chest = trunk(c[:, 3] + c[:, 5], c[:, 4], c[:, 7])
    return np.stack([chest, chest, hips, hips], axis=1) @ REST.T


def dot(x, y):
    return (x * y).sum(-1)


def limb(pos):
    a, b, t = [pos[:, BODY73[k]] for k in (BASES, BENDS, TIPS)]
    distance = norm(t - a)
    axis = unit(t - a)
    off = (b - a) - axis * dot(b - a, axis)[..., None]
    return axis, unit(off), norm(off), distance


def right(axis, chart):
    first = np.eye(3)[chart % 3]
    x = first - axis * dot(first, axis)[..., None]
    t = unit(x)
    return t, np.cross(axis, t), norm(x)


def pack(pos, c, t):
    """Encode the observed bend using one of three nonsingular angle charts."""
    world, ray, radius, reach = limb(pos[t])
    inv = tr(axes(c[t].astype(float)))
    axis = vec(inv, world)
    pole = vec(inv, ray)
    ok = (radius > 0.015) & (reach > 0.015)
    chart = np.argmin(abs(axis), axis=-1)
    u, v, _ = right(axis, chart)
    phi = np.arctan2(dot(v, pole), dot(u, pole))
    values = np.rint(phi * (32 / np.pi)).astype(int) % 64
    return np.where(ok, 64 * chart + values, 255).astype(np.uint8)


def read(codes, axis):
    u, v, span = right(axis, codes // 64)
    phi = (codes % 64)[..., None] * (np.pi / 32)
    return np.cos(phi) * u + np.sin(phi) * v, (codes < 192) & (span > 0.4)


def differential(n, coef, w):
    m = len(coef)
    out = np.zeros((4, n, 4))
    if n < m:
        return out
    for j, a in enumerate(coef):
        for i, b in enumerate(coef[j:]):
            out[i, j : j + n - m + 1] += a * b * w
    return out


def linear(h, z):
    ans = h[0] * z
    for i in range(1, min(len(z), 4)):
        ans[i:] += h[i, :-i] * z[:-i]
        ans[:-i] += h[i, :-i] * z[i:]
    return ans


def solve(h, rhs):
    a = np.empty_like(rhs)
    for k in range(4):
        factor = cholesky_banded(
            h[: min(4, len(rhs)), :, k], lower=True, check_finite=False
        )
        a[:, k] = cho_solve_banded((factor, True), rhs[:, k], check_finite=False)
    return a


def directions(x, c, t, data):
    axis, ray, r, h = limb(x)
    frame = axes(c[t].astype(float))
    pole, valid = read(data, vec(tr(frame), axis[t]))
    target = vec(frame, pole)
    tangent = np.cross(axis, ray)
    u, v = dot(target, ray[t]), dot(target, tangent[t])
    polar = np.arctan2(v, u)
    power = u * u + v * v
    visible = valid & (h[t] > 0.015) & (power > 0.08)
    quality = np.minimum(1.0, r[t] / 0.044) ** 2 * np.minimum(1.0, h[t] / 0.10)
    weights = np.where(visible, quality, 0.0)
    return ray, tangent, r, h, t, polar, weights, visible


def noise(t, a, w):
    # Estimate short-range fluctuations by the interpolation residual of
    # independently written poses. Values in radians, no scene labels.
    z = np.full_like(w, 0.14)
    if len(t) < 3:
        return z
    for k in range(w.shape[1]):
        alive = w[:, k] > 0.6
        tk = t[alive]
        v = a[alive, k]
        if len(v) < 3:
            continue
        p = (tk[1:-1] - tk[:-2]) / (tk[2:] - tk[:-2])
        res = v[1:-1] - ((1 - p) * v[:-2] + p * v[2:])
        mag = abs(res) / np.sqrt(1.0 + p**2 + (1 - p) ** 2)
        point = np.median(mag) * 1.4826
        z[:, k] = min(0.44, max(0.014, point))
    return z


def demean(term, cutoff=0.42):
    """Remove a constant offset, separately for each of the four limbs."""
    ray, tan, r, h, t, z, w, valid = term

    def mean(score):
        v = (score * np.exp(1j * z)).sum(0)
        return np.angle(v), np.abs(v) / np.maximum(1.0e-9, score.sum(0))

    def angle(y):
        return np.arctan2(np.sin(y), np.cos(y))

    mu, coh = mean(w)
    for _ in range(3):
        residual = angle(z - mu)
        score = 1.0 / np.sqrt(1.0 + (residual / 0.26) ** 2)
        mu, coh = mean(w * score)
    y = angle(z - mu)
    sigma = noise(t, y, w)
    radius = np.maximum(cutoff, 1.2 * sigma)
    weight = w / (1.0 + (y / radius) ** 4)
    reliable = ((w > 0.05).sum(0) >= 2) & (coh > 0.32)
    return (ray, tan, r, h, t, y, weight, valid), sigma[0], reliable


def gradient(x, g, q, rig, twist):
    a, b, t = [BODY73[p] for p in [BASES, BENDS, TIPS]]
    axis = unit(x[:, t] - x[:, a])
    spans = unit(np.stack([x[:, b] - x[:, a], x[:, t] - x[:, b]], axis=2))
    # Instantaneous world angular velocity per unit bend rotation.
    ax = axis[:, :, None, :]
    w = (
        ax
        + (np.asarray(twist) - 1.0)[None, None, :, None]
        * spans
        * dot(ax, spans)[..., None]
    )
    # Local angular velocities, expressed in the corresponding parent frames.
    omega = np.stack((w[:, :, 0], w[:, :, 1] - w[:, :, 0], -w[:, :, 1]), axis=2)
    indexes = np.stack([a, b, t], axis=1)
    relative = vec(tr(g[:, rig.parents[indexes]]), omega)
    joint = q[:, indexes]
    rates = joint[1:] @ tr(joint[:-1])
    rot = (
        Rotation.from_matrix(rates.reshape(-1, 3, 3))
        .as_rotvec()
        .reshape(len(x) - 1, 4, 3, 3)
        if len(x) > 1
        else np.empty((0, 4, 3, 3))
    )
    return relative, rot


def penalty(direction, velocity, strength, k1, k2, base, rhs):
    # Linearize the angular rates of all three joints with respect to the same
    # scalar rotation about a fixed end-to-end axis. Preserve the five-diagonal
    # structure, including the two neighboring rate constraints per frame.
    n = len(direction)
    field = direction * strength[..., None, None]
    for coef, y, lambda0, scale in [
        ((-1.0, 1.0), velocity, k1, 0.13),
        ((1.0, -2.0, 1.0), np.diff(velocity, axis=0), k2, 0.09),
    ]:
        if not lambda0 or n < len(coef):
            continue
        weight = lambda0 * (0.2 + np.minimum(8.0, np.square(norm(y) / scale)))
        m = len(y)
        for i, u in enumerate(coef):
            a = field[i : i + m] * u
            rhs[i : i + m] -= (weight * dot(a, y)).sum(-1)
            for j, v in enumerate(coef[i:]):
                b = field[i + j : i + j + m] * v
                base[j, i : i + m] += (weight * dot(a, b)).sum(-1)


def solve_arc(x, term, angular, relative):
    """Fit sparse directions and regularize the resulting motion in FK space."""
    if relative:
        term, vol, keep = demean(term)
        sigma = 1.25 * vol
        gain = 1.0 / (1.0 + (vol / 0.22) ** 3)
        smoothing, k1, k2 = 6.0, 0.14, 0.08
    else:
        sigma = 0.0
        gain = 1.0
        smoothing, k1, k2 = 5.0, 0.08, 0.05
        keep = (term[6] > 0.0).any(axis=0)
    ray, tangent, r, h, t, a, w, _ = term
    limit = 0.94
    n = len(x)
    prior = 0.01 + np.square(sigma / 0.16) * 0.13
    scale = smoothing * (1.0 + np.square(sigma / 0.10))
    z = np.clip(a, -limit, limit)
    base = differential(n, [1.0, -1.0], scale * 0.10) + differential(
        n, [1.0, -2.0, 1.0], scale
    )
    base[0] += prior * (1.0 + 0.15 / (np.maximum(r, 0.004) / 0.017) ** 2)
    base[0, t] += w
    rhs = np.zeros((n, 4))
    rhs[t] = w * z * gain
    strength = np.minimum(1.0, h / 0.07) * np.minimum(1.0, r / 0.012)
    penalty(*angular, strength, k1, k2, base, rhs)
    theta = solve(base, rhs).clip(-limit, limit)
    if n >= 4:
        center = x[:, BODY73[BENDS]] - 0.75 * x[:, :1]
        for _ in range(3):
            real = theta * strength
            sn = np.sin(real)[..., None]
            cs = np.cos(real)[..., None]
            y = center + r[..., None] * ((cs - 1.0) * ray + sn * tangent)
            dy = (r * strength)[..., None] * (cs * tangent - sn * ray)
            d = np.diff(y, n=3, axis=0)
            weight = 0.25 / (0.14**2 * np.sqrt(1.0 + (norm(d) / 0.018) ** 2))
            op = differential(n, [1.0, -3.0, 3.0, -1.0], weight)
            grad = linear(base, theta) - rhs
            corr = linear(op[..., None], y)
            grad += dot(dy, corr)
            hess = base.copy()
            for lag in range(4):
                m = n - lag
                hess[lag, :m] += op[lag, :m] * dot(dy[lag:], dy[:m])
            theta = (theta - solve(hess, grad)).clip(-limit, limit)
    return theta * strength * keep[None, :]


def apply(q, g, x, rig, angle, *, floor=True, twist=(0.5, 0.5)):
    a, b, t = (BODY73[k] for k in (BASES, BENDS, TIPS))
    axis, ray, r, _h = limb(x)
    tangent = np.cross(axis, ray)

    def offset(theta):
        return r[..., None] * (
            (np.cos(theta) - 1.0)[..., None] * ray + np.sin(theta)[..., None] * tangent
        )

    real = angle.copy()
    shift = offset(angle)
    if floor:
        low = np.minimum(0.0, x[:, b, 1])
        unsafe = shift[..., 1] + x[:, b, 1] < low
        if unsafe.any():
            lo = np.zeros_like(angle)
            hi = np.ones_like(angle)
            for _ in range(19):
                mid = (lo + hi) * 0.5
                safe = offset(angle * mid)[..., 1] + x[:, b, 1] >= low
                lo = np.where(safe, mid, lo)
                hi = np.where(safe, hi, mid)
            real = np.where(unsafe, angle * lo, angle)
            shift = offset(real)
    new = g.copy()
    for j, k, base, end, s in [(0, a, a, b, 1.0), (1, b, b, t, -1.0)]:
        old = x[:, end] - x[:, base]
        arc = shortest_arc(old, old + shift * s)
        if np.any(twist[j]):
            bone = unit(old)
            roll = 2.0 * np.arctan(dot(axis, bone) * np.tan(0.5 * real)) * twist[j]
            matrix = (
                Rotation.from_rotvec((bone * roll[..., None]).reshape(-1, 3))
                .as_matrix()
                .reshape(arc.shape)
            )
            arc = arc @ matrix
        new[:, k] = arc @ g[:, k]
    # The decoder may have multiplied several float32 rotation matrices.
    # A transpose then differs from an inverse by enough to move distal
    # fingers. Solve only the three local matrices of each changed chain.
    result = q.copy()
    for k in (a, b, t):
        local = np.linalg.solve(new[:, rig.parents[k]], new[:, k])
        result[:, k] = np.where((abs(real) > 1.0e-12)[..., None, None], local, q[:, k])
    return result
