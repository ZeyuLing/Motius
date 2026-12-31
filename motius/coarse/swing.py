"""Reduce acceleration and jerk between fixed authored events.

Only trajectories of free wrists and ankles may change. All candidates are
built on the execution skeleton. The amount of processing is linear in
the number of frames except for the peak detector on the speed curves.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.signal import find_peaks

from .anatomy import basis
from .bounds import _budget, _timeline
from .envelope import _bound
from .kinematics import heading, norm, tr, vec
from .program import CORE, CORE_TRACKS, positions
from .project import planted


def tube(x, target, limit):
    d = x - target
    return target + d * np.minimum(1.0, limit / np.maximum(norm(d), 1.0e-12))[..., None]


def reach(x, o, r, h):
    # Euclidean projection onto a ball cropped by a horizontal halfspace.
    # If the ordinary ball projection is below h, the closest point lies
    # on the disk centred at the vertical projection of the ball centre.
    y = tube(x, o, r)
    under = y[..., 1] < h
    if not under.any():
        return y
    t = x[under].copy()
    p = o[under].copy()
    radius = np.sqrt(np.maximum(0.0, r[under] ** 2 - (p[:, 1] - h[under]) ** 2))
    p[:, 1] = t[:, 1] = h[under]
    y[under] = tube(t, p, radius)
    return y


def bands(n, coefficient):
    a = np.zeros((len(coefficient), n))
    m = n + 1 - len(coefficient)
    for i, x in enumerate(coefficient):
        for k, y in enumerate(coefficient[i:]):
            a[k, i : i + m] += x * y
    return a


def adj(y, co):
    out = np.zeros((len(y) + len(co) - 1, *y.shape[1:]))
    for i, a in enumerate(co):
        out[i : i + len(y)] += a * y
    return out


def solve(p, ctr, r, level, tol, weight, limited):
    """Split reach, allowed displacement and optional acceleration constraints.

    Each coordinate is solved independently with the same band factorization.
    The final step stays on a segment joining two feasible points.
    """
    n, j = p.shape[:2]
    rho, steps = (5.0, 96) if limited else (3.0, 96)
    acc = np.diff(p, n=2, axis=0)
    d3 = (-1, 3, -3, 1)
    d2 = (1, -2, 1)
    if limited:
        limit = norm(acc).max(axis=0)
        mutable = (tol[:-2] > 0) | (tol[1:-1] > 0) | (tol[2:] > 0)
        cap = limit[None, :] * (1.0 - 0.015 * mutable)
        band = weight * bands(n, d3)
        band[0] += 1.0 + rho * 2.0
        gamma = rho * 2.0
        band[:3] += gamma * bands(n, d2)
        rhs = -weight * adj(np.diff(acc, axis=0), d3)
    else:
        band = np.zeros((4, n))
        band[0] = 1.0 + rho * 2.0
        rhs = np.zeros_like(p)
        square_term(band, rhs, p, d3, weight)
    f = cholesky_banded(band, lower=True, check_finite=False)
    z = w = v = u = np.zeros_like(p)
    h = b = np.zeros_like(acc)
    for i in range(steps):
        before = z
        t = rhs + rho * (v + z - u - w)
        if limited:
            t += gamma * adj(b - h, d2)
        dx = cho_solve_banded((f, True), t.reshape(n, -1), check_finite=False).reshape(
            n, j, 3
        )
        z = tube(p + dx + u, p, tol) - p
        v = reach(p + dx + w, ctr, r, level) - p
        u = u + dx - z
        w = w + dx - v
        if limited:
            a = np.diff(dx, n=2, axis=0)
            b = tube(acc + a + h, 0.0, cap) - acc
            h = h + a - b
        if i % 8 == 7:
            err = max(np.max(abs(v - z)), np.max(abs(dx - z)), np.max(abs(before - z)))
            if limited:
                if max(err, np.max(abs(a - b))) < 3.0e-6:
                    break
            elif err < 2.0e-6:
                break
    return tube(p + v, p, tol)


def square_term(band, rhs, x, coeff, gain):
    y = np.diff(x, n=len(coeff) - 1, axis=0)
    n = len(y)
    for i, a in enumerate(coeff):
        rhs[i : i + n] -= gain * a * y
        for k, b in enumerate(coeff[i:]):
            band[k, i : i + n] += gain * a * b


def lift(x, o, r):
    d = norm(x - o)
    # Signed distance to overextension. Positive component is twice the
    # height of an idealized symmetric elbow above the shoulder-wrist chord.
    return np.sqrt(np.maximum(0.0, r * r - d * d))


def solve4(x, o, r, cent, rad, height, tol, weight=2.0, bend=0.6, rho=6.0, steps=72):
    n, j = x.shape[:2]
    if n < 4 or not tol.any():
        return x
    h = lift(x, o, r)
    xyz = np.concatenate([x, h[..., None] * bend], axis=-1)
    local = xyz.reshape(n, -1)
    band = np.zeros((4, n))
    band[0] = 1.0 + 2.0 * rho
    rhs = np.zeros_like(local)
    square_term(band, rhs, local, [-1.0, 3.0, -3.0, 1.0], weight)
    square_term(band, rhs, local, [1.0, -2.0, 1.0], weight * 0.10)
    # Keep the local swing arc smooth despite shoulder or pelvis translation.
    d = xyz.copy()
    d[..., :3] -= o
    square_term(band, rhs, d.reshape(n, -1), [-1.0, 3.0, -3.0, 1.0], weight * 0.25)
    fac = cholesky_banded(band, lower=True, check_finite=False)
    z = w = v = u = np.zeros_like(xyz)
    protected = tol == 0.0
    # Split the lift and the actual reachable region. The lift need not be
    # exactly realizable at a shoulder, where the clavicle still has freedom.
    for i in range(steps):
        last = z
        a = cho_solve_banded(
            (fac, True), rhs + rho * (v + z - u - w).reshape(n, -1), check_finite=False
        ).reshape(n, j, 4)
        z = a + u
        z[..., :3] = tube(x + z[..., :3], x, tol) - x
        z[protected] = 0.0
        other = a + w + xyz
        vec3 = other[..., :3] - o
        b = np.maximum(0.0, other[..., 3] / bend)
        # Projection to the upper hemisphere for bent arms and the outer
        # planar region for clavicle-extended reaches.
        D = norm(vec3)
        gain = r / np.maximum(1.0e-9, np.sqrt(D * D + b * b))
        prop = o + gain[..., None] * vec3
        flat = (D >= r) & (b <= np.sqrt(np.maximum(0.0, D * D - r * r)))
        prop[flat] = other[..., :3][flat]
        v = np.empty_like(w)
        v[..., :3] = reach(prop, cent, rad, height) - x
        v[..., 3] = (np.where(flat, 0.0, gain * b) - h) * bend
        v[protected] = 0.0
        u = u + a - z
        w = w + a - v
        if (
            i % 8 == 7
            and max(np.max(abs(v - z)), np.max(abs(a - z)), np.max(abs(last - z)))
            < 3.0e-6
        ):
            break
    return tube(x + v[..., :3], x, tol)


def shock(x):
    d = np.diff(x, axis=0)
    acc = np.diff(d, axis=0)
    jerk = np.diff(acc, axis=0)
    v = norm(d)
    return np.array(
        [
            np.max(v, axis=0),
            norm(acc).max(0),
            norm(jerk).max(0),
            np.sqrt(np.mean(norm(jerk) ** 2, axis=0)),
        ]
    )


def peak_wrist(x):
    v = norm(np.diff(x[:, :2], axis=0))
    return gaussian_filter1d(v.max(1), 1.25), np.argmax(
        gaussian_filter1d(v, 1.0, axis=0)
    )


def envelope(p):
    return gaussian_filter1d(30.0 * norm(np.diff(p, axis=0)), 1.0, axis=0)


def beats(v):
    t = find_peaks(v, distance=4, prominence=max(0.8, 0.15 * v.max()))[0]
    return t[v[t] >= 1.5]


def errors(speed, ref, ind, ratio):
    keep = beats(speed)
    # Prominence and the small local velocity maximum protect different events.
    wrong = np.setxor1d(ind, keep, assume_unique=True)
    big = ind[np.abs(speed[ind] - ref[ind]) > ratio * ref[ind] + 1.0e-6]
    half = []
    for t in ind:
        lo = max(0, t - 3)
        hi = t + 4
        if np.argmax(ref[lo:hi]) + lo == t and np.argmax(speed[lo:hi]) + lo != t:
            half.append(t)
    return np.r_[wrong, big, np.asarray(half, dtype=int)]


def feather(times, n):
    ok = np.ones(n, bool)
    ok[times] = False
    ok[times + 1] = False
    tail = distance_transform_edt(ok)
    v = np.clip((tail - 1.0) / 6.0, 0.0, 1.0)
    return 0.125 + 0.875 * v * v * (3.0 - 2.0 * v)


def limbs(p, origin, r):
    height = lift(p, origin, r) * 0.5
    midpoint = (origin + p) * 0.5
    chord = np.concatenate([midpoint, height[..., None]], -1)
    return chord


def quality(p, o, r):
    # Time-major xyz. Form independent metrics for each end point.
    bend = limbs(p, o, r)
    v, a, j, rms = shock(p)
    _q, b, y, energy = shock(bend)
    length = np.sum(norm(np.diff(p, axis=0)), axis=0)
    acc = norm(np.diff(p, n=2, axis=0))
    force = norm(np.diff(p, n=3, axis=0))
    channel = np.stack([v, a, j, rms, y, energy])
    shape = 0.25 * np.mean(acc, axis=0) + np.mean(force, axis=0)
    # Penalize the peak and integrated acceleration of the approximate elbow
    # path, alongside endpoint excursions, without imposing a mean gait.
    useful = (
        0.12 * y + 0.05 * b + 0.12 * j + 0.04 * a + 0.52 * rms + 0.38 * energy + shape
    )
    return channel, useful, length


def candidates(p, c, rig, centers, fixed, beats0, active, cap):
    cent, rad = _bound(c, rig)
    rad = np.maximum(rad + 0.003, norm(p - cent))
    height = np.minimum(
        np.where(active[:, None], [0.035, 0.035, 0.055, 0.055], -np.inf), p[..., 1]
    )
    tol = np.full(fixed.shape, cap, dtype=float)
    tol[beats0] = 0.0
    tol[fixed] = 0.0
    tol[:, 2:][p[:, 2:, 1] < 0.13] = 0.0
    if not tol.any():
        return
    for i in range(4):
        if i == 2:
            yield solve4(p, centers.origin, centers.reach, cent, rad, height, tol)
        else:
            yield solve(
                p,
                cent,
                rad,
                height,
                np.minimum(0.05, tol) if i == 0 else tol,
                (1.2, 5.0, 2.0, 1.5)[i],
                i == 3,
            )


def smooth(program, curves, rig, budget, *, floor=True):
    """Fit the intervals between beats using at most budget metres per tip.

    The inputs and result are world-space curves. Supply the final controls
    after any pelvis correction and before leveling. Only plain endpoint
    programs can be processed. The original curves are never modified.
    """
    cap = _budget(budget)
    p, fixed, e, active = _timeline(program, curves, floor)
    c = np.asarray(curves)
    if rig is None:
        raise ValueError("Swing interpolation requires a target rig")
    if (
        np.any(c[:, CORE:])
        or not set(program.tracks).issubset(CORE_TRACKS)
        or program.arcs
    ):
        raise ValueError("Swing interpolation requires plain endpoint curves")
    shapes = {
        "box",
        "half_extents",
        "cylinder_radius",
        "head_radius",
        "shaft_length",
        "box_size",
        "size",
        "radius",
    }
    if any(shapes.intersection(b) for b in program.bindings):
        raise ValueError("Swing interpolation cannot replace a prop solver")
    out = c.copy()
    if cap == 0.0 or len(p) < 4:
        return out
    c64 = c.astype(float)
    centers = basis(c64, rig)
    o, r = centers.origin, centers.reach
    ratio = 0.06
    base, score, path = quality(p, o, r)
    # Compare adjacent steps with the chord joining their endpoints. A
    # single-frame reversal adds distance without carrying a gesture along
    # its path. Protect the endpoints of both staggered two-frame sums.
    v = norm(np.diff(p, axis=0))
    coherent = 0.5 * (norm(p[2:] - p[:-2]).sum(0) + v[0] + v[-1])
    cancellation = np.maximum(0.0, 0.8 * path - coherent)
    y = planted(p)[1]
    j0, t0 = peak_wrist(p)
    k0 = j0.argmax()
    source = c[:, 9:21].reshape(-1, 4, 3)
    dest = out[:, 9:21].reshape(-1, 4, 3)

    def guard(q):
        a, b = peak_wrist(q)
        return (
            b == t0
            and a.argmax() == k0
            and abs(a[k0] - j0[k0]) <= j0[k0] * ratio + 1.0e-6
        )

    ref = envelope(p)
    anchors = [beats(v) for v in ref.T]
    for z in candidates(p, c64, rig, centers, fixed, e, active, cap):
        loc = vec(tr(heading(c64[:, 3]))[:, None], z[:, :2] - c64[:, None, :3])
        dst = np.concatenate([loc, z[:, 2:]], axis=1).astype(c.dtype)
        same = norm(z - p) == 0.0
        dst[same] = source[same]
        d = dst.astype(float) - source
        x = c.copy()
        block = x[:, 9:21].reshape(-1, 4, 3)
        scale = np.ones(d.shape[:2])
        for step in range(6):
            block[:] = source + d * scale[..., None]
            q = positions(x.astype(float))
            metrics, loss, length = quality(q, o, r)
            good = np.all(metrics[:4] <= base[:4] + 1.0e-7, axis=0)
            good &= np.all(metrics[4:] <= base[4:] + 1.0e-7, axis=0)
            good &= length - path <= 0.055 * path + 1.0e-6
            good &= path - length <= 0.055 * path + cancellation + 1.0e-6
            good &= (planted(q)[1] == y).all(0)
            good &= loss + 1.0e-7 < score
            attenuation = np.full_like(scale, 0.5)
            if good.any():
                speeds = envelope(q)
                for j in np.flatnonzero(good):
                    off = errors(speeds[:, j], ref[:, j], anchors[j], ratio)
                    if len(off):
                        good[j] = False
                        if step < 3:
                            attenuation[:, j] = feather(off, len(c))
            if good[:2].any():
                prev = dest[:, :2].copy()
                ok = False
                # Try the pair first then allow a single arm if the other was better.
                for select in [
                    good[:2].copy(),
                    good[:2] & [True, False],
                    good[:2] & [False, True],
                ]:
                    if not select.any():
                        continue
                    dest[:, :2] = prev
                    dest[:, :2][:, select] = block[:, :2][:, select]
                    if guard(positions(out.astype(float))):
                        good[:2] = select
                        ok = True
                        break
                if not ok:
                    good[:2] = False
                    dest[:, :2] = prev
            if good.any():
                dest[:, good] = block[:, good]
                score[good] = loss[good]
            scale *= attenuation
    result = positions(out.astype(float))
    movement = norm(result - p)
    if (
        not guard(result)
        or not np.array_equal(planted(result)[1], y)
        or np.max(movement) > cap + 1.0e-6
        or movement[fixed].any()
        or movement[e].any()
    ):
        return c.copy()
    return out
