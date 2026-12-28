"""Safely reduce residuals of free limbs on an executed Vicon73 pose.

The variables are increments of world bone rotations. Fixed terminal frames
preserve wrist and foot orientations. A weighted least-squares step couples
positions, rates, accelerations and jerk. The normal equations have four
block diagonals per triangle. Solve the active linearized inequalities in
the much smaller dual system, then check the actual motion before publishing.
Only core programs with unobserved bends and no explicit prop grips qualify.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import maximum_filter1d
from scipy.optimize import nnls

from .balance import _safe, _score, _thresholds
from .continuity import matrix, orthogonalize, rotvec
from .kinematics import BODY73, PARENT, fk, norm, to_global, to_local, tr, unit
from .reach import BODY, B, E, J, T, _adjust, _left, _protect, relink, skew

_ARM = (
    (85, 125, 15, 35, 41, 1.5, 2.0),
    (95, 220, 25, 44, 32, 2.0, 1.0),
    (72, 180, 9, 25, 24, 1.0, 1.0),
)
_LEG = (
    (120, 75, 14, 36, 56, 1.0, 1.0),
    (95, 95, 45, 84, 145, 1.0, 2.0),
    (120, 190, 30, 45, 68, 2.0, 1.0),
    (60, 75, 45, 80, 115, 2.0, 1.0),
)
_TRIGGER = 0.030
_RADIUS = 21
_BLOCK = 192
_HALO = 4


class _Bands:
    """Rows of D^r (J delta) + residual. Accumulate only the r+1 diagonals."""

    def __init__(self, n, k, reg=1.0):
        self.b = np.zeros((4, n, k, k))
        self.b[0] += np.eye(k) * np.broadcast_to(reg, (n,))[:, None, None]
        self.g = np.zeros((n, k))

    def add(self, J, D, r, w):
        if np.isscalar(w) and not w:
            return
        m = len(D)
        co = [(-1) ** (r - i) * math.comb(r, i) for i in range(r + 1)]
        U = tr(J)
        W = np.asarray(w)
        for i, h in enumerate(co):
            p = slice(i, i + m)
            a = U[p] * W * h
            self.g[p] -= (a @ D[..., None])[..., 0]
            for j in range(i + 1):
                self.b[i - j, p] += co[j] * (a @ J[j : j + m])

    def solve(self, ineq=()):

        n, k = self.g.shape
        mat = np.zeros((n, k, 4 * k))
        i, j = np.tril_indices(k)
        mat[:, j, i - j] = self.b[0, :, i, j].T
        ii = np.arange(k)[None, :]
        jj = ii.T
        for d in range(1, 4):
            mat[:-d, jj, d * k + ii - jj] = self.b[d, d:].transpose(0, 2, 1)
        rhs = np.stack([self.g] + [c for c, l in ineq]).reshape(len(ineq) + 1, -1).T
        q = solveh_banded(
            mat.reshape(-1, 4 * k).T,
            rhs,
            lower=True,
            overwrite_ab=True,
            check_finite=False,
        )
        if not ineq:
            return q[:, 0].reshape(n, k)
        a = rhs[:, 1:].T
        gram = a @ q[:, 1:]
        mult = np.sqrt(np.maximum(np.diag(gram), 1.0e-16))
        gram = gram / mult[:, None] / mult[None, :]
        debt = (a @ q[:, 0] - np.asarray([lim for c, lim in ineq])) / mult
        r = np.linalg.cholesky(gram + np.eye(len(a)) * 1.0e-5)
        y = np.linalg.solve(r, debt)
        coeff = nnls(r.T, y, maxiter=1000)[0] / mult
        return (q[:, 0] - q[:, 1:] @ coeff).reshape(n, k)


def _adj(x):
    q = np.zeros((len(x) + 1, *x.shape[1:]))
    q[1:] += x
    q[:-1] -= x
    return q


def _linear_bound(constraints, now, ref, J, use, order, margin):
    """Bound the sum of Euclidean norms of a temporal difference."""
    z = np.diff(now, n=order, axis=0)
    prev = np.diff(ref, n=order, axis=0)
    w = unit(z)
    for i in range(order):
        w = _adj(w)
    k = np.einsum("ntc,ntck->nk", w, J) * use[:, None]
    if norm(k).max() < 1.0e-8:
        return
    avail = (norm(prev) - norm(z)).sum()
    touched = use
    for i in range(order):
        touched = touched[1:] | touched[:-1]
    reserve = margin * norm(prev)[touched].sum()
    constraints.append((k, avail - reserve))


def _robust(r, base=0.01, alpha=0.75):
    u = norm(r.reshape(len(r), -1, 3))
    return np.repeat((base / np.maximum(0.2 * base, u)) ** alpha, 3, axis=1)[:, None, :]


def _chain(leg):
    """World rotation controls, their incidence on local rotations, and descendants."""
    if leg is None:
        links = J
        sites = BODY
        js = np.array([0, 1])
    else:
        links = np.array([B[leg], E[leg]])
        sites = np.arange(B[leg], T[leg] + 2)
        js = np.array([leg])
    ang = (sites[:, None] == links) * 1.0 - (PARENT[sites, None] == links)
    pos = np.zeros((len(PARENT), len(links)))
    for j in range(1, len(pos)):
        pos[j] = pos[PARENT[j]] + (PARENT[j] == links)
    return links, sites, js, ang, pos[sites]


def _propose(g, x, root, y, hard, b, use, opts, p, anchor, leg):
    # The two arms share the trunk. Separate legs have no common variable.
    links, sites, js, incidence, down = _chain(leg)
    n = len(x)
    upper = leg is None
    k = 3 * len(links)
    parents = PARENT[sites]
    tips = T[js]
    pick = np.searchsorted(sites, tips)
    target, rate, ang, acc, jerk, peak, reg = opts
    steps = (0, 3, 6, 9) if upper else (0, 3, 8)
    eye = np.broadcast_to(np.eye(k), (n, k, k))
    initial = tr(g[:, parents]) @ g[:, sites]
    speed_cap = norm(rotvec(initial[1:] @ tr(initial[:-1]))).max()
    scale = np.repeat(np.where(links < 4, 0.8, 1.0), 3)
    e0 = x[:, tips] - y
    roi = np.maximum(
        1.0, np.minimum(6.0, (norm(e0) / (0.027 if upper else 0.019)) ** peak)
    )
    if upper:
        floor = np.column_stack([p[:, 39:63, 1].min(1), p[:, 12:36, 1].min(1)])
        nearby = pick
    else:
        # The ankle and descendants share a displacement.
        joint = BODY73[tips[0]]
        floor = np.column_stack([p[:, joint - 1, 1], p[:, joint : joint + 3, 1].min(1)])
        nearby = np.array([1, 2])
    low = np.minimum(0.0012, floor) - floor
    spent = np.maximum(0.001, norm(e0).max(0) * 0.99)
    margin = 0.001 if upper else 0.006
    w = np.zeros((n, k))
    frames = g.copy()
    points = x
    for step in range(steps[-1] + 1):
        left = _left((w * scale).reshape(n, -1, 3))
        jac = skew(points[:, links + 1] - points[:, links]) @ left
        dx = np.einsum("ij,njbc->nibjc", down, jac).reshape(n, len(sites), 3, k) * scale
        rz = tr(frames[:, parents])[:, :, None] @ left[:, None]
        dq = (
            np.einsum("ij,nijbc->nibjc", incidence, rz).reshape(n, len(sites), 3, k)
            * scale
        )
        action = tr(frames[:, parents]) @ frames[:, sites]
        omega = rotvec(action[1:] @ tr(action[:-1]))
        ts = dx[:, pick]
        err = points[:, tips] - y
        velocity = np.diff(err, axis=0).reshape(n - 1, -1)
        accel = np.diff(points[:, sites], n=2, axis=0).reshape(n - 2, -1)
        kick = np.diff(accel, axis=0)
        delta = np.diff(omega, axis=0).reshape(n - 2, -1)
        damp = reg * (80 if upper else 70)
        box = _Bands(n, k, np.where(use, damp, 1.0e11))
        box.g -= damp * w
        # A large weight keeps the linearization near a pinned wrist. Exact
        # restoration happens in the nonlinear pass before the safety check.
        weight = np.where(hard[:, js], 9.0e7, target**2 * roi)
        err_lock = np.where(hard[:, js, None], points[:, tips] - x[:, tips], err)
        box.add(
            ts.reshape(n, -1, k),
            err_lock.reshape(n, -1),
            0,
            np.repeat(weight, 3, axis=-1)[:, None],
        )
        box.add(ts.reshape(n, -1, k), velocity, 1, rate**2 * _robust(velocity))
        box.add(dx.reshape(n, -1, k), accel, 2, acc**2 * _robust(accel, 0.012))
        box.add(dx.reshape(n, -1, k), kick, 3, jerk**2 * _robust(kick, 0.01))
        box.add(
            dq.reshape(n, -1, k),
            omega.reshape(n - 1, -1),
            1,
            (0.14 if upper else 0.10) * ang**2,
        )
        box.add(dq.reshape(n, -1, k), delta, 2, ang**2)
        box.add(eye, np.diff(w, n=2, axis=0), 2, reg * (170 if upper else 150))
        st = []
        for order in (0, 1):
            _linear_bound(st, err, e0, ts, use, order, margin)
        for order in (2, 3):
            _linear_bound(st, points[:, sites], x[:, sites], dx, use, order, margin)
        _linear_bound(st, points[:, tips], x[:, tips], ts, use, 3, margin)

        def limit(t, gradient, room, st=st, w=w):
            h = np.zeros_like(w)
            h[t] = gradient
            st.append((h, room))

        speed = norm(omega)
        edge = use[1:] | use[:-1]
        for t, j in zip(
            *np.where((speed > 0.92 * speed_cap) & edge[:, None]), strict=True
        ):
            h = np.zeros_like(w)
            vv = unit(omega[t, j])
            h[t + 1] = vv @ dq[t + 1, j]
            h[t] = -vv @ dq[t, j]
            st.append((h * use[:, None], speed_cap * 0.996 - speed[t, j]))
        if upper:
            for t in np.flatnonzero(use & (norm(points[:, 7] - anchor) > 0.035)):
                diff = points[t, 7] - anchor[t]
                limit(t, unit(diff) @ dx[t, 6], 0.059 - norm(diff))
            for t, j in zip(
                *np.where(use[:, None] & ~hard[:, js] & (norm(err) > 0.75 * spent)),
                strict=True,
            ):
                limit(t, unit(err[t, j]) @ ts[t, j], spent[j] - norm(err[t, j]))
        disp = points[:, sites[nearby], 1] - x[:, sites[nearby], 1]
        free = use[:, None] & ~hard[:, js] if upper else use[:, None]
        for t, j in zip(*np.where(free & (disp - low < 0.032)), strict=True):
            limit(t, -dx[t, nearby[j], 1], disp[t, j] - low[t, j])
        # Degenerate directions leave the last accepted animation intact.
        try:
            incw = box.solve(st)
        except (RuntimeError, np.linalg.LinAlgError):
            return
        incw[~use] = 0.0
        mx = max(1.0e-8, norm(incw.reshape(n, -1, 3)).max())
        w += incw * (min(0.58, 0.108 / mx) if upper else min(0.45, 0.079 / mx))
        turn = (w * scale).reshape(n, -1, 3)
        frames[:, links] = matrix(turn) @ g[:, links]
        points = fk(frames, b, root)
        if step in steps:
            yield turn


def _candidate(q, g, x, r, b, hard, use, leg, w):
    frames = g.copy()
    links, sites, *_ = _chain(leg)
    frames[:, links] = matrix(w) @ g[:, links]
    if leg is None and hard[:, :2].any():
        z = fk(frames, b, r)
        z = _protect(frames, z, b, r, x, x[:, T], hard)
        y = np.where(hard[..., None], x[:, T], z[:, T])
        trial = z.copy()
        for j in (0, 1):
            if hard[:, j].any():
                _adjust(frames, trial, b, j, y[:, j])
        restored = frames.copy()
        relink(restored, trial, z, b, y[:, :2])
        for j in (0, 1):
            for v in (B[j], E[j]):
                frames[hard[:, j], v] = restored[hard[:, j], v]
    if leg is not None:
        sites = sites[:-1]
    out = q.copy()
    cols = BODY73[sites]
    candidate = to_local(frames)[:, sites]
    out[:, cols] = np.where(use[:, None, None, None], candidate, q[:, cols])
    return out


def _variants(q, trial, hard, leg, use):
    """Offer a fixed spine when one hand must stay attached.

    The opposite clavicle has the same world parent for both poses. Keeping
    a whole chain avoids cancellation when storing contacts as float32.
    """
    yield trial
    if leg is None and np.any(hard[:, :2] & use[:, None]):
        exact = trial.copy()
        for j in (0, 1):
            fixed = hard[:, j] & use
            if fixed.any():
                chain = BODY73[[1, 2, 3, 4, *range(T[j] - 3, T[j] + 1)]]
                ind = np.ix_(fixed, chain)
                exact[ind] = q[ind]
        yield exact


def _quality(q, xyz, y, js):
    local = q[:, BODY73].astype(float)
    step = rotvec(local[1:] @ tr(local[:-1]))
    v = norm(step)
    back = (v[:-1] + v[1:] - norm(step[1:] + step[:-1])) * 0.5
    return np.r_[_score(q, xyz, y, js, slice(None)), back.max()]


def _block(out, rig, seg, use, hard, anchor, leg, limits):
    q = out.local[seg]
    r = out.root[seg]
    dtype = np.result_type(q, r, rig.offsets)
    js = np.array([0, 1] if leg is None else [leg])
    y = out.goals[seg][:, js].astype(float)
    b = rig.body.astype(float)
    g = to_global(orthogonalize(q[:, BODY73]))
    x = fk(g, b, r)
    # Accumulate all parent rotations in the world position dtype. Casting
    # just the root is insufficient: rounding each bone to float32 can
    # change a contact decision even when the positions are float64.
    p = rig.positions(q.astype(dtype, copy=False), r)
    before = _quality(q, p, y, js)
    peak = best = before[: len(js)].max()
    # With the hip fixed, a target outside the sphere cannot get closer.
    if leg is not None:
        a = B[leg]
        excess = norm(y[:, 0] - x[:, a]) - norm(b[a + 1 : a + 3]).sum()
        if excess.max() > peak - 0.0005:
            return
    selection = None
    for opts in _ARM if leg is None else _LEG:
        for w in _propose(g, x, r, y, hard, b, use, opts, p, anchor, leg):
            safe = min(
                1.0, (0.28 if leg is None else 0.24) / max(norm(w).max(), 1.0e-8)
            )
            for factor in (
                (1.0, 0.72, 0.41, 0.21) if leg is None else (1.0, 0.68, 0.35, 0.125)
            ):
                candidate = _candidate(q, g, x, r, b, hard, use, leg, w * safe * factor)
                for trial in _variants(q, candidate, hard, leg, use):
                    pos = rig.positions(trial.astype(dtype, copy=False), r)
                    diff = norm(pos[:, BODY73[T[js]]] - y)
                    if diff.max() >= best - 0.0001:
                        continue
                    if not np.isfinite(pos).all():
                        continue
                    if norm(pos[:, 7] - anchor).max() > 0.0600001:
                        continue
                    if (
                        leg is not None
                        and norm(pos[:, BODY73[E[leg]]] - p[:, BODY73[E[leg]]]).max()
                        > 0.095
                    ):
                        continue
                    if (np.minimum(0.001, p[..., 1]) - pos[..., 1]).max() > 1.0e-7:
                        continue
                    if (
                        norm(pos[:, BODY73[T]] - p[:, BODY73[T]])[hard].max(initial=0)
                        > 2.0e-7
                    ):
                        continue
                    if not _safe(q, trial, limits):
                        continue
                    if not np.all(_quality(trial, pos, y, js) <= before + 1.0e-7):
                        continue
                    selection = trial
                    best = diff.max()
        if best < 0.018:
            break
    if selection is not None and best < peak - 0.0005:
        q[:] = selection
        # The exported residual corresponds to the published storage dtype.
        xyz = rig.positions(q, out.root[seg])
        out.residual[seg] = norm(xyz[:, BODY73[T]] - out.goals[seg])


def _intervals(error, mask):
    """Cut outside a correction when an equal-size halo would split a peak."""
    n = len(mask)
    a = 0
    while a < n:
        end = min(a + _BLOCK, n)
        if end < n and mask[end - 1] and mask[end]:
            # Move left to the nearest inactive gap, or the shallowest
            # trough on sustained errors. A block still advances by >= half.
            start = a + _BLOCK // 2
            edges = np.arange(start, end + 1)
            frozen = ~mask[edges - 1] & ~mask[edges]
            if frozen.any():
                end = int(edges[frozen][-1])
            else:
                sl = slice(start - _HALO, min(n, end + _HALO))
                scores = maximum_filter1d(error[sl], 2 * _HALO)
                window = scores[_HALO : _HALO + len(edges)]
                end = int(edges[-1 - np.argmin(window[::-1])])
        yield a, end
        a = end


def reduce_excursions(out, rig, anchor):
    """Work on bounded intervals with frozen halos enclosing all affected differences."""
    n = len(out.local)
    if n < 6 or out.residual.max() <= _TRIGGER:
        return
    hard = out.support | out.required
    # Do not move an already solved hand when adjusting its counterpart
    # via the shared spine. This is local to the solve, not a new binding.
    hard[:, :2] |= out.residual[:, :2].max(axis=0) < 1.0e-5
    for leg in (None, 2, 3):
        js = np.array([0, 1] if leg is None else [leg])
        error = np.where(hard[:, js], 0, out.residual[:, js]).max(1)
        if error.max() <= _TRIGGER:
            continue
        limits = _thresholds(out.local) if n > _BLOCK else None
        mask = maximum_filter1d(error, 2 * _RADIUS + 1) > 0.022
        if leg is not None:
            mask &= ~hard[:, leg]
        # Freeze both sides outside the owned interval, including the previous
        # correction if it touched the previous interval's end.
        for a, stop in _intervals(error, mask):
            if error[a:stop].max() <= _TRIGGER:
                continue
            left = max(0, a - _HALO)
            end = min(n, stop + _HALO)
            seg = slice(left, end)
            use = mask[seg].copy()
            use[: a - left] = False
            use[stop - left :] = False
            if len(use) >= 6 and use.any():
                _block(out, rig, seg, use, hard[seg], anchor[seg], leg, limits)
