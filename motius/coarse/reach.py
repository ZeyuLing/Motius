"""Reduce large free-wrist excursions on a fixed skeleton and root.

Solve in the nine world rotations of the spine, shoulders and arms.
Global pelvis, chest, head, wrists, all finger locals and lower-body
rotations stay fixed. The position and rotation Jacobians couple frames
through velocity and acceleration factors. Each normal system is block
pentadiagonal. Always test the candidate in full forward kinematics.
"""

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from .balance import _score
from .continuity import matrix, orthogonalize, rotvec
from .hinge import _dynamics
from .kinematics import (
    BASES,
    BENDS,
    BODY73,
    PARENT,
    TIPS,
    fk,
    norm,
    shortest_arc,
    to_global,
    to_local,
    tr,
    unit,
    vec,
)
from .project import _clavicle, runs

A = np.array([12, 8])
B = np.array(BASES)
E = np.array(BENDS)
T = np.array(TIPS)


def cap(v, limit):
    return v * np.minimum(1.0, limit / np.maximum(norm(v), 1.0e-10))[..., None]


def relink(g, x, old, b, target):
    base, joint, end = B[:2], E[:2], T[:2]
    # Preserve the old pole by parallel transport. No pole re-estimation.
    p = x[:, base]
    d = target - p
    ray = unit(d)
    a, k = norm(b[joint]), norm(b[end])
    length = np.clip(norm(d), abs(a - k) + 1e-9, a + k - 1e-9)
    ctl = (a * a - k * k + length * length) / (2 * length)
    bend = np.sqrt(np.maximum(0.0, a * a - ctl * ctl))
    oldray = unit(old[:, end] - old[:, base])
    v = old[:, joint] - old[:, base]
    pole = v - (v * oldray).sum(-1, keepdims=True) * oldray
    ref = shortest_arc(oldray, ray)
    pole = vec(ref, unit(pole))
    pole -= ray * (ray * pole).sum(-1, keepdims=True)
    bad = norm(pole) < 1.0e-7
    if bad.any():
        pole[bad] = np.cross(ray[bad], np.eye(3)[np.argmin(abs(ray[bad]), -1)])
    w = ray * ctl[..., None] + unit(pole) * bend[..., None]
    v2 = old[:, end] - old[:, joint]
    g[:, base] = shortest_arc(v, w) @ g[:, base]
    g[:, joint] = shortest_arc(v2, ray * length[..., None] - w) @ g[:, joint]


J = np.array([1, 2, 3, 8, 9, 10, 12, 13, 14])
K = 3 * len(J)
TIP = np.array([15, 11])
BODY = np.arange(1, 16)


def skew(v):
    return np.cross(np.eye(3), v[..., None, :]).swapaxes(-1, -2)


def incidence():
    ang = np.zeros((16, len(J)))
    pos = ang.copy()
    for j in BODY:
        par = PARENT[j]
        ang[j] = (J == j).astype(float) - (J == par)
        pos[j] = pos[par] + (J == par)
    return ang[1:], pos[1:]


ANG, POS = incidence()


def diff_adj(y):
    return (
        np.vstack((y, np.zeros((2, y.shape[1]))))
        - 2 * np.pad(y, ((1, 1), (0, 0)))
        + np.vstack((np.zeros((2, y.shape[1])), y))
    )


def _solve(B, H, s, w, d, C, A, loc, V, F):
    """Minimize the damped Gauss-Newton model including D2 and D1 residuals.

    C, V are Jacobians per frame. A and F are the current residuals
    of second and first differences. loc contains the current increments.
    Boundary damping acts like zero padding outside the correction region.
    """
    n, k = H.shape
    i, j = np.tril_indices(k)
    m = np.zeros((n * k, 3 * k))
    x = m.reshape(n, k, -1)
    if n >= 3:
        # Linearized acceleration of the output, in metric and joint space.
        u = tr(C)
        q = np.diff((C @ loc[..., None])[..., 0], 2, axis=0) - A

        D = np.zeros(n)
        D[:-2] += 1
        D[1:-1] += 4
        D[2:] += 1
        A1 = np.zeros(n - 1)
        A1[:-1] -= 2
        A1[1:] -= 2
        H = H + (u @ diff_adj(q)[..., None])[..., 0]
        B = B + (u @ C) * D[:, None, None]
        a = np.arange(k)[None, :]
        b = a.T
        x[:-1, b, k + a - b] = (u[:-1] @ C[1:]) * A1[:, None, None]
        x[:-2, b, k * 2 + a - b] = u[:-2] @ C[2:]
        z = np.diff((V @ loc[..., None])[..., 0], axis=0) - F
        adj = tr(V)
        H = (
            H
            + (
                adj
                @ (np.pad(z, ((1, 0), (0, 0))) - np.pad(z, ((0, 1), (0, 0))))[..., None]
            )[..., 0]
        )
        mult = np.full(n, 2.0)
        mult[0] = mult[-1] = 1.0
        B = B + (adj @ V) * mult[:, None, None]
        x[:-1, b, k + a - b] -= adj[:-1] @ V[1:]
    x[:, j, i - j] = B[:, i, j]
    m[:, 0] += np.broadcast_to((w + 2 * s + 6 * d)[:, None], H.shape).ravel()
    m[:, k] += -s - 4 * d
    m[:, 2 * k] += d
    return solveh_banded(
        m.T, H.ravel(), lower=True, check_finite=False, overwrite_ab=True
    ).reshape(n, k)


def _left(phi):
    """Left Jacobian of the exponential map at a world rotation update."""
    R = skew(-phi)
    theta = norm(phi)[..., None, None]
    safe = np.maximum(theta, 1.0e-5)
    return (
        np.eye(3)
        + R * (0.5 * np.sinc(theta / (2 * np.pi)) ** 2)
        + (R @ R)
        * np.where(
            theta < 1.0e-4,
            1 / 6 - theta**2 / 120,
            (safe - np.sin(safe)) / (safe**3),
        )
    )


def _compute(
    old,
    b,
    r,
    g,
    goals,
    hard,
    avoid,
    *,
    bend=0.16,
    step=0.12,
    price=0.008,
    diff=2.0,
    acc=20.0,
    rounds=4,
    metric=25.0,
    angular=7.0,
    rate=235.0,
):
    n = len(old)
    space = np.repeat([bend if j < 4 else step for j in J], 3)
    x = old
    d = np.zeros((n, K))
    W = np.where(hard[:, :2], 0.00016, price)
    weight = np.maximum(1.0, np.square(norm(goals - old[:, T]).max(1) / 0.092))
    gw = g.copy()
    for _ in range(rounds):
        phi = (d * space).reshape(n, -1, 3)
        left = _left(phi)
        # Left Jacobian of the exponential map for small increments.
        jac = skew(x[:, J + 1] - x[:, J]) @ left
        dx = np.einsum("ij,njbc->nibjc", POS, jac).reshape(n, len(BODY), 3, -1) * space
        dq = tr(gw[:, PARENT[BODY]])[:, :, None] @ left[:, None]
        dq = np.einsum("ij,nijbc->nibjc", ANG, dq).reshape(n, len(BODY), 3, -1) * space
        Jx = dx[:, TIP - 1]
        err = goals[:, :2] - x[:, TIP]
        b0 = (err + np.einsum("nk,nirk->nir", d, Jx)) / W[..., None]
        A = (Jx / W[..., None, None]).reshape(n, -1, K)
        mat = tr(A) @ A
        rhs = np.einsum("nuk,nu->nk", A, b0.reshape(n, -1))
        loc = to_local(gw)[:, BODY]
        turns = rotvec(loc[1:] @ tr(loc[:-1]))
        vel = np.diff(x[:, BODY], axis=0)
        c = np.concatenate([dx * metric, dq * angular], 1).reshape(n, -1, K)
        a = np.diff(np.concatenate([vel * metric, turns * angular], 1), axis=0).reshape(
            n - 2, -1
        )
        V = Jx.reshape(n, 6, -1) * rate
        F = np.diff(-err, axis=0).reshape(n - 1, 6) * rate
        d = _solve(mat, rhs, diff, weight + avoid * 500.0, acc, c, a, d, V, F)
        w = d * space
        gw[:, J] = matrix(w.reshape(n, -1, 3)) @ g[:, J]
        x = fk(gw, b, r)
    return (d * space).reshape(n, -1, 3)


def _protect(g, x, b, r, old, ref, hard):
    """Restore feasibility for near-straight pinned arms after nonlinear FK.
    For each shoulder, project the spine onto a 3-link reach bound. Only
    spine rotations change here, so world-space arm and leg axes stay fixed.
    """
    narrow = hard[:, :2]
    if not narrow.any():
        return x
    j = A[:2]
    length = norm(b[B[:2]]) + norm(b[E[:2]]) + norm(b[T[:2]])
    # Do not force greater extension than in the previous solution.
    target = ref[:, :2]
    reserve = length - norm(old[:, T[:2]] - old[:, j])
    limit = length - np.clip(reserve, 0.0, 0.00009)
    for _ in range(7):
        arm = target - x[:, j]
        short = (norm(arm) - limit) * narrow
        if short.max() <= 1.0e-8:
            break
        k = short.argmax(1)
        u = short.max(1) > 1.0e-8
        d = unit(arm[u, k[u]])
        v = np.diff(x[u, 1:5], axis=1)
        grad = np.cross(v, d[:, None])
        gain = short[u, k[u]] / np.maximum(1.0e-9, (grad * grad).sum((1, 2)))
        w = cap(grad * gain[:, None, None], 0.045)
        g[u, 1:4] = matrix(w) @ g[u, 1:4]
        x[u] = fk(g[u], b, r[u])
    return x


def _correction(r, local, rig, y, hard, opts):
    b = rig.body.astype("d")
    # Restoring parent frames uses transposes. Remove the symmetric
    # float32 round-off before repeated world/local compositions.
    g = to_global(orthogonalize(local[:, BODY73]))
    n = len(r)
    old = fk(g, b, r)
    # Keep the entire hand frame when a digit is at risk of penetration.
    hard = hard.copy()
    x0 = rig.positions(local, r)
    for j, (lo, hi) in enumerate(((39, 63), (12, 36))):
        hard[:, j] |= x0[:, lo:hi, 1].min(1) < 0.017
    # Begin and end a correction outside existing angular extrema.
    motion = _dynamics(local[:, BODY73])
    lock = np.zeros(n, bool)
    for h in motion:
        mask = h.max(1) > max(1.0e-6, h.max() * 0.996)
        for k in range(n - len(h) + 1):
            lock[k : k + len(h)] |= mask
    avoid = gaussian_filter1d(lock.astype(float), 1.4, truncate=3.0) * 0.5
    missing = y - old[:, T]
    free = ~hard
    mag = norm(missing) * free
    active = mag.max(1) > 0.021
    if not active.any():
        return
    # Transition to the model's natural residual on free frames.
    near = distance_transform_edt(~active)
    blend = np.clip((mag - 0.004) / 0.014, 0, 1).astype(float)
    desired = (
        old[:, T]
        + missing
        * (free * blend * np.exp(-0.5 * (near[:, None] / 4.0) ** 2))[..., None]
    )
    w = np.zeros((n, len(J), 3))
    for a, h in runs(near <= 16):
        # Undamped cores overlap a context of 24 frames on either side.
        # Cross-fade in the tangent space, then project once per frame.
        for start in range(a, h, 144):
            lo, hi = max(a, start - 24), min(h, start + 168)
            q = slice(lo, hi)
            z = _compute(old[q], b, r[q], g[q], desired[q], hard[q], avoid[q], **opts)
            if lo > a:
                f = np.linspace(0, 1, min(48, len(z)))[:, None, None]
                z[: len(f)] = f * z[: len(f)] + (1 - f) * w[lo : lo + len(f)]
            w[q] = z
    w[lock] = 0.0
    safe = min(1.0, 0.275 / max(norm(w).max(), 1.0e-9))
    for rate in (safe, safe * 0.68, safe * 0.43, safe * 0.22):
        root = r
        G = g.copy()
        G[:, J] = matrix(rate * w) @ g[:, J]
        zs = fk(G, b, root)
        # Project the last few micrometres on pinned chains only.
        ref = old[:, T]
        zs = _protect(G, zs, b, root, old, ref, hard)
        held = np.broadcast_to(hard[..., None], ref.shape)
        tgt = np.where(held, ref, zs[:, T])
        x = zs.copy()
        for j in (0, 1):
            if hard[:, j].any():
                _adjust(G, x, b, j, tgt[:, j])
        z2 = G.copy()
        relink(z2, x, zs, b, tgt[:, :2])
        for j in range(2):
            for v in (B[j], E[j]):
                G[hard[:, j], v] = z2[hard[:, j], v]
        curr = local.copy()
        out = to_local(G)
        out[lock] = local[lock][:, BODY73]
        out[:, 16:] = local[:, BODY73[16:]]
        out[:, 0] = local[:, 0]
        curr[:, BODY73] = out
        result = rig.positions(curr, root)
        yield curr, result


def _adjust(g, x, b, i, y):
    # Correct the clavicle only if a hard wrist would otherwise fail.
    j = B[i]
    bad = norm(y - x[:, j]) > (norm(b[j + 1]) + norm(b[j + 2]) - 1.0e-8)
    if bad.any():
        tmp = g.copy()
        q = x.copy()
        _clavicle(tmp, q, b, i, y)
        g[bad, j - 1] = tmp[bad, j - 1]
        x[bad, j] = q[bad, j]


def _check(local, xyz, goal):
    q = local[:, BODY73]
    step = rotvec(q[1:] @ tr(q[:-1]))
    v = norm(step)
    back = (v[:-1] + v[1:] - norm(step[1:] + step[:-1])) * 0.5
    return np.r_[_score(local, xyz, goal[:, :2], [0, 1], slice(None)), back.max()]


_SOLVES = (
    {},
    {"metric": 58.0, "angular": 15.0, "rate": 172.0},
    {"metric": 39.0, "angular": 12.0, "rate": 0.0, "diff": 1.7, "acc": 15.0},
)


def improve(output, rig):
    """Correct remaining large wrist errors only when all playback checks pass.

    Intended for core curves without tracked elbows or required grips.
    The full-body result, including support and world orientation, is
    validated before any edit is published. Return the accepted peak gain.
    """
    r = output.root.astype(float)
    if len(r) < 5:
        return 0.0
    hard = output.support | output.required
    hard[:, 2:] = True
    if np.max(output.residual[:, :2] * (~hard[:, :2])) <= 0.021:
        return 0.0
    q = output.local.astype(float)
    original = rig.positions(q, r)
    goal = output.goals.astype(float)
    before = _check(q, original, goal)
    best = peak = before[:2].max()
    selection = None
    for opts in _SOLVES:
        for pose, points in _correction(r, q, rig, goal, hard, opts):
            if not np.isfinite(points).all():
                continue
            if norm(points[:, 7] - original[:, 7]).max() > 0.060:
                continue
            if (np.minimum(0.001, original[..., 1]) - points[..., 1]).max() > 1.0e-7:
                continue
            if (
                norm(points[:, BODY73[T]] - original[:, BODY73[T]])[hard].max(initial=0)
                > 2.0e-7
            ):
                continue
            err = norm(points[:, BODY73[T]] - goal)
            if err[:, :2].max() >= best - 0.0001:
                continue
            after = _check(pose, points, goal)
            if not np.all(after <= before + 1.0e-7):
                continue
            selection = pose, err
            best = err[:, :2].max()
        if best < 0.021:
            break
    if selection is None or peak - best < 0.0005:
        return 0.0
    output.local[:], output.residual[:] = selection
    return float(peak - best)
