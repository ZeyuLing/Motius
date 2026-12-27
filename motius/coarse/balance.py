"""Correct free limbs without moving bound frames or the edited pose tracks.

The optimization variables are world rotations. For a fixed root, each
descendant translation is a sum of rotated bone vectors. Restoring the local
frames at the end of each chain keeps its world orientation unchanged.
"""

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.optimize import minimize

from .continuity import matrix, rotvec
from .hinge import _dynamics
from .kinematics import (
    BASES,
    BODY73,
    PARENT,
    TIPS,
    fk,
    norm,
    to_global,
    tr,
    unit,
    vec,
)

_TRIGGER = 0.035  # metres
_BLOCK = 192
_HALO = 6


def _squared_norm(x):
    return np.sum(x * x)


def _excess(x, r):
    return unit(x) * np.maximum(0.0, norm(x) - r)[..., None]


def _velocity(x, g, coeff):
    if not coeff:
        return 0.0
    z = x[1:] - x[:-1]
    p = z * coeff
    g[1:] += p
    g[:-1] -= p
    return (p * z).sum()


def _acceleration(x, g, k):
    z = np.diff(x, n=2, axis=0)
    p = z * k
    g[2:] += p
    g[1:-1] -= 2 * p
    g[:-2] += p
    return (p * z).sum()


def _rotation_loss(q, ref, angular_weight, parent, child, incidence):
    loc = tr(q[:, parent]) @ q[:, child]
    r = rotvec(loc[1:] @ tr(loc[:-1]))
    # J_l^{-T} and -J_r^{-T} pull log-rotation increments to the two samples.
    dev = np.diff(r, axis=0)
    g = np.zeros_like(r)
    s = _excess(r, ref[0])
    a = _excess(dev, ref[1])
    b = _excess(r, ref[2])
    w = 0.074 * angular_weight
    value = w * (
        _squared_norm(s)
        + 0.45 * _squared_norm(a)
        + 4.0 * _squared_norm(b)
        + 0.064 * _squared_norm(dev)
    )
    g += w * (s + 4.0 * b)
    p = w * (0.45 * a + 0.064 * dev)
    g[1:] += p
    g[:-1] -= p
    angle = norm(r).clip(1.0e-4)
    h = ((1.0 - 0.5 * angle / np.tan(0.5 * angle)) / (angle * angle))[..., None]
    cross = np.cross(r, g)
    center = g + np.cross(r, cross) * h
    m = np.zeros((len(q), len(child), 3))
    m[1:] += center + 0.5 * cross
    m[:-1] -= center - 0.5 * cross
    return value, incidence.T @ vec(q[:, parent], m)


def _chain(j):
    """Map controllable world frames to local joints and affected descendants."""
    # Each swinging bone has one moving child. Branch frames are fixed.
    if j is None:
        sites = np.array([2, 3, 4, 13, 14, 15, 9, 10, 11])
        tips = [15, 11]
    else:
        sites = np.arange(BASES[j] + 1, BASES[j] + 3)
        tips = [TIPS[j]]
    controls = PARENT[sites]
    changed = np.union1d(sites, controls)
    parent = PARENT[changed]
    incidence = (controls == changed[:, None]).astype(float) - (
        controls == parent[:, None]
    ).astype(float)
    reach = np.zeros((24, len(sites)))
    for k in range(1, 24):
        reach[k] = reach[PARENT[k]] + (k == sites)
    return controls, sites, changed, parent, incidence, reach, tips


def _solve(
    local,
    root,
    rig,
    goal,
    free,
    j,
    speed,
    angular_weight=1.0,
    smooth=0.08,
    tracking_weight=1.0,
    damping=0.18,
    acc=0.045,
    limit=0.04,
):
    """Propose conservative corrections near wrist or ankle excursions.

    The optimizer uses a Cayley chart. The gradient combines the moment of
    each translated descendant with the SO(3) log differential for angular
    change. All penalties accumulate twice their usual value until the
    final factor of one half so their derivatives can use the residual.
    """
    world = to_global(local[:, BODY73].astype(float))
    every = rig.positions(local, root).astype(float)
    x = every[:, BODY73]
    control, ends, edit, parent, incidence, reach, tips = _chain(j)
    effect = np.flatnonzero(reach.sum(1))
    tip_map = reach[tips]
    move = reach[effect]
    init = world[:, control]
    offset = x[:, tips] - goal
    use = free & (norm(offset).max(-1) > _TRIGGER)
    idx = np.flatnonzero(free & maximum_filter1d(use, 19))
    if not len(idx):
        return
    # Floor clearances include the full set of descendants rigidly
    # transported by a fixed ankle, wrist or head frame.
    gap = x[..., 1].copy()
    for k, u in [(7, 9), (11, 36), (15, 63), (18, 68), (22, 73)]:
        gap[:, k] = np.min(every[:, BODY73[k] : u, 1], axis=1)
    low = gap[:, effect]
    rays = x[:, ends] - x[:, control]
    # Optimize the unobserved world wrist rotation only close to the floor.
    adjust_wrists = j is None and np.min(low[:, np.searchsorted(effect, tips)]) < 0.26
    if adjust_wrists:
        hand = np.stack([every[:, 39:63], every[:, 12:36]], axis=1)
        hp = x[:, tips]
        fingers = hand - hp[:, :, None]
        low[:, np.searchsorted(effect, tips)] = hp[..., 1]
        control = np.r_[control, tips]
        init = world[:, control]
        incidence = np.column_stack(
            (incidence, (edit[:, None] == np.array(tips)).astype(float))
        )
        rays = np.pad(rays, ((0, 0), (0, 2), (0, 0)))
        move = np.pad(move, ((0, 0), (0, 2)))
        tip_map = np.pad(tip_map, ((0, 0), (0, 2)))
    rates = rotvec(local[1:, BODY73[edit]] @ tr(local[:-1, BODY73[edit]]))
    ref = (
        np.maximum(norm(rates) * 0.9, 0.05),
        np.maximum(0.055, norm(np.diff(rates, axis=0)) * 0.86),
        np.maximum(0.98 * norm(rates), 0.94 * speed),
    )
    points = x[:, effect]
    w = smooth / (0.35 + norm(np.diff(points, n=3, axis=0)) / 0.075)[..., None]
    imp = (
        tracking_weight
        * (1.0 + np.minimum(5.0, norm(offset) ** 2 / 0.04**2))[..., None]
    )
    # A better fit for one arm should not come at the expense of the other.
    cap = np.maximum(0.92 * norm(offset).max(0), 0.006)
    penalty = np.array([0.03] * 3 + [0.009] * 6 if j is None else [0.005] * 2)[
        None, :, None
    ]
    if adjust_wrists:
        penalty = np.concatenate((penalty, np.full((1, 2, 1), 0.012)), axis=1)

    def loss(v, pose=False):
        u = np.zeros_like(rays)
        u[idx] = v.reshape(len(idx), len(control), 3)
        n = norm(u).clip(1.0e-10)
        change = matrix(u * (2.0 * np.arctan(0.5 * n) / n)[..., None])
        q = world.copy()
        q[:, control] = change @ init
        if pose:
            if adjust_wrists:
                from .continuity import ground_hands

                can = np.zeros(len(q), bool)
                can[idx] = True
                locked = np.broadcast_to(~can[:, None], (len(q), 2))
                ground_hands(
                    q,
                    rig,
                    local,
                    fk(q, rig.body, root),
                    continuity=False,
                    locked=locked,
                    clearance=0.0003,
                )
            trial = local.copy()
            trial[np.ix_(idx, BODY73[edit])] = (tr(q[:, parent]) @ q[:, edit])[idx]
            return trial
        direction = vec(change, rays)
        swing = direction - rays
        pos = move @ swing
        miss = offset + tip_map @ swing
        f = miss * imp
        value = (f * miss).sum()
        value += _velocity(miss, f, 1.0)
        if j is None:
            over = _excess(miss, cap)
            value += 92.0 * _squared_norm(over)
            f += 92.0 * over
        y = points + pos
        grads = np.zeros_like(pos)
        value += _acceleration(y, grads, acc)
        jerk = np.diff(y, n=3, axis=0)
        p = w * jerk
        value += (p * jerk).sum()
        grads[3:] += p
        grads[2:-1] -= 3 * p
        grads[1:-2] += 3 * p
        grads[:-3] -= p
        wall = np.minimum(0.0, pos[..., 1] + np.maximum(0.0, low - 0.002))
        value += 220.0 * _squared_norm(wall)
        grads[..., 1] += 220.0 * wall
        if j is None:
            shift = _excess(pos[:, 2], limit)
            value += 24.0 * _squared_norm(shift)
            grads[:, 2] += 24.0 * shift
        extra, angular = _rotation_loss(q, ref, angular_weight, parent, edit, incidence)
        if adjust_wrists:
            rays2 = vec(change[:, -2:, None], fingers)
            y0 = hp[..., 1:2] + (tip_map @ swing)[..., 1:2] + rays2[..., 1]
            depth = np.minimum(0.0, y0 - 0.0016)
            value += 85.0 * _squared_norm(depth)
            load = np.zeros_like(rays2)
            load[..., 1] = 85.0 * depth
            f += load.sum(2)
            angular[:, -2:] += np.sum(np.cross(rays2, load), axis=2)
        d = angular + np.cross(direction, move.T @ grads + tip_map.T @ f)
        g = (d - 0.5 * np.cross(u, d)) / (1.0 + 0.25 * n[..., None] ** 2)
        g += penalty * u
        value += extra + (penalty * u * u).sum()
        value += _velocity(u, g, 0.08 * damping)
        value += _acceleration(u, g, 0.055 * damping)
        return value * 0.5, g[idx].ravel()

    v = np.zeros(len(idx) * len(control) * 3)
    sol = minimize(
        loss,
        v,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-0.4, 0.4)] * len(v),
        options={"maxiter": 65, "maxcor": 6, "gtol": 1.0e-7, "ftol": 1.0e-9},
    )
    if not np.isfinite(sol.x).all():
        return
    for gain in (1.0, 0.72, 0.38):
        yield loss(sol.x * gain, True)


def _speed(local):
    r = local[:, BODY73]
    return np.arccos(((np.sum(r[1:] * r[:-1], axis=(-1, -2)) - 1) * 0.5).clip(-1, 1))


def _thresholds(local):
    """The two empirical order statistics defining the clip's 99th percentile."""
    values = _speed(local).ravel()
    i = 0.99 * (len(values) - 1)
    idx = np.array([int(i), int(np.ceil(i))])
    return np.partition(values, idx)[idx]


def _safe(before, after, limits):
    # Within-block percentiles do not constrain the clip percentile. Don't
    # increase the number above either order statistic, even at a seam.
    if limits is None:
        return True
    left = _speed(before)
    right = _speed(after)
    return all(
        np.count_nonzero(right > q) <= np.count_nonzero(left > q) for q in limits
    )


def _score(local, p, goal, js, free):
    xyz = p[:, BODY73]
    tips = xyz[:, np.asarray(TIPS)[js]]
    d = tips - goal
    err = norm(d)
    speed, acc, rev = _dynamics(local[:, BODY73].astype(float))
    return np.array(
        [
            *err[free].max(0),
            err.mean(),
            norm(np.diff(d, axis=0)).mean(),
            norm(np.diff(xyz, n=2, axis=0)).mean(),
            norm(np.diff(xyz, n=3, axis=0)).mean(),
            norm(np.diff(tips, n=3, axis=0)).mean(),
            max(0.0, -p[..., 1].min()),
            speed.max(),
            np.percentile(speed, 99),
            acc.max(),
            np.sqrt(np.mean(acc**2)),
            rev.max(),
        ]
    )


def _block(output, rig, seg, free, js, j, limits, head):
    """Accept a proposal only if all playback checks stay within tolerance."""
    local = output.local[seg]
    goal = output.goals[seg][:, js].astype(float)
    root = output.root[seg]
    before = rig.positions(local, root)
    # On a second sweep an immutable neighbor can have the very same
    # peak as the editable region. Let this block improve its own error.
    compare = slice(None) if head is None else free
    score = _score(local, before, goal, js, compare)
    baseline = score[: len(js)].max()
    initial_head = before[:, 7] if head is None else head[seg]
    best = baseline - 0.0005
    result = None
    # Traces with fast turns benefit from the motion term, slow ones from
    # a stronger curvature prior. Each solution is evaluated in playback precision.
    candidates = (
        {"angular_weight": 0.5, "smooth": 0.032, "tracking_weight": 2.5},
        {},
        {"angular_weight": 7.0, "smooth": 0.32},
        {"angular_weight": 8.0, "smooth": 0.75, "tracking_weight": 1.0, "acc": 0.53},
    )
    if j in (0, 1):
        # A one-arm fallback can move independently of an already exact wrist.
        candidates = (
            {
                "angular_weight": 3.0,
                "smooth": 0.16,
                "tracking_weight": 2.0,
                "acc": 0.19,
            },
            candidates[-1],
        )
    for args in candidates:
        for pose in _solve(local, root, rig, goal, free, j, score[-4], **args):
            p = rig.positions(pose, root)
            if norm(p[:, 7] - initial_head).max() > 0.060:
                continue
            stat = _score(pose, p, goal, js, compare)
            peak = stat[: len(js)].max()
            if peak >= best or not np.all(stat <= score + 1.0e-7):
                continue
            if not _safe(local, pose, limits):
                continue
            if np.any(
                np.minimum(0, p[..., 1]) < np.minimum(0, before[..., 1]) - 2.0e-7
            ):
                continue
            result = pose, p
            best = peak
            break
        if best < 0.55 * baseline or best < 0.029:
            break
    if result is not None:
        pose, p = result
        local[:] = pose
        residual = output.residual[seg]
        residual[:, js] = norm(p[:, BODY73[np.asarray(TIPS)[js]]] - goal)


def _windows(error):
    """Place cuts in low-error intervals so the correction can include the peak."""
    n = len(error)
    start = 0
    # Prefer uninterrupted corrections. Reserve enough samples for the
    # last block even when the clip is just over the block length.
    while n - start > _BLOCK:
        hi = min(start + _BLOCK, n - _BLOCK // 4)
        lo = max(start + _BLOCK // 2, hi - _BLOCK // 4)
        costs = maximum_filter1d(error[lo - _HALO : hi + _HALO], 2 * _HALO)
        cuts = costs[_HALO : _HALO + hi - lo + 1]
        stop = hi - int(np.argmin(cuts[::-1]))
        yield start, stop
        start = stop
    yield start, n


def balance(output, rig):
    """Try temporal corrections on unbound frames. All actual locks take precedence."""
    t = len(output.root)
    if t < 6 or output.residual.max() <= _TRIGGER:
        return
    head = None
    if t > _BLOCK:
        head = rig.positions(output.local, output.root)[:, 7].copy()
    _sweep(output, rig)
    if head is not None:
        _sweep(output, rig, head)


def _sweep(output, rig, head=None):
    t = len(output.root)
    # Work on bounded overlapping blocks. Only a block's interior can be
    # modified. Immutable halos include the transitions and third differences
    # across each seam. Compute clip percentiles before processing a chain.
    # Upper-body frames are coupled via the spine. Feet are independent.
    for j in (None, 0, 1, 2, 3):
        js = [0, 1] if j is None else [j]
        free = ~(output.required[:, js] | output.support[:, js]).any(1)
        active = free & (output.residual[:, js].max(1) > _TRIGGER)
        if not active.any():
            continue
        limits = _thresholds(output.local) if t > _BLOCK else None
        if head is None:
            blocks = ((s, min(t, s + _BLOCK)) for s in range(0, t, _BLOCK))
        else:
            # Only revisit remaining excursions that cross a block boundary.
            seam = np.arange(_BLOCK, t, _BLOCK)
            if not maximum_filter1d(active, 2 * _HALO)[seam].any():
                continue
            error = np.where(free, output.residual[:, js].max(1), 0.0)
            blocks = _windows(error)
        for start, stop in blocks:
            if not active[start:stop].any():
                continue
            lo = max(0, start - _HALO)
            hi = min(t, stop + _HALO)
            f = free[lo:hi].copy()
            f[: start - lo] = False
            f[stop - lo :] = False
            _block(output, rig, slice(lo, hi), f, js, j, limits, head)
