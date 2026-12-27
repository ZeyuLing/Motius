"""Clear an oriented box while preserving palm sockets and planted feet.

All lengths are in metres. Collision tests use the Vicon73 segments and
fingertip proxies. This optional geometric pass adds no network features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from .continuity import matrix, rotvec
from .grasp import BASES as DIGITS
from .interaction import marker, orientation
from .kinematics import (
    BASES,
    BODY73,
    axis_angle,
    fk,
    from_six,
    norm,
    shortest_arc,
    six,
    to_global,
    to_local,
    tr,
    unit,
    vec,
)
from .program import EFFECTORS, sample_track


@dataclass
class Box:
    center: np.ndarray
    rotation: np.ndarray
    extent: np.ndarray
    grips: list

    @property
    def gap(self):
        """Signed vertical distance to the floor including tilt."""
        return self.center[:, 1] - np.abs(self.rotation[:, 1]) @ self.extent


def geometry(program, displacement=None):
    """Collect the shared carrier for one box with one or two palm sockets."""
    bindings = [a for a in program.bindings if "box" in a]
    if not bindings:
        return None
    t = np.arange(program.frames)
    wrists = {a["joint"] for a in bindings}
    if any(a["joint"] in wrists and "box" not in a for a in program.bindings):
        raise ValueError("Multiple grip types on one hand during a box operation")
    obj = None
    for a in bindings:
        ext = np.asarray(a["box"], float) / 2
        if (
            ext.shape != (3,)
            or not np.isfinite(ext).all()
            or np.any(ext <= 0)
            or a["joint"] not in EFFECTORS[:2]
            or a.get("space", "world") != "world"
            or "point" not in a
            or "carrier" not in a
            or "orientation" not in a
            or "cylinder_radius" in a
        ):
            raise ValueError(
                "Box needs positive dimensions and oriented world hand sockets"
            )
        p = np.asarray(a["point"], float)
        axis = np.argmax(abs(p) / ext)
        normal = np.sign(p[axis]) * np.eye(3)[axis]
        if abs(normal @ p - ext[axis]) > 1.0e-5 or np.any(abs(p) > ext + 1e-5):
            raise ValueError("Socket must lie on a face of its box")
        r = orientation(a["carrier"], t)
        center = sample_track(a["track"], t, chart=program.chart)
        if obj is None:
            obj = Box(center, r, ext, [])
        elif not all(
            np.allclose(x, y, rtol=0, atol=1.0e-6)
            for x, y in [(obj.extent, ext), (obj.center, center), (obj.rotation, r)]
        ):
            raise ValueError("Palm solver expects one common rigid box")
        pose = tr(r) @ orientation(a["orientation"], t)
        n = tr(pose[0]) @ normal
        if (
            not np.allclose(pose, pose[0], atol=1.0e-5)
            or abs(n[2]) > 0.15
            or n @ marker(a) >= 0.0
        ):
            raise ValueError(
                "A fixed flat palm must face the box with its wrist outside"
            )
        obj.grips.append((a, pose[0], n))
    if displacement is not None:
        d = np.asarray(displacement, float)
        if d.shape != obj.center.shape or not np.isfinite(d).all():
            raise ValueError("One prop displacement per frame is required")
        obj.center = obj.center + d
    return obj


def touch(a, b, half):
    # slabs
    d = b - a
    parallel = abs(d) < 1e-12
    d = np.where(parallel, 1.0, d)
    u = (-half - a) / d
    v = (half - a) / d
    near = np.where(parallel, -np.inf, np.minimum(u, v)).max(-1)
    far = np.where(parallel, np.inf, np.maximum(u, v)).min(-1)
    return (np.maximum(0, near) <= np.minimum(1, far)) & ~np.any(
        parallel & (abs(a) > half), axis=-1
    )


def _choose(score, theta, smooth=11):
    # Viterbi with quadratic penalty.
    prior = score[0]
    prev = []
    cost = smooth * (theta[:, None] - theta[None, :]) ** 2
    col = np.arange(len(theta))
    for row in score[1:]:
        m = prior[:, None] + cost
        top = m.argmin(0)
        prior = row + m[top, col]
        prev.append(top)
    idx = [prior.argmin()]
    for p in prev[::-1]:
        idx.append(p[idx[-1]])
    return theta[idx[::-1]]


def _swivel(start, bend, end, center, rot, ext, margin, low=0.002):
    # Transform chain into the box frame, then search its exact circle.
    def local(v):
        return vec(tr(rot), v - center)

    s, j, e = map(local, (start, bend, end))
    A = unit(e - s)
    H = ((j - s) * A).sum(-1, keepdims=True)
    M = s + H * A
    u = j - M
    v = np.cross(A, u)

    def evaluate(J, r):
        return touch(s[:, None], J, ext + r) | touch(J, e[:, None], ext + r)

    risk = evaluate(j[:, None], margin)[:, 0]
    if not risk.any():
        return np.zeros(len(j))
    # Only the vicinity of collisions needs a multi-state search. Split
    # disjoint time spans to keep memory small on long programs.
    if len(j) > 256:
        spans = maximum_filter1d(risk, size=51)
        bounds = np.flatnonzero(np.diff(np.r_[False, spans, False])).reshape(-1, 2)
        if not spans.all():
            result = np.zeros(len(j))
            for a, b in bounds:
                ix = slice(a, b)
                result[ix] = _swivel(
                    start[ix], bend[ix], end[ix], center[ix], rot[ix], ext, margin, low
                )
            return result
    theta = np.radians(np.arange(-95.0, 96.0, 1.0))

    def arc(t):
        return (
            M[:, None]
            + u[:, None] * np.cos(t)[..., None]
            + v[:, None] * np.sin(t)[..., None]
        )

    prior = theta**2 + np.maximum(np.abs(theta) - 0.85, 0.0) ** 2 * 5
    score = np.empty((len(j), len(theta)))
    for begin in range(0, len(j), 256):
        ix = slice(begin, begin + 256)
        J = (
            M[ix, None]
            + u[ix, None] * np.cos(theta)[:, None]
            + v[ix, None] * np.sin(theta)[:, None]
        )
        y = center[ix, None, 1] + (rot[ix, None, 1] * J).sum(-1)
        score[ix] = prior + (y < low) * 2e7
        for radius, penalty in (
            (margin, 5.0),
            (margin * 0.5, 45.0),
            (0.003, 600.0),
            (0.0, 5.0e4),
        ):
            hit = touch(s[ix, None], J, ext + radius) | touch(
                J, e[ix, None], ext + radius
            )
            score[ix] += hit * penalty
    best = _choose(score, theta)
    # Continuous blur with collision veto at each scale
    for sigma in [2.8, 1.9, 1.4, 0.9, 0.5]:
        t = gaussian_filter1d(best, sigma)
        a = arc(t[:, None])
        clear = (rot[:, None, 1] * a).sum(-1) + center[:, None, 1] >= low

        for r in [margin, margin * 0.5, 0.003, 0]:
            clear &= ~evaluate(a, r) | evaluate(arc(best[:, None]), r)
        best = np.where(clear[:, 0], t, best)
    return best


def shift(tgt, q, root, center, rot, ext, arm=0.014, leg=0.042):
    """Swing adjacent bones independently to avoid extra long-axis twist."""
    global_r = to_global(q, tgt.parents)
    x = tgt.positions(q, root)

    for s, margin in [(10, arm), (37, arm), (63, leg), (68, leg)]:
        theta = _swivel(x[:, s], x[:, s + 1], x[:, s + 2], center, rot, ext, margin)

        if np.any(theta):
            axis = unit(x[:, s + 2] - x[:, s])
            delta = Rotation.from_rotvec(theta[:, None] * axis).as_matrix()

            rays = unit(x[:, s + 1 : s + 3] - x[:, s : s + 2])
            maps = shortest_arc(rays, vec(delta[:, None], rays))
            global_r[:, s : s + 2] = maps @ global_r[:, s : s + 2]
    return to_local(global_r, tgt.parents)


def flex(tgt, q, root, b, r, ext, margin, amount=0.008):
    """Reserve a few millimetres of elbow bend near full extension."""
    from .project import _clavicle, _two_bone

    g = to_global(q[:, BODY73])
    x = fk(g, tgt.body, root)
    p = vec(tr(r[:, None]), x - b[:, None])
    for j, s in enumerate(BASES[:2]):
        hit = touch(p[:, s + 1], p[:, s + 2], ext + margin)
        if not hit.any():
            continue
        target = x[:, s + 2].copy()
        reserve = gaussian_filter1d(maximum_filter1d(hit * amount, 13), 2.5)
        _clavicle(g, x, tgt.body, j, target, reserve)
        _two_bone(
            g,
            x,
            tgt.body,
            j,
            target,
            np.zeros_like(target),
            np.zeros((len(x), 1)),
            True,
            True,
        )
    out = q.copy()
    out[:, BODY73] = to_local(g)
    return out


def flat(tgt, wrist, n, offset):
    """Fit five pad chains against the face plane in wrist coordinates."""
    normal = unit(np.asarray(n))
    out = np.tile(np.eye(3), (len(tgt.names), 1, 1))
    s = 1 if wrist == 12 else -1
    scale = norm(tgt.offsets[wrist + 1]) / 0.1067
    pad = 0.008 * scale

    for i, roll in [(5, 0.108), (10, 0.126), (15, -0.11)]:
        out[wrist + i] = axis_angle(1, -s * 0.065) @ axis_angle(0, roll)
    x = tgt.positions(out[None], np.zeros((1, 3)))[0]
    xyz = x - x[wrist]
    world = to_global(out[None], tgt.parents)[0]
    for i, (delta, spread) in enumerate(zip(DIGITS, (0.0, -0.09, -0.2, 0.115, 0.89))):
        base = wrist + delta
        h = float(normal @ (xyz[base] - offset))
        bases = world[tgt.parents[base]]

        for j in range(base, base + 3):
            length = norm(tgt.offsets[j + 1])
            target = pad + np.array([0.003, 0.001, 0.00005])[j - base] * scale
            ratio = np.clip((target - h) / length, -0.66, 0.66)
            u = spread if i != 4 else [1.08, 0.71, 0.46][j - base]
            d = np.array([0.0, np.sin(u), np.cos(u)])
            ray = (
                unit(d - normal * (normal @ d)) * np.sqrt(1 - ratio * ratio)
                + normal * ratio
            )
            wanted = shortest_arc(bases @ unit(tgt.offsets[j + 1]), ray) @ bases
            out[j] = tr(bases) @ wanted
            h += length * ratio
            bases = wanted
    return out[wrist + 1 : wrist + 24]


def _blend(q, p, a):
    x = tr(q) @ p
    u = rotvec(x) * a.reshape((len(a),) + (1,) * (x.ndim - 2))
    return q @ matrix(u)


def _approach(rig, q, root, box, cost, nearest, floor):
    """Move a free wrist out of its assigned face during grasp and release.

    The motion model may approach a handle from inside the prop. Move only
    free hands near the requested interval. Use the active grip orientation
    and the hand's FK to measure how much outward clearance is needed.
    """
    from .project import _clavicle, _two_bone

    g = to_global(q[:, BODY73])
    x = fk(g, rig.body, root)
    for j, arm in enumerate(BASES[:2]):
        w = x[:, arm + 2]
        step = np.zeros_like(w)
        for number, (a, grip, n) in enumerate(box.grips):
            near = (cost[:, j] > 0) & (cost[:, j] <= 7) & (nearest[:, j] == number)
            if not near.any():
                continue
            r, b = box.rotation, box.center
            normal = grip @ n
            rel = vec(tr(r), w - b)
            # Keep the marker outside, with a small outward margin.
            clearance = (np.abs(normal) @ box.extent) - n @ marker(a) + 0.002
            delta = np.maximum(0, clearance - rel @ normal)
            # A wrist far off another face needs no adjustment.
            lateral = 1.0 - np.abs(normal)
            possible = np.all((np.abs(rel) - box.extent) * lateral < 0.18, axis=1)
            delta[~possible] = 0.0
            delta = np.minimum(delta, 0.16)
            step[near] = vec(r[near], normal) * delta[near, None]
        move = norm(step) > 1.0e-6
        if not move.any():
            continue
        old = g.copy()
        target = w + step
        _clavicle(g, x, rig.body, j, target)
        _two_bone(
            g,
            x,
            rig.body,
            j,
            target,
            np.zeros_like(target),
            np.zeros((len(q), 1)),
            floor,
            True,
        )
        g[~move] = old[~move]
    out = q.copy()
    out[:, BODY73] = to_local(g)
    return out


def _release(rig, q, root, box, target, cost, hits, floor):
    """Extend only the offending hand's release when a free digit cuts a corner.

    A rigid palm constraint ends at its exact prescribed frame. The finger
    curl may otherwise resume inside the face when the wrist is still close.
    Find the shortest smooth extension of the palm pose that clears the box.
    Reject candidates that touch a new segment or pass through the floor.
    """
    from .project import fade

    for side, wrist in enumerate((39, 12)):
        fingers = slice(wrist, wrist + 23)
        free = np.isfinite(cost[:, side]) & (cost[:, side] > 0)
        risky = hits[:, fingers].any(1) & free
        if not np.any(risky):
            continue
        # The shoulder and wrist centre do not move. Interpolate the hand
        # on SO(3), taking the grip of the nearest interval on that side.
        t = np.flatnonzero(free & (fade(risky, 28) > 0))
        hand = slice(wrist, wrist + 24)
        sm = q[t, hand].copy()
        trial = q[t].copy()
        b = box.center[t]
        rt = tr(box.rotation[t, None])
        src = rig.parents[wrist + 1 : wrist + 24]
        # A blend can move the collision to the next frame. Grow the
        # required interval before fading so no secondary hit is accepted.
        t0 = np.zeros(len(q), bool)
        t0[t] = True
        amount = fade(risky, 8) * free
        for scale in (0.08, 0.15, 0.25, 0.4, 0.6, 0.85, 1.0, 1.0, 1.0, 1.0, 1.0):
            if np.any((amount > 0) & ~t0):
                break
            trial[:, hand] = _blend(sm, target[t, hand], amount[t] * scale)
            x = rig.positions(trial, root[t])
            p = vec(rt, x - b[:, None])
            blocked = touch(p[:, src], p[:, wrist + 1 : wrist + 24], box.extent)
            if floor:
                blocked |= x[:, wrist + 1 : wrist + 24, 1] < -0.001
            if not blocked.any():
                q[t, hand] = trial[:, hand]
                hits[t, fingers] = blocked
                break
            if scale == 1.0:
                extra = t[blocked.any(1)]
                if risky[extra].all():
                    break
                risky[extra] = True
                amount = fade(risky, 8) * free
    return q, hits


def _outward(rig, q, root, box):
    """Re-solve a three-link arm from the wrist if a forearm crosses a face.

    The feasible forearm direction lies in a cone centred on the vector
    from the wrist to the clavicle anchor. Move it toward the outward face
    normal. The other endpoint uniquely defines a shoulder circle. Use the
    closest point on that circle and keep the actual wrist pose unchanged.
    """
    source = rig.positions(q, root)
    world = to_global(q, rig.parents)
    changed = False
    frame = tr(box.rotation)
    views = vec(frame[:, None], source - box.center[:, None])
    for side, base in (("Lhand", 37), ("Rhand", 10)):
        if _arm_clearance(views, world, rig, box, side, base):
            changed = True
    return to_local(world, rig.parents) if changed else q


def _arm_clearance(views, world, rig, box, side, base):
    """Adjust one shoulder, elbow and forearm in the common carrier frame."""
    i = base - 1
    orig = views[:, i : i + 4]
    anchor, shoulder, elbow, wrist = orig.transpose(1, 0, 2)

    def collide(a, b, c, r=0):
        return touch(a, b, box.extent + r) | touch(b, c, box.extent + r)

    bad = collide(shoulder, elbow, wrist)
    if not bad.any():
        return False
    normal = np.zeros_like(anchor)
    for a, pose, n in box.grips:
        if a["joint"] == side:
            normal[a["start"] : a["end"] + 1] = pose @ n
    active = norm(normal) > 0.5
    if not np.any(bad & active):
        return False
    frames = np.flatnonzero(active)
    t = np.arange(len(views))
    right = np.searchsorted(frames, t).clip(max=len(frames) - 1)
    left = np.maximum(0, right - 1)
    nearest = np.where(
        t - frames[left] <= frames[right] - t, frames[left], frames[right]
    )
    normal = normal[nearest]
    span = norm(rig.offsets[base : base + 3])
    a, b, c = span
    d = unit(anchor - wrist)
    length = norm(anchor - wrist)
    axis = unit(normal - (normal * d).sum(-1, keepdims=True) * d)
    # Leave a small elbow reserve where feasible.
    limit = np.maximum(length - c + 1e-6, a + b - 0.0015)
    cosine = ((length**2 + c * c - limit**2) / (2 * length * c).clip(1e-7)).clip(-1, 1)
    cos = np.maximum(cosine, (d * normal).sum(-1)).clip(-1, 1)
    tangent = d * cos[:, None] + axis * np.sqrt(1 - cos**2)[:, None]
    current = unit(elbow - wrist)
    # Restrict the blend to a neighbourhood of the affected interval.
    # The other side of a long clip may not involve a box at all.
    allowed = maximum_filter1d(bad, 41)

    def path(u):
        v = unit(
            current[:, None] * (1 - u[..., None]) + tangent[:, None] * u[..., None]
        )
        e = wrist[:, None] + c * v
        le = norm(e - anchor[:, None])
        direction = unit(e - anchor[:, None])
        pole = shoulder[:, None] - anchor[:, None]
        pole = unit(pole - direction * (pole * direction).sum(-1, keepdims=True))
        offset = (a * a + le * le - b * b) / (2 * le.clip(1e-8))
        radius = np.sqrt((a * a - offset**2).clip(0))
        s = anchor[:, None] + direction * offset[..., None] + pole * radius[..., None]
        valid = (le >= abs(a - b)) & (le <= a + b) & (norm(pole) > 0.99)
        return s, e, valid

    values = np.linspace(0, 1, 51)
    s, e, ok = path(values[None])
    ok &= ~touch(anchor[:, None], s, box.extent)
    for z in (s, e):
        ok &= box.center[:, 1, None] + (box.rotation[:, None, 1] * z).sum(-1) > 0.001
    hit = collide(s, e, wrist[:, None])
    clearance = collide(s, e, wrist[:, None], 0.003)
    score = values[None] ** 2 + 2000 * hit + 1.6 * clearance + 1e6 * (~ok)
    score[~allowed, 1:] = 1e8
    score[:, 0] = 2000 * bad + 1.6 * collide(shoulder, elbow, wrist, 0.003)
    weights = _choose(score, values, 90.0)
    v = weights.copy()
    for sigma in (2.8, 1.6, 0.9, 0.45):
        w = gaussian_filter1d(v, sigma)
        s, e, ok = path(w[:, None])
        ok &= ~collide(s, e, wrist[:, None]) & ~touch(anchor[:, None], s, box.extent)
        for z in (s, e):
            ok &= (
                box.center[:, 1, None] + (box.rotation[:, None, 1] * z).sum(-1) > 0.001
            )
        v = np.where(ok[:, 0] & allowed, w, v)
    s, e, ok = path(v[:, None])
    corrected = np.stack((anchor, s[:, 0], e[:, 0], wrist), 1)
    ray = unit(np.diff(orig, axis=1))
    goal = unit(np.diff(corrected, axis=1))
    rot = box.rotation[:, None]
    use = (v > 1e-6) & ok[:, 0]
    delta = shortest_arc(vec(rot, ray), vec(rot, goal))
    hit = collide(s[:, 0], e[:, 0], wrist) | touch(anchor, s[:, 0], box.extent)
    use &= ~hit & allowed
    if np.any(use & bad):
        world[use, i : i + 3] = delta[use] @ world[use, i : i + 3]
        return True
    return False


def solve(rig, local, root, box, floor=True):
    """Correct near-singular shoulders, elbow/knee swing and flat hands."""
    from .project import fade

    b, r, ext = box.center, box.rotation, box.extent
    q = from_six(six(local.astype(float)))
    # Select the closest interval separately for each hand. The approach
    # to the next socket must never overwrite a previous hard lock.
    t = np.arange(len(q))
    cost = np.full((len(q), 2), np.inf)
    nearest = np.full_like(cost, -1, dtype=int)
    for number, (a, _, _) in enumerate(box.grips):
        j = EFFECTORS.index(a["joint"])
        d = np.maximum(0, np.maximum(a["start"] - t, t - a["end"]))
        take = d < cost[:, j]
        cost[take, j] = d[take]
        nearest[take, j] = number
    q = _approach(rig, q, root, box, cost, nearest, floor)
    q = flex(rig, q, root, b, r, ext, 0.014)
    q = shift(rig, q, root, b, r, ext)
    q = _outward(rig, q, root, box)
    world = to_global(q, rig.parents)
    desired = q.copy()
    for number, (a, grip, n) in enumerate(box.grips):
        j = EFFECTORS.index(a["joint"])
        wrist = (39, 12)[j]
        take = nearest[:, j] == number
        desired[take, wrist + 1 : wrist + 24] = flat(rig, wrist, n, marker(a))
        desired[take, wrist] = tr(world[take, rig.parents[wrist]]) @ r[take] @ grip
    for j, wrist in enumerate([39, 12]):
        if not np.isfinite(cost[:, j]).any():
            continue
        sl = slice(wrist, wrist + 24)
        q[:, sl] = _blend(q[:, sl], desired[:, sl], fade(cost[:, j] <= 7, 10))
        q[cost[:, j] == 0, sl] = desired[cost[:, j] == 0, sl]
    if floor:
        from .continuity import ground_hands

        g = to_global(q[:, BODY73])
        ground_hands(
            g, rig, q, fk(g, rig.body, root), locked=cost == 0, continuity=False
        )
        q[:, [39, 12]] = to_local(g)[:, [15, 11]]
    output = q.astype(local.dtype)
    x = rig.positions(output, root)
    p = vec(tr(r[:, None]), x - b[:, None])
    hits = touch(p[:, rig.parents[1:]], p[:, 1:], ext)
    if floor:
        for j in (12, 39):
            hits[:, j - 1 : j + 23] |= x[:, j : j + 24, 1] < -0.001
    if hits.any():
        output, hits = _release(rig, output, root, box, desired, cost, hits, floor)
    return output, int(hits.sum())
