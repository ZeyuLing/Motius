"""Evaluate contacts between the immutable frames of a solved Vicon motion.

Samples are not new network predictions. A program supplies the target
point and any locked orientation.  The extra rotations and displacements
vanish at every original frame.  Only adjacent samples in a single support
or a single explicit interval authorize corrections between frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .continuity import matrix, orthogonalize, rotvec
from .interaction import controls, marker, orientation
from .kinematics import (
    BASES,
    BENDS,
    BODY73,
    FPS,
    TIPS,
    Rig,
    fk,
    heading,
    norm,
    shortest_arc,
    to_global,
    to_local,
    tr,
    unit,
    vec,
)
from .program import EFFECTORS, sample_track


@dataclass
class Playback:
    """Local rotations and root for BVH, plus independently checkable goals in metres.

    Timestamps are in original frame units. A required point belongs to an
    authored binding. Active points also include stationary feet recovered
    by the projector. A pinned point has an explicit orientation.
    """

    rig: Rig
    fps: int
    times: np.ndarray
    local: np.ndarray
    root: np.ndarray
    active: np.ndarray
    goals: np.ndarray
    orientation: np.ndarray
    pinned: np.ndarray
    offsets: np.ndarray
    required: np.ndarray

    def errors(self):
        """Marker position and orientation errors at stored samples, metres and radians."""
        body = to_global(self.local[:, BODY73])
        pos = fk(body, self.rig.body, self.root)[:, TIPS]
        rotation = body[:, TIPS]
        delta = pos - self.goals + vec(rotation - self.orientation, self.offsets)
        distance = norm(delta) * self.active
        angle = np.zeros_like(distance)
        locked = self.pinned
        if locked.any():
            angle[locked] = norm(
                rotvec(rotation[locked] @ tr(self.orientation[locked]))
            )
        return distance, angle

    def check(self, *, tolerance=0.001, angular=np.pi / 1800.0, support=False):
        """Check authored bindings. Also check inferred feet with support=True."""
        if not np.isfinite([tolerance, angular]).all() or min(tolerance, angular) < 0:
            raise ValueError("Expected nonnegative finite tolerances")
        distance, angle = self.errors()
        if not np.isfinite(distance).all() or not np.isfinite(angle).all():
            raise ValueError("Invalid poses or target coordinates")
        mask = self.active if support else self.required
        bad = np.argwhere((mask & (distance > tolerance)) | (angle > angular))
        if len(bad):
            i, j = bad[0]
            raise ValueError(
                f"Contact at frame {self.times[i]:.5f}, {EFFECTORS[j]} exceeds tolerance "
                f"({distance[i, j]:.6f} m, {np.rad2deg(angle[i, j]):.5f} degrees)"
            )
        return self

    def save(self, path):
        """Export the 73-joint animation with the new frame duration."""
        from .export import bvh

        return bvh(path, self.rig, self.local, self.root, fps=self.fps)


def _goals(animation, left, fraction, root):
    o = animation.final
    right = left + 1
    t = left + fraction
    active = o.support[left] & o.support[right]
    required = np.zeros_like(active)
    pinned = np.zeros_like(active)
    relative = np.zeros_like(active)
    axes = np.broadcast_to(np.eye(3), (*active.shape, 3, 3)).copy()
    offset = np.zeros((*active.shape, 3))
    goals = o.goals[left].astype(float)
    goals += (o.goals[right] - goals) * fraction[:, None, None]
    for rule in animation.program.bindings:
        use = (left >= rule["start"]) & (right <= rule["end"])
        if not use.any():
            continue
        j = EFFECTORS.index(rule["joint"])
        if required[use, j].any():
            raise ValueError("Overlapping bindings")
        required[use, j] = True
        active[use, j] = True
        actor = rule.get("space", "world") == "actor"
        relative[use, j] = actor
        a = left[use]
        b = right[use]
        f = fraction[use]
        u = t[use]
        # Interpolate the carrier, preserving socket offsets in its rigid
        # frame. Anchor to solved endpoints in case a prop was translated.
        times = np.concatenate((a, b, u))
        point = sample_track(
            rule["track"], times, chart=0.0 if actor else animation.program.chart
        )
        if "point" in rule:
            point += vec(orientation(rule["carrier"], times), np.asarray(rule["point"]))
        if actor:
            yaw = animation.curves[:, 3]
            h = heading(
                np.concatenate([yaw[a], yaw[b], yaw[a] + f * (yaw[b] - yaw[a])])
            )
            point = vec(h, point) + np.concatenate([o.root[a], o.root[b], root[use]])
        if "orientation" in rule:
            r = orientation(rule["orientation"], times)
            if actor:
                r = h @ r
            m = marker(rule)
            point -= vec(r, m)
            pinned[use, j] = True
            axes[use, j] = r[-len(u) :]
            offset[use, j] = m
        p, q, w = np.split(point, 3)
        goals[use, j] += w - (p + (q - p) * f[:, None])
    return active, required, goals, axes, pinned, offset, relative


def _shift(x, goal, m, body):
    # Keep the original root if no constraint is active.
    base = x[:, BASES]
    raw = x[:, TIPS] - base
    desired = norm(raw)
    extent = norm(body[BENDS]) + norm(body[TIPS])
    guard = norm(body[BENDS]) - norm(body[TIPS])
    a = goal - base
    # Damped least squares on reach change. Correct normal components
    # preferentially near extension, where bending has little leverage.
    v = np.zeros_like(x[:, 0])
    for _ in range(3):
        d = a - v[:, None]
        mag = norm(d)
        u = unit(d) * m[..., None]
        reg = 0.24
        penalty = np.clip(0.025 / np.maximum(extent - desired, 0.001), 0.15, 6.0) * m
        hess = tr(u) @ (u * penalty[..., None]) + reg * np.eye(3)
        grad = (u * ((mag - desired) * penalty)[..., None]).sum(1) - reg * v
        v += np.linalg.solve(hess, grad[..., None])[..., 0]
    # Remove any residual violations of the two-bone reach intervals.
    for _ in range(24):
        d = a - v[:, None]
        mag = norm(d)
        b = (mag - np.clip(mag, np.abs(guard) + 1.0e-8, extent - 1.0e-8)) * m
        if not np.any(abs(b) > 1.0e-8):
            break
        j = np.argmax(abs(b), axis=1)
        i = np.arange(len(d))
        v += unit(d[i, j]) * b[i, j, None]
    return v


def _limb(g, x, offsets, goals, hard):
    a = x[:, BASES]
    va = x[:, BENDS] - a
    vb = x[:, TIPS] - x[:, BENDS]
    target = goals - a
    length = norm(target)
    u = unit(target)
    u = np.where((length < 1.0e-8)[..., None], unit(va), u)
    p = norm(offsets[BENDS])
    q = norm(offsets[TIPS])
    length = np.clip(length, np.abs(p - q) + 1.0e-10, p + q - 1.0e-10)
    t = (length**2 + p**2 - q**2) / (2.0 * length)
    r = np.sqrt(np.maximum(0.0, p**2 - t**2))
    old = unit(va + vb)
    angle = shortest_arc(old, u)
    pole = vec(angle, va)
    pole = pole - u * (pole * u).sum(-1, keepdims=True)
    bad = norm(pole) < 1.0e-9
    if bad.any():
        pole[bad] = np.cross(u[bad], np.eye(3)[np.argmin(abs(u[bad]), axis=-1)])
    upper = t[..., None] * u + r[..., None] * unit(pole)
    lower = length[..., None] * u - upper
    for keys, old, new in [(BASES, va, upper), (BENDS, vb, lower)]:
        g[:, keys] = np.where(
            hard[..., None, None], shortest_arc(old, new) @ g[:, keys], g[:, keys]
        )


def _protect(result, clearance=0.002):
    """Fit a smooth angular correction on each interval that touches the floor.

    The correction is zero at both knots. A penetrating descendant contributes
    one plane inequality on the absolute rotations of its ancestors. Rotating
    a bone by a small vector w lifts the next joint by dot(w,bone x up).
    Never displace a planted centre, alter a bound orientation, or bend fingers.
    """
    t = result.times
    rig = result.rig
    edge = t != np.rint(t)
    if not edge.any():
        return
    q = result.local
    ix = np.flatnonzero(edge)
    world = to_global(q[ix], rig.parents)
    x = fk(world, rig.offsets, result.root[ix], rig.parents)
    time = t[ix]
    frame = time.astype(int)
    a = time - frame
    gain = 4 * a * (1.0 - a)
    height = clearance * gain
    if np.all(x[:, :, 1] >= height[:, None]):
        return
    # Each chain is an independent branch of BODY73. For a selected terminal,
    # its descendants move together and their local rotations are unchanged.
    for lo, hi, stop, slot in [
        (5, 7, 9, None),
        (36, 39, 63, 0),
        (9, 12, 36, 1),
        (68, 70, 73, 2),
        (63, 65, 68, 3),
    ]:
        nearest = x[:, lo + 1 : stop, 1].min(1)
        needs = np.unique(frame[nearest < height])
        if not len(needs):
            continue
        keep = np.flatnonzero(np.isin(frame, needs))
        m = len(keep)
        rows = np.arange(m)
        rr = np.searchsorted(needs, frame[keep])
        nodes = np.arange(lo, hi + 1)
        steps = len(nodes)
        # Use the translation contributed by each global orientation. Each
        # subtree below a terminal follows the same change of orientation.
        pieces = x[keep, lo + 1 : hi + 1] - x[keep, lo:hi]
        rays = x[keep, hi + 1 : stop] - x[keep, hi, None]
        zero = x[keep, lo]
        gain0 = gain[keep]
        minimum = height[keep]
        opt = np.ones((m, steps), float)
        if slot is not None:
            opt[:, :-1] *= ~result.active[ix[keep], slot, None]
            opt[:, -1] *= ~result.pinned[ix[keep], slot]
        if not opt.any():
            continue
        w = np.zeros((len(needs), steps, 3))
        up = np.array([0.0, 1.0, 0.0])
        for iteration in range(16):
            R = matrix(w[rr] * gain0[:, None, None])
            b = vec(R[:, :-1], pieces)
            d = vec(R[:, -1, None], rays)
            branch = zero[:, None] + np.cumsum(b, axis=1)
            last = branch[:, -1, None] + d
            y = np.concatenate([branch[:, :, 1], last[:, :, 1]], -1)
            # Select the worst violation in each segment. Ties are resolved
            # in chronological order, independently of other segments.
            j = np.argmin(y, axis=1)
            violation = (minimum - y[rows, j]) / gain0
            if violation.max() < 2.0e-8:
                break
            index = np.lexsort((time[keep], -violation, rr))
            pick = index[np.r_[True, np.diff(rr[index]) != 0]]
            pick = pick[violation[pick] > 2.0e-8]
            k = j[pick]
            virtual = np.concatenate(
                [b[pick], d[pick, np.maximum(k - steps + 1, 0)][:, None]], axis=1
            )
            included = np.arange(steps) <= k[:, None]
            grad = np.cross(virtual, up) * included[:, :, None]
            weight = grad * opt[pick, :, None]
            size = np.sum(weight * grad, axis=(1, 2))
            scale = violation[pick] / np.maximum(size, 1.0e-10)
            update = weight * scale[:, None, None]
            update /= np.maximum(1.0, norm(update).max(1) / 0.22)[:, None, None]
            diff = np.where(np.isfinite(update), update, 0.0)
            if not np.any(abs(diff) > 1.0e-10):
                break
            w[rr[pick]] += diff
        D = matrix(w[rr] * gain0[:, None, None])
        g = D @ world[keep, lo : hi + 1]
        p = np.concatenate([world[keep, rig.parents[lo], None], g[:, :-1]], 1)
        q[ix[keep], lo : hi + 1] = tr(p) @ g


def _piece(animation, rate, first, last, bindings, *, floor, max_shift):
    """Emit a half-open interval, with the final knot owned by the last block."""
    rig = animation.rig
    o = animation.final
    stop = last * rate + int(last == len(o.root) - 1)
    index = np.arange(first * rate, stop)
    f = (index % rate) / rate
    knot = f == 0.0
    src = index // rate
    locked, axes, off = bindings
    pos = o.root[src].astype(float)
    q = o.local[src].astype(float)
    pin = locked[src].copy()
    orientation_track = axes[src].copy()
    offset = off[src].copy()
    req = o.required[src].copy()
    active = req | o.support[src]
    target = o.goals[src].astype(float)
    out = Playback(
        rig,
        int(FPS * rate),
        index / rate,
        q,
        pos,
        active,
        target,
        orientation_track,
        pin,
        offset,
        req,
    )
    if knot.all():
        return out
    select = np.flatnonzero(~knot)
    left = src[select]
    scale = f[select]
    factor = scale[:, None]
    pos[select] += factor * (o.root[left + 1] - pos[select])
    source = orthogonalize(o.local[first : last + 1].astype(float))
    delta = rotvec(source[1:] @ tr(source[:-1]))
    q[select] = matrix(delta[left - first] * factor[:, :, None]) @ source[left - first]
    a, h, goal, rot, lock, point, rel = _goals(animation, left, scale, pos[select])
    need = a.any(1)
    if need.any():
        sub = select[need]
        valid = a[need]
        body = rig.body.astype(float)
        g = to_global(q[sub[:, None], BODY73])
        x = fk(g, body, pos[sub])
        fixed = valid & ~rel[need]
        v = _shift(x, goal[need], fixed, body)
        v *= np.minimum(1.0, max_shift / np.maximum(norm(v), 1.0e-12))[:, None]
        pos[sub] += v
        x += v[:, None]
        goal[need] += v[:, None] * rel[need, ..., None]
        _limb(g, x, body, goal[need], valid)
        g[:, TIPS] = np.where(lock[need, ..., None, None], rot[need], g[:, TIPS])
        joint = to_local(g)
        for k in range(4):
            chain = [BASES[k], BENDS[k], TIPS[k]]
            ids = sub[valid[:, k]]
            q[ids[:, None], BODY73[chain]] = joint[valid[:, k]][:, chain]
    active[select] = a
    req[select] = h
    target[select] = goal
    orientation_track[select] = rot
    pin[select] = lock
    offset[select] = point
    if floor:
        _protect(out)
    return out


def parts(
    animation, subdivisions=8, *, intervals=64, floor=True, strict=True, max_shift=0.14
):
    """Yield fixed-clock blocks with no duplicated boundaries.

    Each block evaluates only the requested edges using two adjacent
    solved poses per edge. Authoring and generative refinement happen
    upstream. The floor treatment uses Vicon73 joint centres.
    """
    for count in (subdivisions, intervals):
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
            raise ValueError("Expected positive integer counts")
    if not np.isfinite(max_shift) or max_shift < 0:
        raise ValueError("Expected nonnegative finite root correction limit")
    n = len(animation.final.root)
    if (
        n < 1
        or n != animation.program.frames
        or animation.final.local.shape != (n, 73, 3, 3)
    ):
        raise ValueError("Expected a solved Vicon73 animation")
    if strict:
        animation.final.check()
    pins = controls(animation.program, animation.curves)
    for a in range(0, max(1, n - 1), int(intervals)):
        b = min(n - 1, a + int(intervals))
        result = _piece(
            animation, int(subdivisions), a, b, pins, floor=floor, max_shift=max_shift
        )
        if strict:
            result.check()
        yield result


def bake(animation, subdivisions=8, **options):
    """Return (T-1)*subdivisions+1 frames. Use parts for bounded temporary storage."""
    import dataclasses

    blocks = list(parts(animation, subdivisions, **options))
    if len(blocks) == 1:
        return blocks[0]
    result = blocks[0]
    for field in dataclasses.fields(result):
        if isinstance(getattr(result, field.name), np.ndarray):
            setattr(
                result,
                field.name,
                np.concatenate([getattr(b, field.name) for b in blocks]),
            )
    return result
