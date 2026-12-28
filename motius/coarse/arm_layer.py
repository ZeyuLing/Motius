"""Transfer one regenerated arm while preserving all remaining local rotations."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import sparse

from .continuity import ease_rotation, matrix, rotvec
from .handheld import _bounded
from .kinematics import (
    BODY73,
    TIPS,
    angles,
    heading,
    norm,
    shortest_arc,
    to_global,
    tr,
    unit,
    vec,
)
from .program import CORE_TRACKS
from .pulse_edit import _dot, confirm


def _guards(t, donor, measured, cap):
    """Keep the original ordering near reversals, including entry and release."""
    n = len(measured)
    eyes = sparse.eye(n, format="csr")
    delta = np.diff(donor[t])
    sign = np.sign(np.r_[-delta[0], delta])
    pairs = []
    for i, f in enumerate(t):
        lo = t[i - 1] + 1 if i else max(0, f - 3 * (t[1] - f))
        hi = t[i + 1] if i < len(t) - 1 else min(n, f + 3 * (f - t[i - 1]) + 1)
        for k in range(lo, hi):
            gap = sign[i] * (donor[f] - donor[k])
            if gap > 0.00002:
                pairs.append((f, k, sign[i], min(0.004, 0.65 * gap)))
    if not pairs:
        raise ValueError("Missing resolvable donor turns")
    a, b, s, g = map(np.array, zip(*pairs, strict=True))
    r = (eyes[a] - eyes[b]).multiply(s[:, None]).tocsr()
    rhs = g - r @ measured
    if max(rhs) < 0:
        return np.zeros(n)
    d = eyes[1:] - eyes[:-1]
    d2 = d[1:] - d[:-1]
    h = eyes + 2 * (d.T @ d) + 2 * (d2.T @ d2)
    return _bounded(h, np.zeros(n), r, rhs, *cap)


def lock_arm(edit, source, donor):
    """Keep the source performance outside the edited arm and its digits.

    Arguments are a PulseEdit and two Animation objects on one unbound
    timeline. Refine the original and edited programs on the same rig.
    The returned animation keeps the raw donor prediction for diagnostics.
    Its final pose has the source root and all non-arm local rotations.
    """
    rig = source.rig
    eff = ("Lhand", "Rhand").index(edit.wrist)
    j = BODY73[TIPS[eff]]
    if rig.as_dict() != donor.rig.as_dict():
        raise ValueError("Use the same rig for both performances")
    p = edit.program
    if p.bindings or set(p.tracks) != set(CORE_TRACKS):
        raise ValueError("Expected an unbound edited phrase")
    if not (
        source.program.frames == p.frames == donor.program.frames
    ) or not np.array_equal(p.execute(), donor.program.execute()):
        raise ValueError("Expected matching clocks and the edited donor program")
    for anim in (source, donor):
        x = anim.final
        if (
            anim.program.bindings
            or set(anim.program.tracks) != set(CORE_TRACKS)
            or x.marker_error is not None
            or x.angle_error is not None
            or x.required[:, eff].any()
            or x.support[:, eff].any()
        ):
            raise ValueError("Edit only a free wrist before binding or layering")
        if (
            len(x.local) != p.frames
            or not np.isfinite(x.local).all()
            or not np.isfinite(x.root).all()
        ):
            raise ValueError("Invalid source or donor animation")
        x.check()
    kept = np.delete(np.arange(21), np.arange(9 + eff * 3, 12 + eff * 3))
    if not np.array_equal(source.program.execute()[:, kept], p.execute()[:, kept]):
        raise ValueError("Only the active wrist may change in the program")
    donor = replace(donor, final=confirm(edit, donor.final, rig))
    r = source.final.root
    q = source.final.local.copy()
    ref = donor.final.local
    s = donor.final.root
    # Follow the actual subtree. Vicon archives can differ in end-site names.
    w = np.zeros(73, dtype=bool)
    w[j - 3] = True
    for i in range(j - 2, len(w)):
        if not 0 <= rig.parents[i] < i:
            raise ValueError("Expected a parent before each joint")
        w[i] = w[rig.parents[i]]
    if not all(w[j - 3 : j + 1]) or any(
        rig.parents[i] != i - 1 for i in range(j - 2, j + 1)
    ):
        raise ValueError("Unexpected arm hierarchy")
    yaw_a = heading(angles(q[:, 0].astype(float))[0])
    yaw_b = heading(angles(ref[:, 0].astype(float))[0])
    yaw = yaw_a @ tr(yaw_b)
    u = yaw_a[:, :, edit.axis]
    goals = source.final.goals.copy()
    goals[:, eff] = r + vec(yaw, donor.final.goals[:, eff] - s)
    q[:, w] = ref[:, w]
    wa = to_global(q, rig.parents).astype(float)
    wb = to_global(ref, rig.parents).astype(float)
    base = rig.positions(source.final.local, r)[:, j - 3]
    x = rig.positions(ref, s)
    ideal = r + vec(yaw, x[:, j] - s)
    goal = goals[:, eff].astype(float)
    # Balance the style of the donor and the authored location. The goals
    # of an unbound wrist are soft, even when the event clock is exact.
    aim = 0.5 * (ideal + goal)
    g = yaw[:, None] @ wb[:, j - 3 : j]
    v0 = vec(g, rig.offsets[j - 2 : j + 1]).sum(1)
    g = shortest_arc(v0, aim - base)[:, None] @ g
    # Damped least squares in global rotations. Each column block of the
    # wrist Jacobian is the cross product with one of the three bones.
    for _ in range(2):
        bones = vec(g, rig.offsets[j - 2 : j + 1])
        jac = np.einsum("nki,nkj->nij", bones, bones)
        h = (np.trace(jac, axis1=1, axis2=2) + 0.2**2)[:, None, None] * np.eye(3) - jac
        residual = aim - base - bones.sum(1)
        update = np.linalg.solve(h, residual[..., None])[..., 0]
        turn = np.cross(bones, update[:, None])
        turn *= np.minimum(1, 0.07 / np.maximum(norm(turn), 1e-7))[..., None]
        g = matrix(turn) @ g
    # Suppress angular spikes in local frames before enforcing the clock.
    ids = np.arange(j - 3, j + 1)
    wa[:, j - 3 : j] = g
    wa[:, j] = yaw @ wb[:, j]
    old = ref[:, ids]
    candidate = np.linalg.solve(wa[:, rig.parents[ids]], wa[:, ids])
    peak = norm(rotvec(tr(old[:-1]) @ old[1:])).max() * 180.0 / np.pi
    limit = 0.97 * peak
    candidate = np.stack(
        [
            ease_rotation(c, limit=max(5.0, limit), rounds=15)
            for c in candidate.transpose(1, 0, 2, 3)
        ],
        axis=1,
    )
    for h, i in enumerate(ids):
        wa[:, i] = wa[:, rig.parents[i]] @ candidate[:, h]
    g = wa[:, j - 3 : j].copy()
    wrist = wa[:, j].copy()
    v = vec(g, rig.offsets[j - 2 : j + 1]).sum(1)
    extent = norm(v)
    y = _dot(v, u)
    measured = y + _dot(base - r, u)
    signal = _dot(ideal - r, u)
    # A joint rotation of the arm restores near-ties. Bound all
    # displacements by the radius of a chord subtending a small angle.
    max_angle = np.minimum(0.10, 0.022 / np.maximum(extent, 1.0e-5))
    beta = np.arccos(np.clip(y / np.maximum(extent, 1.0e-8), -1, 1))
    lo = extent * np.cos(np.minimum(np.pi, beta + max_angle)) - y
    hi = extent * np.cos(np.maximum(0, beta - max_angle)) - y
    delta = _guards(
        np.asarray(edit.turns, dtype=int),
        signal,
        measured,
        (np.minimum(0, lo), np.maximum(0, hi)),
    )
    target = y + delta
    perp = v - u * y[:, None]
    radius = np.sqrt(np.maximum(0, extent**2 - target**2))
    fallback = np.cross(u, np.eye(3)[np.argmin(abs(u), axis=1)])
    direction = unit(np.where((norm(perp) < 1.0e-8)[:, None], fallback, perp))
    new = target[:, None] * u + direction * radius[:, None]
    rot = shortest_arc(v, new)
    wa[:, j - 3 : j] = rot[:, None] @ g
    wa[:, j] = wrist
    q[:, ids] = np.linalg.solve(wa[:, rig.parents[ids]], wa[:, ids])

    xyz = rig.positions(q, r)
    residual = norm(xyz[:, BODY73[TIPS]] - goals)
    if not np.isfinite(residual).all() or not np.isfinite(q).all():
        raise ValueError("Non-finite arm transfer")
    final = replace(
        source.final, local=q, root=r.copy(), goals=goals, residual=residual
    )
    final = confirm(edit, final.check(), rig)
    # A geometric failure should never produce a silent clip or floor strike.
    if rig.positions(final.local, r)[:, w, 1].min() < -1.0e-4:
        raise ValueError("Edited arm intersects the floor")
    return replace(donor, final=final)
