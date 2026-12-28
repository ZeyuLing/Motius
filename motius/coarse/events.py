"""Compile optional high-level constraints into ordinary editable Program tracks.
Durations are elapsed frames. Input lengths are integer centimetres.
"""

from __future__ import annotations

import itertools
import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .api import compile_program, execution
from .grasp import grasp_shaft
from .interaction import rotation_track, scene
from .keyframes import decode
from .kinematics import (
    BASES,
    BENDS,
    TIPS,
    heading,
    norm,
    shortest_arc,
    tr,
    trunk,
    unit,
    vec,
)
from .program import positions
from .tempo import integer_clock

TEMPLATE = """One inference. No tools or files, internet, delegation, code or explanation. Return only a compact JSON object. Read the user's motion caption and the supplied skeletal program. Add ONLY the requested temporal and geometric information. Never invent a replacement action, a ground-truth motion or a new pose.
Each row is [index,frame,beat,worldHip,torsoAngles,leftWrist,rightWrist,leftAnkle,rightAnkle], coordinates in cm, 30 fps. Wrists are relative to hip, other points are world. Up is Y. Initially +X left, +Z ahead. An index is the explicit integer in the FIRST column.
Use just the applicable fields from the following protocol; omit irrelevant fields.
"pulse":{"rows":[i0,i1,...,in],"frames":D} for an explicitly timed sequence of n alternating or repeated strokes. D = exact elapsed time of the specified sequence, in frames. Give exactly n+1 strictly increasing row indices. i0 is the start of the first full excursion, often the pose just before the first cut or sweep; i1 to in are the ENDS of the respective individual strokes, one reversal extreme per stroke. Do not count intermediate sweep poses, airborne entry or the recovery swing. Infer actual reversals from the moving wrist coordinates. Include pulse only if the caption gives a numeric duration.
"box":{"hold":[first,last],"size":[width,height,depth]} for a two-handed load from the floor to the floor. Use positive integer centimetres, width fits BETWEEN the palms (wrist separation minus 4 cm), choose height about twice the wrist clearance at pickup. Include first firm contact to last firm contact inclusive, before release. Use the same rigid box throughout.
"bar":{"length":L,"radius":R,"near":"L" or "R","touch":[first,last]} for a two-handed rigid implement striking the world floor. L in integer cm from the butt to the centre of its head, R in integer cm is the radius of the head. Estimate a plausible L from the arm reach and pose. The grip nearest the striking head, typically the hand higher during lift AND further forwards during impact, is "near". The touch row indices are the first floor impact and the last row resting on the floor, inclusive, before the extraction. For no dwell use the same row twice. Do not include a bar for items held with one hand.
Do not add hold masks, absolute hand targets, character names or textual reasoning.
"""


def request(caption, program):
    """Build the second, independent request from an already authored sequence."""
    decode(program)
    rows = []
    t = 0
    for i, (dt, label, *cols) in enumerate(program["rows"]):
        t += dt
        cc = [rows[-1][3 + j] if v == "=" else v for j, v in enumerate(cols)]
        rows.append([i, t, label, *cc])
    return (
        TEMPLATE
        + "Caption: "
        + caption
        + "\nRows: "
        + json.dumps(rows, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    )


def _numbers(field, size):
    if not isinstance(field, list) or len(field) != size:
        raise ValueError("Invalid dimensions")
    return [length(v) for v in field]


def ordinal(ids, n, *, minimum=2, allow_equal=False):
    a = np.asarray(ids)
    if (
        not isinstance(ids, list)
        or a.ndim != 1
        or len(a) < minimum
        or any(type(v) is not int for v in ids)
        or a[0] < 0
        or a[-1] >= n
        or np.any(np.diff(a) < int(not allow_equal))
    ):
        raise ValueError("Invalid ordinal events")
    return a


def span(t, ids, *, point=False):
    j = ordinal(ids, len(t), allow_equal=point)
    if len(j) != 2:
        raise ValueError("Expected start and end")
    return tuple(map(int, t[j]))


def subdivisions(rows, left, right, old, total):
    # Use the effector which travels farthest across this interval. Turning
    # points can sit long after a high-speed pass. Uniform metre uses progress
    # along the endpoint chord; ordinary clock preserves the author's timing.
    previous = [None] * 4
    sample = []
    for row in rows[: right + 1]:
        previous = [
            a if b == "=" else b for a, b in zip(previous, row[4:], strict=True)
        ]
        sample.append(previous)
    q = np.asarray(sample[left : right + 1], float)
    delta = q[-1] - q[0]
    j = norm(delta).argmax()
    if norm(delta[j]) < 4.0:
        return integer_clock(old, total + 1)
    d = (q[:, j] - q[0, j]) @ delta[j] / np.dot(delta[j], delta[j])
    u = np.diff(d)
    if u.min() < -0.10:
        return integer_clock(old, total + 1)
    w = 0.89 * u.clip(0) + 0.11 * np.diff(old) / old[-1]
    ticks = np.r_[0, np.cumsum((w * 1.0e6).round().clip(1).astype(int))]
    return integer_clock(ticks, total + 1)


def clearance(center, g, c, rig, size, l, r):
    # The actor's legs and floor are the only scene evidence. Keep the front
    # of both feet out of the inferred box at set-down, including after release.
    # Explicitly authored world-space carriers never enter this routine.
    from scipy.ndimage import maximum_filter1d

    w, h, d = size
    foot = positions(c)[:, 2:]
    radius = np.array([norm(rig.offsets[x + 1 : x + 3]).sum() for x in (70, 65)])
    rel = vec(tr(g[:, None]), foot - center[:, None])
    bearing = np.sign(np.median(vec(tr(g), center - c[:, :3])[:, 2]))
    if not bearing:
        return center
    # Conservative bounds include the full articulated chain for wrists-free
    # frames after release. Vertical and lateral gaps reduce the required shift.
    gap = np.maximum(np.abs(rel[:, :, :2]) - [w / 2, h / 2], 0.0)
    z = (radius + 0.005) ** 2 - np.sum(gap * gap, axis=-1)
    need = rel[:, :, 2] * bearing + d / 2 + np.sqrt(z.clip(0))
    need = np.where(z >= 0, need, 0.0)
    dx = need.max(1).clip(0)
    for i in (slice(None, l + 1), slice(r, None)):
        dx[i] = max(dx[i])
    if dx.max() > 0.11:
        raise ValueError(
            "Foot obstructs inferred carrier. Author an explicit world path."
        )
    dx = np.maximum(dx, gaussian_filter1d(maximum_filter1d(dx, 13), 2.5))
    dx = dx[np.arange(len(dx)).clip(l, r)]
    return center + g[:, :, 2] * (bearing * dx)[:, None]


def elapsed(data, cue, meter=False, *, total=None):
    """Move every key on the same exact clock. Unspecified surrounding intervals are unchanged."""
    decode(data)
    if set(data) - {"rows", "palms"}:
        raise ValueError("Use row tracks before adding a carrier")
    p = deepcopy(data)
    t = np.cumsum([v[0] for v in p["rows"]], dtype=np.int64)
    if total is not None and (type(total) is not int or int(t[-1]) != total):
        raise ValueError("Total elapsed time must match the key timeline")
    if cue is None:
        return p, t
    if (
        not isinstance(cue, dict)
        or set(cue) != {"rows", "frames"}
        or type(cue["frames"]) is not int
    ):
        raise ValueError("Expected event indices and duration")
    k = ordinal(cue["rows"], len(t))
    a, b = int(k[0]), int(k[-1])
    # Phase-locked meter. The exact number of elapsed frames is authoritative.
    # If individual intervals contain extra keys, reserve at least one tick per key.
    grid = integer_clock(np.arange(len(k)), cue["frames"] + 1, np.diff(k))
    old = t.copy()
    for i, (l, r) in enumerate(itertools.pairwise(k)):
        sub = old[l : r + 1] - old[l]
        n = int(grid[i + 1] - grid[i])
        span = (
            subdivisions(p["rows"], l, r, sub, n)
            if meter
            else integer_clock(sub, n + 1)
        )
        t[l : r + 1] = old[a] + grid[i] + span
    t[b + 1 :] += t[b] - old[b]
    if total is not None and t[-1] != total:
        # Keep an independent fixed endpoint and the full requested pulse.
        # Minimize squared shifts of the first and last pulse pose subject
        # to having at least one frame per surrounding interval.
        after = len(t) - 1 - b
        spare = total - cue["frames"]
        if spare < a + after or (a == 0 and after == 0):
            raise ValueError("Pulse conflicts with the fixed duration")
        start = int(
            np.clip(np.rint((old[a] + old[b] - cue["frames"]) * 0.5), a, spare - after)
        )
        if a == 0:
            start = 0
        if after == 0:
            start = spare
        t[a : b + 1] += start - old[a]
        if a:
            t[: a + 1] = integer_clock(old[: a + 1], start + 1)
        if after:
            t[b:] = t[b] + integer_clock(old[b:] - old[b], total - int(t[b]) + 1)
        if t[0] != 0 or t[-1] != total or np.any(np.diff(t) <= 0):
            raise ValueError("Inconsistent fixed clock")
    for row, dt in zip(p["rows"], np.diff(t, prepend=0), strict=True):
        row[0] = int(dt)
    p["events"] = t[k].tolist()
    return p, t


def length(x):
    if type(x) is not int or x <= 0:
        raise ValueError("Lengths are positive integer centimetres")
    return 0.01 * x


def clip(t, l, r):
    return np.clip(t, l, r)


def attach_box(p, t, c, v, rig):
    if not isinstance(v, dict) or set(v) != {"hold", "size"}:
        raise ValueError("Need size and hold")
    w, h, d = _numbers(v["size"], 3)
    l, r = span(t, v["hold"])
    j = clip(np.arange(len(c)), l, r)
    g = heading(c[j, 3])
    center = positions(c)[j, :2].mean(1) + vec(g, np.array([0.0, 0.0, 0.075]))
    center[:, 1] = np.maximum(center[:, 1], 0.5 * h)
    # Ease the carrier down to its own floor, with a flat first and last sample.
    for q in [l, r]:
        wgt = np.clip(np.abs(j - q) / min(8, (r - l) / 2), 0, 1)
        center[:, 1] = h * 0.5 + (center[:, 1] - h * 0.5) * wgt * wgt * (3 - 2 * wgt)
    center = clearance(center, g, c, rig, (w, h, d), l, r)
    knots = np.unique(np.r_[l, t[(t > l) & (t < r)], r])
    o = {
        "box": [w, h, d],
        "translation": np.c_[knots, center[knots]].tolist(),
        "rotation": rotation_track(knots, g[knots]),
        "grips": [],
    }
    for compact, joint in [(1, "Lhand"), (-1, "Rhand")]:
        o["grips"].append(
            {
                "joint": joint,
                "point": [compact * w / 2, 0.0, 0.0],
                "grip": [0.0, 0.0, 0.0, 1.0],
                "offset": [-0.018 * compact, 0.0, 0.075],
                "start": l,
                "end": r,
            }
        )
    return scene(p, [o])


def arms(c, rig):
    root = c[:, :3].astype("d")
    hip = trunk(c[:, 3], c[:, 6], c[:, 8])
    up = trunk(c[:, 3] + c[:, 5], c[:, 4], c[:, 7])
    neck = root + vec(hip, rig.body[1]) + vec(up, rig.body[2:5].sum(0))
    a = []
    ref = []
    for side, j, b, t, h in zip(
        [1, -1], BASES[:2], BENDS[:2], TIPS[:2], positions(c)[:, :2].transpose(1, 0, 2)
    ):
        s = neck + vec(up, rig.body[j - 1] + np.array([-0.16 * side, 0.0, -0.034]))
        axis = unit(h - s)
        dist = norm(h - s).clip(0.04)
        l, r = norm(rig.body[b]), norm(rig.body[t])
        d = np.clip((dist * dist + l * l - r * r) / (2 * dist), -l, l)
        pole = vec(heading(c[:, 3]), np.array([0.42 * side, -0.6, -1.0]))
        pole = unit(pole - axis * (axis * pole).sum(-1, keepdims=True))
        e = (
            s
            + axis * d[:, None]
            + pole * np.maximum(0.0, l * l - d * d)[:, None] ** 0.5
        )
        a.append(np.stack([s, e, h], 1))
        ref.append(shortest_arc(up[:, :, 2], unit(h - e)) @ up)
    return np.stack(a, 1), np.stack(ref, 1)


def attach_bar(p, t, c, rig, v):
    if not isinstance(v, dict) or set(v) != {"length", "radius", "near", "touch"}:
        raise ValueError("Incomplete bar")
    ll = length(v["length"])
    h = length(v["radius"])
    a, b = span(t, v["touch"], point=True)
    close = ["L", "R"].index(v["near"])
    x = positions(c)[:, :2].astype("d")
    arm, ref = arms(c, rig)
    separation = norm(x[:, 0] - x[:, 1])
    gap = float(np.median(separation))
    if gap < 0.075 or ll < max(gap + 0.15, 0.31 + h):
        raise ValueError("Insufficient shaft length or grip spacing")
    mid = 0.12 + gap * 0.5
    lever = ll - mid
    center = x.mean(1)
    g = gaussian_filter1d(x[:, close] - x[:, 1 - close], 1.3, axis=0)
    if norm(g).min() < 0.003:
        raise ValueError("Undefined shaft direction")
    g = unit(g)
    t0 = np.arange(len(x))
    # Keep the head on or above the world floor. At impact the projected
    # direction is the closest point on the circle of admissible orientations.
    center[:, 1] = np.maximum(center[:, 1], h * 0.8 + 0.02)
    vertical = g[:, 1]
    lo = (h - center[:, 1]) / lever
    hi = (center[:, 1] - 0.016) / mid
    if (lo > 1).any() or (lo > hi).any() or (lo[a : b + 1] < -1).any():
        raise ValueError("Unreachable floor")
    dist = np.maximum(a - t0, t0 - b).clip(0)
    dy = (lo - vertical) * np.exp(-0.5 * (dist / 3.0) ** 2)
    z = np.clip(vertical + dy, np.maximum(lo, -0.99999), np.minimum(hi, 0.99999))
    z[a : b + 1] = lo[a : b + 1]
    horiz = unit(g[:, [0, 2]])
    if norm(horiz).min() < 0.5:
        raise ValueError("Undefined horizontal projection")
    axis = np.zeros_like(g)
    axis[:, 1] = z
    axis[:, [0, 2]] = horiz * np.sqrt(np.maximum(0.0, 1 - z**2))[:, None]
    tip = center + axis * lever
    # A resting contact uses one world point. Ease in and out smoothly.
    ii = t0.clip(a, b)
    tip += np.exp(-0.5 * (dist / 4.0) ** 2)[:, None] * (tip[a] - tip[ii])
    butt = tip - axis * ll
    grip = [0.12, 0.12]
    grip[close] += gap
    if norm(tip[a : b + 1] - tip[a]).max() > 1.0e-6 or abs(tip[a, 1] - h) > 1.0e-6:
        raise ValueError("Floor lock")
    p, _, _ = grasp_shaft(p, rig, 0, butt, tip, ["Lhand", "Rhand"], grip, ref, arms=arm)
    from .handle import fit_handle

    p = replace(p, events=sorted(set(p.events) | {a, b}))
    return fit_handle(p, x, close, ll, h, a, b)


def compile_events(data, cue, rig, *, meter=True, palms="plant", total=None):
    """Return the executable program, row clock, and optional carrier diagnostics.

    The row sequence and the annotation remain immutable. Pulses use elapsed
    frames between the first and last marked pose. Set meter=False to preserve
    the original subdivision ratios and wrist curves. Otherwise alternating
    unbound wrists can receive a few extra keys around each turn.
    Only *inferred* floor props use these
    defaults. Supply an explicit object to api.compile_program for world targets.
    """
    if rig is None or not isinstance(data, dict):
        raise ValueError("Expected a target rig and a keyframe object")
    if isinstance(cue, dict) and any(not isinstance(x, dict) for x in cue.values()):
        raise ValueError("Each event specification must be an object")
    if (
        not isinstance(cue, dict)
        or set(cue) - {"pulse", "bar", "box"}
        or ("bar" in cue and "box" in cue)
    ):
        raise ValueError("Unknown or multiple two-hand objects")
    if ({"bar", "box"} & cue.keys()) and data.get("palms"):
        raise ValueError("Two-handed props cannot share a floor palm track")
    data, t = elapsed(data, cue.get("pulse"), meter, total=total)
    p = compile_program(decode(data), palms=palms)
    if meter and set(cue) == {"pulse"}:
        from .pulse import meter_turns

        p = meter_turns(p, t[cue["pulse"]["rows"]])
    c, _, _ = execution(p, rig, authored=True, hip_drop=0.0, literal=True)
    info = {}
    if "bar" in cue:
        p, info = attach_bar(p, t, c, rig, cue["bar"])
    if "box" in cue:
        p = attach_box(p, t, c, cue["box"], rig)
    return p, t, info
