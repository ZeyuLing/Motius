"""Anatomical key poses with an explicit switch between free motion and world contact.

Free key vectors are measured in percent of the arm/leg's reach, in a local
frame centred on the shoulder/hip. A contact refers to world space exactly
once. An equal sign copies its world position, even through a full turn.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from .adapt import constraints
from .kinematics import (
    BASES,
    BENDS,
    REST,
    TIPS,
    heading,
    norm,
    tr,
    trunk,
    vec,
)
from .palm import bind_palms
from .program import EFFECTORS, Program, interpolate, positions


@dataclass(frozen=True)
class Chart:
    origin: np.ndarray
    axes: np.ndarray
    reach: np.ndarray

    def world(self, u):
        return self.origin + vec(self.axes, u * self.reach[:, None])

    def local(self, xyz):
        return vec(tr(self.axes), xyz - self.origin) / self.reach[:, None]


def basis(c, rig):
    """Neutral shoulder girdle and a curved thorax inferred from the pose."""
    b = rig.body.astype(float)
    pelvis = trunk(c[:, 3], c[:, 6], c[:, 8])
    chest = trunk(c[:, 3] + c[:, 5], c[:, 4], c[:, 7])
    arc = Rotation.from_matrix(tr(pelvis) @ chest).as_rotvec()
    spine = c[:, :3].copy()
    for j in range(4):
        axis = pelvis @ Rotation.from_rotvec(arc * (j / 4)).as_matrix()
        spine += vec(axis, b[j + 1])
    socket = c[:, None, :3] + vec(pelvis[:, None], b[BASES[2:]])
    clavicle = spine[:, None] + vec(chest[:, None], b[np.asarray(BASES[:2]) - 1])
    spread = np.array([[1.0, 0.10, 0.10], [-1.0, 0.10, 0.10]])
    spread *= (norm(b[BASES[:2]]) / norm(spread))[:, None]
    shoulder = clavicle + vec((chest @ REST.T)[:, None], spread)
    axes = np.stack((chest, chest, pelvis, pelvis), axis=1) @ REST.T
    reach = norm(b[BENDS]) + norm(b[TIPS])
    if np.any(reach < 1.0e-4):
        raise ValueError("Missing or degenerate arm or leg")
    return Chart(np.concatenate((shoulder, socket), axis=1), axes, reach)


def _cell(value, size):
    if (
        not isinstance(value, list)
        or len(value) != size
        or not all(type(x) in (int, float) for x in value)
    ):
        raise ValueError("Invalid coordinate")
    try:
        out = np.asarray(value, float)
    except OverflowError as e:
        raise ValueError("Coordinate outside numeric range") from e
    if not np.isfinite(out).all() or (np.abs(out) > np.finfo(np.float32).max).any():
        raise ValueError("Invalid coordinate")
    return out


def _timing(times, frames):
    if isinstance(times, (list, tuple)) and any(type(x) is bool for x in times):
        raise ValueError("Use integer frames")
    t = np.asarray(times)
    if (
        t.ndim != 1
        or not len(t)
        or t[0] != 0
        or t.dtype.kind not in "iu"
        or np.any(t[1:] <= t[:-1])
        or t[-1] >= np.iinfo(np.intp).max
    ):
        raise ValueError("Expected increasing, zero-based integer frame indices")
    t = t.astype(np.intp, copy=False)
    if frames is not None and (
        type(frames) is not int or frames < 1 or frames >= np.iinfo(np.intp).max
    ):
        raise ValueError("Expected a positive integer frame count")
    if frames is None or frames == t[-1] + 1:
        return t
    if not isinstance(frames, int) or frames < len(t) or len(t) == 1:
        raise ValueError("Cannot preserve the distinct beat times")
    r = np.rint(t * ((frames - 1) / t[-1])).astype("i8")
    # Reserve one sample for every remaining beat.
    a = np.arange(len(t))
    return np.minimum(np.maximum.accumulate(r - a), frames - len(t)) + a


def _spans(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _decode(data, frames=None):
    if not isinstance(data, dict) or set(data) != {"rows"}:
        raise ValueError("A single pose table is required")
    rows = data["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Empty pose table")
    pose = np.zeros((len(rows), 9))
    unit = np.zeros((len(rows), 4, 3))
    target = np.zeros_like(unit)
    fixed = np.zeros((len(rows), 4), bool)
    carry = np.zeros_like(fixed)
    times, labels = [], []
    for i, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != 8 or type(row[0]) is not int:
            raise ValueError(f"Invalid row {i}")
        if not isinstance(row[1], str) or not row[1].strip():
            raise ValueError(f"Missing beat name at row {i}")
        times.append(row[0])
        labels.append(row[1])
        root, angles = row[2:4]
        pose[i, :3] = pose[i - 1, :3] if i and root == "=" else _cell(root, 3) * 0.01
        pose[i, 3:] = (
            pose[i - 1, 3:] if i and angles == "=" else np.deg2rad(_cell(angles, 6))
        )
        for j, v in enumerate(row[4:]):
            if i and v == "=":
                fixed[i, j] = fixed[i - 1, j]
                carry[i, j] = fixed[i, j]
                target[i, j] = target[i - 1, j]
                unit[i, j] = unit[i - 1, j]
            elif isinstance(v, list) and v[:1] == ["!"]:
                x, z = _cell(v[1:], 2) * 0.01
                target[i, j] = pose[i, :3] + vec(
                    heading(pose[i, 3]), np.array([x, 0.0, z])
                )
                target[i, j, 1] = 0.09 if j < 2 else 0.07
                fixed[i, j] = True
            elif isinstance(v, list) and v[:1] == ["@"]:
                target[i, j] = _cell(v[1:], 3) * 0.01
                fixed[i, j] = True
            else:
                unit[i, j] = _cell(v, 3) * 0.01
    return _timing(times, frames), labels, pose, unit, fixed, carry, target


def _compile(data, rig, *, frames=None, palms=True, limit=True, minimum=1):
    """Materialize the compact source as an ordinary editable Program."""
    t, labels, pose, unit, fixed, carry, target = _decode(data, frames)
    grid = np.arange(int(t[-1]) + 1)
    c = np.zeros((len(grid), 21))
    c[:, :9] = interpolate(t, pose, grid)
    chart = basis(c, rig)
    lifted = Chart(chart.origin[t], chart.axes[t], chart.reach)
    unit[fixed] = lifted.local(target)[fixed]
    u = interpolate(t, unit, grid)
    if limit:
        u = u / np.maximum(1.0, norm(u))[..., None]
    xyz = chart.world(u)
    # Interpolate in a common frame throughout the release or landing interval.
    world = xyz[t].copy()
    world[fixed] = target[fixed]
    free = interpolate(t, world, grid)
    mix = interpolate(t, fixed.astype(float), grid)
    xyz += mix[..., None] * (free - xyz)
    explicit = np.zeros((len(c), 4), bool)
    spans = []
    for j in range(4):
        for row in np.flatnonzero(fixed[:, j] & ~carry[:, j]):
            end = row
            while end + 1 < len(t) and carry[end + 1, j]:
                end += 1
            a, b = int(t[row]), int(t[end])
            xyz[a : b + 1, j] = target[row, j]
            explicit[a : b + 1, j] = True
            if j < 2 and data["rows"][row][4 + j][0] == "!":
                spans.append([EFFECTORS[j], a, b])
    c[:, 9:15] = vec(
        tr(heading(c[:, 3]))[:, None], xyz[:, :2] - c[:, None, :3]
    ).reshape(-1, 6)
    c[:, 15:] = xyz[:, 2:].reshape(-1, 6)
    # Adopt the dense Program wire precision before computing any world locks.
    c = c.astype(np.float32).astype(float).round(7)
    program = Program(len(c), grid, c, events=t.tolist())
    if palms and spans:
        program = bind_palms(program, spans, minimum=minimum)
    return program, {
        "times": t,
        "labels": labels,
        "spans": spans,
        "explicit": explicit,
        "fixed": fixed,
        "carry": carry,
        "target": target,
        "xyz": xyz,
        "extension": norm(unit),
        "chart": chart,
    }


def _with_bindings(program, info):
    prior, _ = constraints(program)
    bindings = list(program.bindings)
    fixed = info["fixed"]
    carry = info["carry"]
    t = info["times"]
    for j, joint in enumerate(EFFECTORS):
        for i in np.flatnonzero(fixed[:, j] & ~carry[:, j]):
            r = i
            while r + 1 < len(t) and carry[r + 1, j]:
                r += 1
            a, b = int(t[i]), int(t[r])
            span = slice(a, b + 1)
            if prior[span, j].any():
                if not prior[span, j].all():
                    raise ValueError("Partial overlap with an earlier binding")
                continue
            xyz = info["target"][i, j].tolist()
            bindings.append(
                {"joint": joint, "start": a, "end": b, "track": [[a, *xyz]]}
            )
    out = replace(program, bindings=bindings)
    w, l = constraints(out)
    if not np.array_equal(w, info["explicit"]) or l.any():
        raise ValueError("Inconsistent world bindings after materialization")
    return out


def program(data, rig, *, frames=None, limit=None, palms=True):
    """Compile a normalized pose table in the target skeleton's proportions.

    Raw author replies contain just rows. When routing through the generic
    loader, use format="reach-v1" to distinguish absolute frame indices from
    the elapsed times of ordinary pose tables. World coordinates use cm.
    Explicit feet and hands are bindings. The resulting program contains all
    information needed for playback without the compact author table.
    """
    from . import arcs
    from .interaction import scene

    if (
        not isinstance(data, dict)
        or "rows" not in data
        or data.get("format", "reach-v1") != "reach-v1"
        or set(data) - {"format", "rows", "arcs", "objects", "limit", "rolls"}
    ):
        raise ValueError("Expected normalized pose rows, optional arcs and objects")
    if "limit" in data and type(data["limit"]) is not bool:
        raise ValueError("Expected boolean reach limit")
    if limit is None:
        limit = data.get("limit", True)
    if type(limit) is not bool or type(palms) is not bool:
        raise ValueError("Expected boolean draft switches")
    raw = {"rows": data["rows"]}
    p, info = _compile(raw, rig, frames=frames, limit=limit, palms=palms)
    p = _with_bindings(p, info)
    if "rolls" in data:
        from .roll import apply

        p = apply(p, rig, data, info["times"])
    if "arcs" in data:
        words = deepcopy(data["arcs"])
        t = np.array([e[0] for e in raw["rows"]], dtype=np.intp)
        arcs.validate(words, int(t[-1]) + 1)
        if frames is not None and frames != t[-1] + 1:
            words = arcs.clock(words, lambda i: np.rint(np.interp(i, t, info["times"])))
        p = replace(p, arcs=words)
    if "objects" in data:
        if frames is not None and frames != data["rows"][-1][0] + 1:
            raise ValueError("Compile the scene before retiming its tracks")
        p = scene(p, deepcopy(data["objects"]))
    return p


def measure(curves, times, labels, rig, *, precision=1.0, support=None, points=None):
    """Take a compact measurement on an explicit clock. Support is optional.

    Insert both ends of every declared stationary span. Preserve exact world
    locations independently of the precision of the free pose. A moving
    socket requires a scene track. Never infer a grip from low velocity.
    """
    from . import arcs

    if (
        isinstance(precision, (bool, np.bool_))
        or not isinstance(precision, (float, int, np.floating, np.integer))
        or not np.isfinite(precision)
        or precision < 1.0e-8
    ):
        raise ValueError("Expected positive percent precision")
    c = np.asarray(curves, float)
    if c.ndim != 2 or c.shape[1] not in (21, 63) or not np.isfinite(c).all():
        raise ValueError("Use finite core or full motion curves")
    t = _timing(times, None)
    if t[-1] + 1 != len(c) or isinstance(labels, str) or len(t) != len(labels):
        raise ValueError("Include the first and last frames")
    if not all(isinstance(s, str) and s.strip() for s in labels):
        raise ValueError("Use nonempty beat names")
    beats = dict(zip(t, labels, strict=True))
    m = np.zeros((len(c), 4), bool) if support is None else np.asarray(support)
    if m.dtype != bool or m.shape != (len(c), 4):
        raise ValueError("Expected a boolean support matrix")
    xyz = positions(c)
    for j in range(4):
        for a, b in _spans(m[:, j]):
            if norm(xyz[a:b, j] - xyz[a, j]).max() > 0.0005:
                raise ValueError("Use a scene track for a moving socket")
            for k in (a, b - 1):
                if k in beats:
                    continue
                name = f"contact_{k}"
                while name in beats.values():
                    name += "_"
                beats[k] = name
    t = np.asarray(sorted(beats))
    u = basis(c[t], rig).local(xyz[t])
    rows = []

    def quantize(y):
        p = np.rint(y / precision) * precision
        return (
            p.astype(np.int64).tolist()
            if precision == int(precision) and np.max(abs(p)) < 2.0**62
            else p.tolist()
        )

    for i, k in enumerate(t):
        row = [
            int(k),
            beats[k],
            quantize(c[k, :3] * 100),
            quantize(np.rad2deg(c[k, 3:9])),
        ]
        for j in range(4):
            if m[k, j]:
                if i and m[t[i - 1] : k + 1, j].all():
                    row.append("=")
                else:
                    row.append(["@", *np.round(xyz[k, j] * 100, 5).tolist()])
            else:
                row.append(quantize(u[i, j] * 100))
        rows.append(row)
    table = {"format": "reach-v1", "rows": rows}
    if points is not None:
        table["arcs"] = arcs.measure(points, c, t)
    return table


def parse(text, *, repair=False):
    """Normalize number spelling only within a limb, angle, or root vector.

    Beat names, absolute time stamps and support commands are never guessed.
    """
    from .native import numeric_minus
    from .row_numbers import _TOKEN, _finite, _number, _unique

    def load(t):
        return json.loads(t, object_pairs_hook=_unique, parse_constant=_finite)

    try:
        table = load(text)
        _decode(table)
        return table, []
    except json.JSONDecodeError:
        if not repair:
            raise
    body, minus = numeric_minus(text)
    # Inject a placeholder object into the JSON, then verify its exact location.
    changes = [{"kind": "minus", "offset": v} for v in minus]
    tag = "__number_in_reach__"
    pending = []

    def mark(m):
        if m[2] is None:
            return m[0]
        x = _number(m[2])
        if x is None:
            return m[0]
        pending.append((m.start(2), m[2], int(x)))
        return m[1] + json.dumps({tag: len(pending)})

    raw = load(_TOKEN.sub(mark, body))
    if (
        not isinstance(raw, dict)
        or set(raw) != {"rows"}
        or not isinstance(raw.get("rows"), list)
    ):
        raise ValueError("Missing pose table")
    used = 0
    for row, v in enumerate(raw["rows"]):
        if not isinstance(v, list) or len(v) != 8:
            raise ValueError("Invalid pose width")
        for col, cell in enumerate(v[2:], 2):
            if not isinstance(cell, list):
                continue
            for index, x in enumerate(cell):
                if not isinstance(x, dict):
                    continue
                if used >= len(pending) or x != {tag: used + 1}:
                    raise ValueError("Unexpected number placeholder")
                pos, word, value = pending[used]
                changes.append(
                    {
                        "kind": "number",
                        "row": row,
                        "column": col,
                        "axis": index,
                        "offset": pos,
                        "raw": word,
                        "value": value,
                    }
                )
                cell[index] = value
                used += 1
    if used != len(pending):
        raise ValueError("A numeric repair would change non-coordinate fields")
    _decode(raw)
    return raw, changes
