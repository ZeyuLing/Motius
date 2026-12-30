"""Compile sparsely referenced poses into an independent elapsed-pose program."""

from __future__ import annotations

import itertools
from copy import deepcopy

import numpy as np

from .keyframes import _emit, _grid, decode, encode_bounded
from .program import CORE, Program


def materialize(curves, keys, *, decimals=1, bounds=None, points=None):
    """Expand a list of [source frame, beat name] using measured core tracks.

    The first and last frames are mandatory. The source clock is retained.
    Supplying (position_m, angle_deg) keeps every named pose and may insert
    additional unlabeled rows to bound interpolation error. No binding or
    object is inferred. The result can be edited and played without curves.
    Optional measured joint centres [frames, 73, 3] add four direction bytes
    per named pose. Intermediate timing corrections carry no new directions.
    """
    if type(decimals) is not int or not 0 <= decimals <= 4:
        raise ValueError("Choose zero to four fractional digits")
    x = np.asarray(curves)
    if (
        x.ndim != 2
        or not len(x)
        or x.shape[1] < CORE
        or x.dtype.kind not in "fiu"
        or not np.isfinite(x[:, :CORE]).all()
    ):
        raise ValueError("Expected finite observed core tracks")
    if not isinstance(keys, (list, tuple)) or not keys:
        raise ValueError("Missing pose references")
    names = {}
    last = -1
    for row in keys:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Each reference needs an absolute frame and a beat label")
        frame, name = row
        if (
            isinstance(frame, (bool, np.bool_))
            or not isinstance(frame, (int, np.integer))
            or not last < frame < len(x)
        ):
            raise ValueError("References must be ordered distinct frame indices")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Provide a name for each reference")
        last = int(frame)
        names[last] = name
    if 0 not in names or last != len(x) - 1:
        raise ValueError("Keep the first and last source frames")
    if bounds is None:
        result = _emit(_grid(x, decimals), list(names))
    else:
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError("Expected a position and an angle tolerance")
        radius, angle = bounds
        result = encode_bounded(
            x, position=radius, angle=angle, events=list(names), decimals=decimals
        )
    at = 0
    for row in result["rows"]:
        at += row[0]
        row[1] = names.get(at, "")
    if points is not None:
        from .arcs import measure

        result["arcs"] = measure(points, x, list(names))
    return result


# Fractional centimetres and angles on a common integer lattice. Work with the
# row values directly since the normal decoder drops redundant hold knots.


def _parts(program):
    if (
        not isinstance(program, dict)
        or set(program) != {"rows", "palms"}
        or program["palms"] != []
    ):
        raise ValueError("Expected only core poses with no palm spans")
    result = decode(program)
    times, names = zip(*result["phases"], strict=True)
    if times[-1] > 100_000_000:
        raise ValueError("Pose clock outside the integer interpolation range")
    rows = []
    last = [None] * 6
    for row in program["rows"]:
        last = [p if a == "=" else a for a, p in zip(row[2:], last, strict=True)]
        rows.append([z for a in last for z in a])
    vals = np.asarray(rows, dtype=np.float64) * 10
    if np.any(np.abs(vals) > 1e8) or not np.allclose(
        vals, np.rint(vals), rtol=0, atol=1e-6
    ):
        raise ValueError("Expected millimetres and tenths of degrees")
    return np.array(times, dtype=np.int64), list(names), np.rint(vals).astype(np.int64)


def _blend(x, y, offset, span):
    return ((span - offset) * x + offset * y + span // 2) // span


def _table(t, labels, v):
    if len(t) == 0 or len(t) != len(labels) or len(t) != len(v):
        raise ValueError("Missing rows")
    result = _emit(np.asarray(v) / 10, np.arange(len(t)))
    prev = 0
    for row, at, name in zip(result["rows"], t, labels, strict=True):
        row[:2] = int(at - prev), name
        prev = at
    return result


def _order(left, right, depth=None):
    if right - left <= 1 or depth == 0:
        return
    i = (left + right) // 2
    yield left, i, right
    next_level = None if depth is None else depth - 1
    yield from _order(left, i, next_level)
    yield from _order(i, right, next_level)


def _pack(offset, r):
    values = r.tolist()
    nz = [v for v in values if v]
    if len(nz) >= 19:
        return [offset, *values]
    flag = sum(1 << i for i, v in enumerate(values) if v)
    return [offset, flag, *nz]


def _delta(row):
    if (
        not isinstance(row, list)
        or not 2 <= len(row) <= 22
        or any(type(v) is not int or abs(v) > 2 * 10**8 for v in row)
    ):
        raise ValueError("Expected one correction")
    if len(row) == 22:
        return row[1:]
    flag = row[1]
    if not 0 <= flag < 1 << 21 or flag.bit_count() != len(row) - 2:
        raise ValueError("Inconsistent correction")
    it = iter(row[2:])
    return [next(it) if flag >> i & 1 else 0 for i in range(21)]


def compact(table):
    """Attach blank intermediate poses to named beats on the one-decimal grid.

    The optional ninth field stores ascending time offsets since the last
    named beat. In each interval encode the middle knot as an offset from
    its linear prediction, then recurse independently to its left and right.
    Rows store all 21 offsets, or one integer indicating occupied components
    followed by the nonzero offsets. Units are mm and tenths of a degree.
    The compact form represents a measured core trajectory with no bindings.
    """
    if isinstance(table, dict) and "arcs" in table:
        payload = dict(table)
        arcs = payload.pop("arcs")
        return dict(compact(payload), arcs=deepcopy(arcs))
    t, names, v = _parts(table)
    idx = [i for i, z in enumerate(names) if z]
    if (
        any(not names[j].strip() for j in idx)
        or not idx
        or idx[0] != 0
        or idx[-1] != len(t) - 1
    ):
        raise ValueError("Start and end need labels")
    dst = _table(t[idx], [names[i] for i in idx], v[idx])
    for target, (a, b) in enumerate(itertools.pairwise(idx), 1):
        if b - a > 1:
            group = [None] * (b - a - 1)
            for left, i, right in _order(a, b):
                pred = _blend(v[left], v[right], t[i] - t[left], t[right] - t[left])
                group[i - a - 1] = _pack(int(t[i] - t[a]), v[i] - pred)
            dst["rows"][target].append(group)
    return dst


def expand(doc, *, depth=None):
    """Recover ordinary keyframe rows. Depth zero yields just the named poses.

    Only full expansion recovers the input error bounds. Partial expansion
    is a preview and re-evaluates the cubic curves on the selected knots.
    """
    if (
        not isinstance(doc, dict)
        or not isinstance(doc.get("rows"), list)
        or not doc["rows"]
    ):
        raise ValueError("Expected a nonempty pose table")
    if "arcs" in doc:
        payload = dict(doc)
        arcs = payload.pop("arcs")
        return dict(expand(payload, depth=depth), arcs=deepcopy(arcs))
    if depth is not None and (type(depth) is not int or depth < 0):
        raise ValueError("Invalid depth")
    if any(not isinstance(r, list) or len(r) not in (8, 9) for r in doc["rows"]):
        raise ValueError("Expected rows")
    base = dict(doc, rows=[r[:8] for r in doc["rows"]])
    t, n, v = _parts(base)
    if not all(s.strip() for s in n) or len(doc["rows"][0]) != 8:
        raise ValueError("Missing beat or corrections before start")
    ticks = [0]
    labels = [n[0]]
    values = [v[0]]
    for i, row in enumerate(doc["rows"][1:]):
        if len(row) == 9:
            g = row[8]
            if not isinstance(g, list) or not g:
                raise ValueError("Missing passing poses")
            delta = [_delta(r) for r in g]
            u = [0] + [r[0] for r in g] + [row[0]]
            if any(a >= b for a, b in itertools.pairwise(u)):
                raise ValueError("Passing poses must be strictly interior and ordered")
            z = [v[i]] + [None] * len(g) + [v[i + 1]]
            for a, j, b in _order(0, len(z) - 1, depth):
                z[j] = _blend(z[a], z[b], u[j] - u[a], u[b] - u[a]) + delta[j - 1]
                if np.any(np.abs(z[j]) > 1e8):
                    raise ValueError("Correction outside the representable range")
            for j in range(1, len(u) - 1):
                if z[j] is not None:
                    ticks.append(t[i] + u[j])
                    labels.append("")
                    values.append(z[j])
        ticks.append(t[i + 1])
        labels.append(n[i + 1])
        values.append(v[i + 1])
    return _table(ticks, labels, values)


def change_beat(doc, index, *, values=None, elapsed=None, label=None):
    """Edit one compact row, preserving all other named poses and timing gaps.

    Values are an absolute vector of 21 numbers, in centimetres and degrees.
    Elapsed is the new interval from the previous named beat, in 30 Hz ticks.
    Rescale passing times and keep their offsets from the linear predictors.
    Unchanged rows are expanded before making a change so that an equality
    marker on a later beat cannot accidentally change its value.
    """
    if isinstance(doc, dict) and "arcs" in doc:
        from .arcs import clock, validate

        base = dict(doc)
        arcs = base.pop("arcs")
        changed = change_beat(base, index, values=values, elapsed=elapsed, label=label)
        before = np.cumsum([r[0] for r in base["rows"]])
        after = np.cumsum([r[0] for r in changed["rows"]])
        validate(arcs, int(before[-1]) + 1)
        changed["arcs"] = clock(
            arcs, lambda i: round(float(np.interp(i, before, after)))
        )
        return changed
    if isinstance(doc, dict) and "blend" in doc:
        base = dict(doc)
        blend = base.pop("blend")
        _check_blend(blend)
        return dict(
            change_beat(base, index, values=values, elapsed=elapsed, label=label),
            blend=blend,
        )
    expand(doc)
    times, names, v = _parts(dict(doc, rows=[r[:8] for r in doc["rows"]]))
    if type(index) is not int or not 0 <= index < len(times):
        raise ValueError("Expected a zero-based named beat index")
    groups = {j: deepcopy(r[8]) for j, r in enumerate(doc["rows"]) if len(r) == 9}
    if label is not None:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Expected a nonempty beat label")
        names[index] = label
    if values is not None:
        a = np.asarray(values)
        if a.shape != (CORE,) or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            raise ValueError("Expected 21 finite coordinates")
        x = a.astype(float) * 10
        if np.any(np.abs(x) > 1e8) or not np.allclose(
            x, np.rint(x), rtol=0, atol=1.0e-6
        ):
            raise ValueError("Expected millimetres and tenths of degrees")
        v[index] = np.rint(x).astype(np.int64)
    if elapsed is not None:
        if (
            type(elapsed) is not int
            or not 0 <= elapsed <= 100_000_000
            or (elapsed == 0) != (index == 0)
        ):
            raise ValueError("Only the first beat must be at zero")
        if index:
            old = int(times[index] - times[index - 1])
            for row in groups.get(index, []):
                row[0] = (row[0] * elapsed + old // 2) // old
            times[index:] += elapsed - old
    result = _table(times, names, v)
    for j, group in groups.items():
        result["rows"][j].append(group)
    expand(result)
    return result


def _ordinary(doc):
    if not isinstance(doc, dict) or not isinstance(doc.get("rows"), list):
        raise TypeError("Expected a pose table")
    if any(isinstance(r, list) and len(r) == 9 for r in doc["rows"]):
        return expand(doc)
    return doc


def smooth(curves, table):
    """Select interpolation at extraction time. Keep every pose on the same clock.

    Measured core poses must be on the one-decimal grid. Compare the default
    cubic against blends with a natural spline, in steps of one quarter for
    each of the seven tracks. Reject increases in endpoint and torso errors,
    root error, velocity, jerk, support motion and ground penetration. Return
    a self-contained document. The optional blend word is read by program().
    Motion edits require a fresh check if an error guarantee is needed.
    """
    from ._reference_spline import select

    if isinstance(table, dict) and "arcs" in table:
        payload = dict(table)
        arcs = payload.pop("arcs")
        return dict(smooth(curves, payload), arcs=deepcopy(arcs))
    d = _ordinary(table)
    t, _, v = _parts(d)
    p = Program.author(decode(d))
    x = np.asarray(curves)
    if (
        x.ndim != 2
        or x.shape[0] != p.frames
        or x.shape[1] < CORE
        or x.dtype.kind not in "fiu"
        or not np.isfinite(x[:, :CORE]).all()
    ):
        raise ValueError("Expected measured core curves on the same frame clock")
    out = deepcopy(table)
    if len(x) >= 4 and len(t) >= 2:
        setting = select(x, p, t, v)
        if setting != "0000000":
            out["blend"] = setting
    return out


def program(doc):
    """Compile measured rows, optional compact intervals and a blend word."""
    if not isinstance(doc, dict):
        raise TypeError("Expected a pose table")
    d = dict(doc)
    if "arcs" in d:
        from dataclasses import replace

        arcs = d.pop("arcs")
        return replace(program(d), arcs=deepcopy(arcs))
    blend = d.pop("blend", None)
    d = _ordinary(d)
    p = Program.author(decode(d))
    if blend is None:
        return p
    from ._reference_spline import compile_grid

    _check_blend(blend)
    t, _, v = _parts(d)
    return compile_grid(p, t, v, blend)


def _check_blend(blend):
    if (
        not isinstance(blend, str)
        or len(blend) != 7
        or any(c not in "01234" for c in blend)
    ):
        raise ValueError("Expected seven interpolation settings from zero to four")
