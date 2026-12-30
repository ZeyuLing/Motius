"""Measure free anatomical keys under a world-space replay tolerance.

Both forward and inverse use the identical generator. The adaptive grid sees
the error *after* trunk composition and the actual interpolation. The
trajectory is unnecessary after capture.
"""

from __future__ import annotations

import numpy as np

from .anatomy import measure, program
from .kinematics import norm
from .program import positions


def _ratio(source, result, position, angle):
    xyz = norm(positions(result) - positions(source)).max(axis=-1)
    trans = norm(result[:, :3] - source[:, :3])
    deg = np.rad2deg(np.max(abs(result[:, 3:9] - source[:, 3:9]), axis=1))
    return np.maximum.reduce([xyz / position, trans / position, deg / angle])


def _select(scale, t):
    new = np.flatnonzero(scale > 1.0)
    if not len(new):
        return new
    # A new key in each disjoint interval. Favour maxima over a fixed grid.
    bucket = np.searchsorted(t, new)
    at = np.r_[True, bucket[1:] != bucket[:-1]]
    groups = np.cumsum(at) - 1
    order = np.lexsort((new, -scale[new], groups))
    return new[order[at]]


def _canonical(d):
    # Shrink exact integer decimal cells and losslessly repeat local keys.
    last = [None] * 6
    for row in d["rows"]:
        for j, x in enumerate(row[2:]):
            if not isinstance(x, list):
                last[j] = None
                continue
            if x[0] in ("@", "!"):
                last[j] = None
                continue
            val = [int(y) if int(y) == y else round(y, 5) for y in x]
            row[2 + j] = "=" if val == last[j] else val
            last[j] = val
    return d


def fit(curves, rig, *, beats=(), position=0.018, angle=4.0, points=None, support=None):
    """Fit a complete table. Beats are ordered absolute (frame, name) pairs.

    Test Euclidean errors at the pelvis, wrists and ankles in metres, and
    each unwrapped angle in degrees, at every sample on this skeleton.
    The guarantee concerns the executable trajectory before refinement.
    A free wrist may travel beyond its neutral reach as a shoulder elevates.
    """
    x = np.asarray(curves, float)
    if (
        x.ndim != 2
        or not len(x)
        or x.shape[1] not in (21, 63)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Use finite 21- or 63-channel curves")
    for p in position, angle:
        if (
            isinstance(p, (bool, np.bool_))
            or not isinstance(p, (float, int, np.floating, np.integer))
            or not np.isfinite(p)
            or p <= 0
        ):
            raise ValueError("Expected positive finite position and angle tolerances")
    labels = {}
    previous = -1
    for idx, label in beats:
        if (
            isinstance(idx, (bool, np.bool_))
            or not isinstance(idx, (int, np.integer))
            or idx <= previous
            or idx >= len(x)
            or not isinstance(label, str)
            or not label.strip()
        ):
            raise ValueError(
                "Beats need distinct increasing indices and non-empty names"
            )
        labels[idx] = label
        previous = idx
    t = np.unique([0, len(x) - 1, *labels])
    precision = 1.0
    limited = True
    while True:
        names = [labels.get(k, str(k)) for k in t]
        doc = measure(x, t, names, rig, precision=precision, support=support)
        t = np.array([p[0] for p in doc["rows"]])
        labels.update({p[0]: p[1] for p in doc["rows"] if p[0] not in labels})
        y = program(doc, rig, limit=limited).execute().astype(float)
        r = _ratio(x, y, position, angle)
        if not np.isfinite(r).all():
            raise ValueError("Nonfinite reconstruction")
        if not (r > 1.0).any():
            break
        if (r[t] > 1.0).any():
            if limited:
                free = program(doc, rig, limit=False).execute().astype(float)
                if np.any(r[t] - _ratio(x, free, position, angle)[t] > 0.00001):
                    limited = False
                    continue
            if precision < 1.1e-5:
                raise ValueError("Tolerance below available wire or support precision")
            precision = round(precision * 0.1, 6)
            continue
        additional = _select(r, t)
        t = np.union1d(t, additional)
    if not limited:
        doc["limit"] = False
    if points is not None:
        from .arcs import measure as arcs

        doc["arcs"] = arcs(points, x, t)
    doc = _canonical(doc)
    decoded = program(doc, rig).execute().astype(float)
    if _ratio(x, decoded, position, angle).max() > 1.0:
        raise ValueError("Precision lost while shortening the pose table")
    return doc
