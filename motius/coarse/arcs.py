"""Optional elbow and knee controls in the executable program.

A row is [frame, left elbow, right elbow, left knee, right knee]. A value
of 255 means omitted. Otherwise the high two bits select the local chart
and the low six encode one turn around the base-to-tip line.
"""

import itertools
from dataclasses import replace

import numpy as np

from . import _arc_solver as solver
from .kinematics import BENDS, BODY73, TIPS, fk, norm, to_global, tr, vec


def validate(arcs, frames):
    if not isinstance(arcs, dict) or set(arcs).difference(("pose", "change")):
        raise ValueError("Expected pose or change arc tracks")
    seen = np.zeros(4, bool)
    for rows in arcs.values():
        if not isinstance(rows, list) or not rows:
            raise ValueError("Expected a nonempty list of arc keys")
        previous = -1
        used = np.zeros(4, bool)
        for row in rows:
            if (
                not isinstance(row, list)
                or len(row) != 5
                or any(type(x) is not int for x in row)
                or not previous < row[0] < frames
                or any(x != 255 and not 0 <= x < 192 for x in row[1:])
            ):
                raise ValueError("Invalid arc key or time")
            previous = row[0]
            used |= np.asarray(row[1:]) != 255
        if (used & seen).any():
            raise ValueError("Two arc tracks for one limb")
        seen |= used


def measure(points, curves, times, *, mode="pose"):
    """Sample at the listed beats, in the measured trunk frame. No source at replay."""
    y = np.asarray(points)
    c = np.asarray(curves)
    t = np.asarray(times)
    if (
        c.ndim != 2
        or c.shape[1] < 9
        or y.shape != (len(c), 73, 3)
        or t.ndim != 1
        or not len(t)
        or t.dtype.kind not in "ui"
        or np.any(t[1:] <= t[:-1])
        or t[0] < 0
        or t[-1] >= len(c)
        or not np.isfinite(c[t, :9]).all()
        or not np.isfinite(y[t]).all()
    ):
        raise ValueError(
            "Expected matching 73-joint positions, core tracks and sorted frame indices"
        )
    data = solver.pack(y.astype(float, copy=False), c, t)
    rows = {mode: [[int(i), *word.tolist()] for i, word in zip(t, data, strict=True)]}
    validate(rows, len(c))
    return rows


def clock(arcs, update):
    """Remap the times of discrete measurements without interpolating the byte codes."""
    result = {}
    for name, rows in arcs.items():
        result[name] = [[int(update(i)), *v] for i, *v in rows]
        u = [r[0] for r in result[name]]
        if any(a >= b for a, b in itertools.pairwise(u)):
            raise ValueError("Retime collapses distinct arc keys")
    return result


def combine(upper, lower):
    """Select both elbows from upper and both knees from lower, with their own clocks."""
    result = {}
    for name in ("pose", "change"):
        target = {}
        for src, a in ((upper, 0), (lower, 2)):
            for t, *values in src.get(name, []):
                part = values[a : a + 2]
                if part != [255, 255]:
                    dest = target.setdefault(t, [255] * 4)
                    dest[a : a + 2] = part
        if target:
            result[name] = [[t, *row] for t, row in sorted(target.items())]
    return result


def apply(pose, curves, program, rig, *, floor=True, offset=None):
    """Try the optional correction without moving a grip, an ankle or a finger."""
    from .interaction import errors
    from .program import POLES
    from .shaft_clearance import gaps
    from .shaft_clearance import geometry as shaft
    from .surface import geometry, touch

    if not program.arcs or pose.surface_hits or pose.grip_penetration > 0.001:
        return pose
    n = len(curves)
    validate(program.arcs, n)
    if n != program.frames or n != len(pose.local):
        raise ValueError("Arc clock mismatch")
    q = pose.local.astype(float, copy=False)
    g = to_global(q, rig.parents)
    x = fk(g, rig.offsets.astype(float), pose.root.astype(float), rig.parents)
    angular = solver.gradient(x, g, q, rig, (0.5, 0.5))
    angle = np.zeros((n, 4))
    for mode, rows in program.arcs.items():
        values = np.asarray(rows)
        term = solver.directions(
            x, curves, values[:, 0], values[:, 1:].astype(np.uint8)
        )
        angle += solver.solve_arc(x, term, angular, mode == "change")
    # Independent absolute bend tracks and named poles have precedence.
    if curves.shape[1] >= 33:
        angle[:, curves[:, 21:33].reshape(n, 4, 3).any(axis=(0, 2))] = 0.0
    for j, name in enumerate(POLES):
        if name in program.tracks:
            angle[:, j] = 0.0
    if not np.any(abs(angle) > 1.0e-12):
        return pose
    box = geometry(program, offset)
    tool = shaft(program, offset)
    stable = np.ones(73, bool)
    stable[BODY73[BENDS]] = False
    for factor in (1.0, 0.5, 0.25):
        pred = solver.apply(q, g, x, rig, angle * factor, floor=floor)
        y = rig.positions(pred, pose.root)
        if not np.isfinite(y).all() or norm((x - y)[:, stable]).max() > 1.0e-8:
            continue
        if floor and np.min(y[..., 1]) < min(-1.0e-6, np.min(x[..., 1]) - 1.0e-7):
            continue
        if box is not None:
            v = vec(tr(box.rotation)[:, None], y - box.center[:, None])
            if touch(v[:, rig.parents[1:]], v[:, 1:], box.extent).any():
                continue
        if tool is not None and np.any(gaps(y, tool) < -1.0e-5):
            continue
        d = norm(y[:, BODY73[TIPS]] - pose.goals)
        out = replace(pose, local=pred, residual=d)
        if pose.marker_error is not None or pose.angle_error is not None:
            out.marker_error, out.angle_error = errors(out, rig, curves, program)
        try:
            out.check()
        except ValueError:
            continue
        return out
    return pose
