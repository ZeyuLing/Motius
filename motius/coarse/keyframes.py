"""Sparse whole-body keys on a relative clock. Labels never enter the flow."""

from __future__ import annotations

from numbers import Real

import numpy as np

from .program import (
    BEND_TRACKS,
    CORE,
    ROTATIONS,
    WIDTH,
    Program,
    interpolate,
    positions,
)

TEMPLATE = """One inference only. No tools, files, internet, delegation or prose. Choreograph a vivid, physically readable full-body performance of the caption. Use only the caption. Return ONE strict compact JSON object, no prose or markdown:
{"rows":[[dt,"beat",hip,torso,LW,RW,LA,RA],...],"palms":[]}
One row per key pose, 8 fields exactly. Each brief verb or transition can be its own beat. Plan timing to fit all the actions and their style. No fixed total duration. dt is the number of 30fps frames SINCE THE PREVIOUS ROW, first dt 0, then positive integers. For example, a quick impact may be 2-4 frames after anticipation, a hold may take dozens of frames. Allow long multi-action phrases enough time. "beat" is a very short label, not an instruction. Use 6-26 poses for a single action, up to 42 for complex sequences. Time between keys uses smooth shape-preserving cubics.
All distances in integer CENTIMETRES. Y up, ground y=0. Actor faces +Z at heading 0, turns toward +X with positive yaw, actor's LEFT is +X, RIGHT -X.
hip = world [x,y,z] midpoint between hip joints, standing y about 88, crouch 55-72. Start near x=z=0. torso = six angles [yaw, chestPitch, chestTwist, hipPitch, chestLeanLeft, hipLeanLeft], degrees, absolute pitch positive forward, twist relative to hips positive left. Unwrap angles across turns, including somersaults. Keep spine differences plausible. In a roll or inversion hips turn too, no upward snapping of pitch.
LW, RW = wrist [x,y,z] relative to hip in yaw-local space; relaxed about [26,1,9] and [-26,1,9]. Shoulder at [+/-20,52,6] before leaning, arms reach up to 56 each. Account for chest pitch. LA, RA = ankle [x,y,z] in WORLD coordinates. Ankle height 7 on the ground. Legs reach 85 from the two hips. Alternate foot supports and lifted swing keys. Keep the feet moving with the pelvis in travel and turns. Keep each stance point exactly fixed. For any unchanged triple or torso, write the string "=" to repeat the prior value, especially supporting feet. First row must be numeric. Preserve specified counts, sides, energy, order, holds, balance, accents and recovery. Never replace an action by a label. Imagine props if needed.
Only for a palm supporting weight on the floor, add ["L",firstRow,lastRow] or ["R",firstRow,lastRow] to palms with inclusive zero-based ROW indices and keep that wrist low. Otherwise leave palms empty.
Caption: """
# The primary template stays identical when a caller opts out of timing.
TIMED = TEMPLATE.replace(
    "Caption: ",
    """For a timed series of repeated gestures, show one clear preparation before the first stroke and one recovery after the last. Unless the caption fixes the start or end pose, move the working wrist from a relaxed middle position to the first extreme and back toward the middle after the final extreme, visibly along the main stroke axis (roughly 25–35 cm each, at least 6 frames each). Put these outside the specified stroke duration and never count them as strokes. For a large alternating gesture, use the two opposite endpoints and optionally an intermediate passing pose per stroke. Other simultaneous motions and contacts still matter.
Caption: """,
)

# Alternate ankle instructions only. Both writers emit exactly the same
# rows. The complete prompt is fingerprinted before compilation.
FOOTWORK = TEMPLATE.replace(
    "Alternate foot supports and lifted swing keys. Keep the feet moving with the pelvis in travel and turns. Keep each stance point exactly fixed.",
    "A foot is supported by its sole, not by a nail through the ankle. Keep an ankle fixed at the same world point while flat and load-bearing. Where the weight moves, include heel lift, a push from the toes, clear swing and a new landing. A toe pivot carries the ankle UP and a little forward in a short arc. Let the other ankle pass the support as the pelvis travels. A quick run has moments when both feet are off the floor. Use realistic distance: one ordinary step travels about 60-80 cm, running can cover several metres a second. Show purposeful footwork in turns and changes of weight. Preserve real holds and quiet feet when appropriate.",
)


def _pose(cell, size, previous):
    if isinstance(cell, str) and cell == "=":
        if previous is None:
            raise ValueError("A repeated coordinate requires a preceding pose")
        return previous
    if not isinstance(cell, (list, tuple)) or len(cell) != size:
        raise ValueError(f"Expected {size} coordinates")
    if any(
        isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x)
        for x in cell
    ):
        raise ValueError("Expected finite coordinates")
    return list(cell)


def _track(keys):
    # Preserve both ends of a hold. A repeated interior knot has zero
    # derivatives on both sides, so its removal preserves PCHIP exactly.
    keep = (
        [True]
        + [
            x[1:] != y[1:] or y[1:] != z[1:]
            for x, y, z in zip(keys, keys[1:], keys[2:])
        ]
        + [True]
    )
    return [r for r, take in zip(keys, keep) if take]


class _BeatTimes:
    """Resolve semantic references against the edited clock, before compilation."""

    def __init__(self, phases):
        self.indices = {}
        self.phases = phases
        for i, (_, name) in enumerate(phases):
            self.indices[name] = None if name in self.indices else i

    def index(self, name):
        i = self.indices.get(name)
        if not name.strip() or i is None:
            raise ValueError(f"Expected a unique beat label, got {name!r}")
        return i

    def frame(self, time):
        if isinstance(time, str):
            return self.phases[self.index(time)][0]
        return time

    def track(self, keys):
        if not isinstance(keys, (list, tuple)):
            return keys
        return [[self.frame(t), *value] for t, *value in keys]

    def binding(self, entry):
        result = dict(entry)
        for key in ("start", "end"):
            if key in result:
                result[key] = self.frame(result[key])
        for key in ("track", "carrier", "orientation"):
            if key in result:
                result[key] = self.track(result[key])
        return result

    def object(self, entry):
        result = dict(entry)
        for key in ("translation", "rotation"):
            if key in result:
                result[key] = self.track(result[key])
        if "grips" in result:
            result["grips"] = [self.binding(v) for v in result["grips"]]
        return result

    def extras(self, data):
        fields = {}
        if "events" in data:
            fields["events"] = [self.frame(t) for t in data["events"]]
        if "bindings" in data:
            fields["bindings"] = [self.binding(v) for v in data["bindings"]]
        if "objects" in data:
            fields["objects"] = [self.object(v) for v in data["objects"]]
        for k in ("poles", "detail"):
            if k in data:
                fields[k] = {name: self.track(v) for name, v in (data[k] or {}).items()}
        return fields


def decode(data):
    """Translate elapsed-frame rows to independent tracks in metres and degrees.

    The hip column is already centred on the joint. Both palm endpoints
    are inclusive row indices or unique beat labels. Scene tracks and edits are applied
    to the resulting Program in the ordinary world coordinate convention.
    """
    if isinstance(data, dict) and "arcs" in data:
        from copy import deepcopy

        from .arcs import validate

        core = dict(data)
        arcs = core.pop("arcs")
        result = decode(core)
        validate(arcs, result["frames"])
        return dict(result, arcs=deepcopy(arcs))
    if not isinstance(data, dict) or set(data) - {
        "rows",
        "palms",
        "detail",
        "poles",
        "objects",
        "events",
        "bindings",
    }:
        raise ValueError("Expected rows and optional palms")
    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Missing pose rows")
    tracks = [[] for _ in range(7)]
    last = [None] * 6
    phases = []
    at = 0
    for i, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != 8:
            raise ValueError(f"Expected eight columns in row {i}")
        dt, label, *cols = row
        if type(dt) is not int or (dt != 0 if not i else dt <= 0):
            raise ValueError(f"Invalid elapsed frame count at row {i}")
        if not isinstance(label, str):
            raise TypeError("Expected a text beat label")
        at += dt
        phases.append([at, label])
        last = [
            _pose(cell, width, prev)
            for cell, width, prev in zip(cols, [3, 6, 3, 3, 3, 3], last, strict=True)
        ]
        hip, body, *tips = last
        for j, cell in enumerate([hip, body[:3], body[3:], *tips]):
            coords = cell if j in (1, 2) else [v / 100 for v in cell]
            tracks[j].append([at, *coords])
    clock = _BeatTimes(phases)
    contacts = []
    if not isinstance(data.get("palms", []), list):
        raise TypeError("Expected palm spans")
    for span in data.get("palms", []):
        if not isinstance(span, list) or len(span) != 3:
            raise ValueError("Invalid palm span")
        side, a, b = span
        if isinstance(a, str) and isinstance(b, str):
            a, b = clock.index(a), clock.index(b)
        if (
            side not in ("L", "R")
            or type(a) is not int
            or type(b) is not int
            or not 0 <= a <= b < len(rows)
        ):
            raise ValueError("Expected palm and inclusive row indices")
        contacts.append([side + "hand", phases[a][0], phases[b][0]])
    hip, body, tilt, lw, rw, la, ra = map(_track, tracks)
    return {
        "frames": at + 1,
        "root": hip,
        "body": body,
        "tilt": tilt,
        "arms": [lw, rw],
        "feet": [la, ra],
        "phases": phases,
        "relations": contacts,
        **clock.extras(data),
    }


def encode(curves, *, stride=6, events=(), tolerance=None, decimals=0):
    """Inverse of the core pose notation, quantized to centimetres and degrees.

    The default grid matches the author request. Set decimals=1 to store
    measured positions with millimetre precision and angles in tenths of a
    degree. Quantization bounds apply at the stored keys only.
    Accept observed curves. Preserve an accompanying
    original scene or explicit binding separately when editing such a program.
    """
    if type(decimals) is not int or not 0 <= decimals <= 4:
        raise ValueError("Choose zero to four fractional digits")
    x = np.asarray(curves)
    if x.ndim != 2 or x.shape[1] < CORE or not np.isfinite(x[:, :CORE]).all():
        raise ValueError("Expected a finite core pose for every frame")
    fit = Program.fit(
        x,
        stride=stride,
        events=events,
        detail=False,
        quantize=False,
        tolerance=tolerance,
    )
    return _emit(_grid(x, decimals), fit.times)


def _grid(x, decimals):
    a = x[:, :CORE].astype(np.float64)
    a[:, :3] *= 100
    a[:, 3:9] = np.rad2deg(a[:, 3:9])
    a[:, 9:] *= 100
    return np.round(a, decimals) if decimals else np.rint(a).astype(np.int64)


def _emit(grid, keys):
    rows = []
    prev = [None] * 6
    last = 0
    for f in keys:
        coords = grid[f].tolist()
        if isinstance(coords[0], float):
            coords = [int(x) if x.is_integer() else x for x in coords]
        cols = [
            coords[:3],
            coords[3:9],
            coords[9:12],
            coords[12:15],
            coords[15:18],
            coords[18:],
        ]
        rows.append(
            [
                int(f) - last,
                "",
                *["=" if v == p else v for v, p in zip(cols, prev, strict=True)],
            ]
        )
        prev = cols
        last = int(f)
    return {"rows": rows, "palms": []}


def encode_bounded(
    curves, *, position=0.018, angle=4.0, events=(), decimals=1, detail=False
):
    """Fit whole poses under a per-frame bound on replay of the core tracks.

    Position is a Euclidean radius in metres for the hip, wrists and ankles
    in world space. Angle is a limit in degrees on each of the six unwrapped
    torso channels. Each bound may be scalar or an array of length T. An
    event forces an authored row. Further scene edits, projection and
    subsequent refinement have separate contracts.
    """
    return _bounded(curves, position, angle, events, decimals, detail, True)


def bounded_program(
    curves, *, position=0.018, angle=4.0, events=(), decimals=1, detail=True
):
    """Same knots on a shared numeric clock for packing measured pairs."""
    return _bounded(curves, position, angle, events, decimals, detail, False)


def _bounded(curves, position, angle, events, decimals, detail, as_rows):
    x = np.asarray(curves)
    if (
        x.ndim != 2
        or x.shape[1] < CORE
        or not len(x)
        or not np.isfinite(x[:, :CORE]).all()
    ):
        raise ValueError("Expected a nonempty finite core sequence")
    if type(decimals) is not int or not 0 <= decimals <= 4:
        raise ValueError("Choose zero to four fractional digits")
    n = len(x)
    tags = list(events)
    if any(
        isinstance(i, (bool, np.bool_))
        or not isinstance(i, (int, np.integer))
        or i < 0
        or i >= n
        for i in tags
    ):
        raise ValueError("Events must be frame indices")

    def limits(v):
        a = np.broadcast_to(np.asarray(v, dtype=float), (n,))
        if not np.all(np.isfinite(a) & (a > 0)):
            raise ValueError("Bounds must be positive and finite")
        return a

    if detail and (x.shape[1] != WIDTH or not np.isfinite(x).all()):
        raise ValueError(
            "Detail requires finite measured bend and orientation channels"
        )
    radius = limits(position)
    rotation = np.deg2rad(limits(angle))
    grid = _grid(x, decimals)
    q = grid.astype(float)
    q[:, :3] /= 100
    q[:, 3:9] = np.deg2rad(q[:, 3:9])
    q[:, 9:] /= 100
    values = x[:, :CORE].astype(float)
    target = positions(values)

    def score(y):
        tip = np.linalg.norm(positions(y) - target, axis=2).max(1)
        root = np.linalg.norm(y[:, :3] - values[:, :3], axis=1)
        torso = np.abs(y[:, 3:9] - values[:, 3:9]).max(1)
        return np.maximum(np.maximum(root, tip) / radius, torso / rotation)

    t = np.arange(n)
    keys = np.unique(np.array([0, n - 1, *tags], dtype=np.int64))
    while True:
        error = score(interpolate(keys, q[keys], t).astype(np.float32))
        if error.max() <= 1:
            shared = q[keys].astype(np.float32)
            if detail:
                aux = np.round(x[keys, CORE:].astype(float), 3)
                shared = np.column_stack([shared, aux.astype(np.float32)])
            program = Program(n, keys, shared, events=sorted({int(t) for t in tags}))
            error = score(program.execute())
            if error.max() <= 1:
                if not as_rows:
                    return program
                rows = _emit(grid, keys)
                if detail:
                    # Parallel detail channels use the existing independent-track
                    # convention (absolute frames, metres and rotation columns).
                    pieces = np.split(aux, [3, 6, 9, 12, 18, 24, 30, 36], axis=1)
                    rows["detail"] = {
                        name: [
                            [int(t), *v]
                            for t, v in zip(keys, values.tolist(), strict=True)
                        ]
                        for name, values in zip(
                            (*BEND_TRACKS, *ROTATIONS), pieces, strict=True
                        )
                    }
                error = score(Program.author(decode(rows)).execute())
                if error.max() <= 1:
                    return rows
        if error[keys].max() > 1:
            j = int(keys[np.argmax(error[keys])])
            raise ValueError(f"Frame {j} needs a finer grid or a wider bound")
        # Add at most one violated maximum per span. Long intervals are
        # subdivided for parallel progress even on long cyclic takes.
        blocks = np.union1d(keys, np.arange(0, n, 128))
        span = np.searchsorted(blocks, t, side="right") - 1
        peak = np.maximum.reduceat(error, blocks)
        indices = np.flatnonzero((error > 1) & (error == peak[span]))
        _, first = np.unique(span[indices], return_index=True)
        keys = np.union1d(keys, indices[first])
