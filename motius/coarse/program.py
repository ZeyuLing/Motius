"""Executable key tracks shared by caption authors and motion inversion.

The compact stream has 21 scalars per knot. Optional bend points and facing
axes can be written on the same timeline. No action vocabulary or rig is
needed to execute the program. Explicit bindings live in task space.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.interpolate import PchipInterpolator

from .kinematics import (
    BENDS,
    FACING,
    FPS,
    TIPS,
    angles,
    fk,
    heading,
    six,
    tr,
    trunk,
    vec,
)

CORE, WIDTH, CONDITION = 21, 63, 83
EFFECTORS = ("Lhand", "Rhand", "Lfoot", "Rfoot")
CORE_TRACKS = ("root", "body", "tilt", *EFFECTORS)
BEND_TRACKS = ("Lelbow", "Relbow", "Lknee", "Rknee")
POLES = ("Lpole", "Rpole")
ROTATIONS = ("head", *EFFECTORS)
WORLD_TRACKS = ("root", "Lfoot", "Rfoot")
SLICES = {
    name: slice(i * 3, i * 3 + 3) for i, name in enumerate((*CORE_TRACKS, *BEND_TRACKS))
}
SLICES.update(
    {name + "Axis": slice(33 + i * 6, 39 + i * 6) for i, name in enumerate(ROTATIONS)}
)
# Pole tracks give a direction to the elbow solver. They are never fed
# through the metric position channels used by reconstructed elbow keys.
TRACK_WIDTH = {k: sl.stop - sl.start for k, sl in SLICES.items()}
TRACK_WIDTH.update(dict.fromkeys(POLES, 3))
# [root xyz, yaw, chest pitch, twist, pelvis pitch, chest lean, pelvis lean,
#  wrists(2,xyz) yaw-local, ankles(2,xyz) world, bends(4,xyz), axes(5,6d)]
WEIGHTS = np.array([1.0, 1.5, 1.0, 0.35, 0.35, 0.25, 0.2, 0.3, 0.2] + [1.0] * 12)


def interpolate(frames, values, t):
    frames, values = np.asarray(frames), np.asarray(values)
    if (
        frames.ndim != 1
        or len(frames) != len(values)
        or len(frames) == 0
        or not np.all(np.diff(frames) > 0)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid key times or values")
    if len(frames) == 1:
        return np.broadcast_to(values[0], (len(t), *values.shape[1:])).copy()
    return PchipInterpolator(frames, values, axis=0)(np.clip(t, frames[0], frames[-1]))


def sample_track(track, t, dims=3, chart=0.0):
    keys = np.asarray(track, dtype=np.float64)
    if keys.ndim != 2 or keys.shape[1] != dims + 1 or not np.isfinite(keys).all():
        raise ValueError("Invalid track")
    if chart:
        if dims != 3:
            raise ValueError("A rotated chart requires XYZ points")
        r = heading(float(chart))
        return vec(r, interpolate(keys[:, 0], vec(tr(r), keys[:, 1:]), t))
    return interpolate(keys[:, 0], keys[:, 1:], t)


def observed(world, root, offsets):
    """Extract control coordinates from world body rotations in BODY order."""
    x = fk(world, offsets, root)
    yaw, tilt, roll = angles(world[:, 0])
    cy, pitch, lean = angles(world[:, 4])
    twist = np.unwrap(cy - yaw)
    twist -= np.rint(np.median(twist) / (2 * np.pi)) * 2 * np.pi
    inv = tr(heading(yaw))[:, None]
    local = vec(inv, x - root[:, None])
    n = len(x)
    return np.column_stack(
        (
            root,
            yaw,
            pitch,
            twist,
            tilt,
            lean,
            roll,
            local[:, TIPS[:2]].reshape(n, 6),
            x[:, TIPS[2:]].reshape(n, 6),
            local[:, BENDS].reshape(n, 12),
            six(inv @ world[:, FACING]).reshape(n, 30),
        )
    ).astype(np.float32)


def select_knots(values, stride=6, mandatory=(), tolerance=None):
    """Nested error refinement, independent of action name and of frame rate metadata."""
    n = len(values)
    if n < 1 or stride < 1:
        raise ValueError("No frames or invalid stride")
    if n < 3:
        return np.arange(n)
    anchors = np.unique(np.asarray([0, n - 1, *mandatory], np.int64))
    if anchors[0] != 0 or anchors[-1] != n - 1:
        raise ValueError("Event outside timeline")
    budget = min(n, max(len(anchors), 2 + int(np.ceil((n - 1) / stride))))
    if tolerance is not None:
        if tolerance <= 0:
            raise ValueError("Invalid tolerance")
        budget = min(n, max(len(anchors), 2 + int(np.ceil(2.5 * (n - 1) / stride))))
    # Start with a regular backbone. Subdivide high-residual spans, not just
    # those with high travel speed (constant-speed motion needs few knots).
    initial = max(0, min(budget // 2, budget - len(anchors)))
    if tolerance is not None:
        initial = min(initial, int((n - 1) / (2 * stride)))
    keys = np.union1d(anchors, np.linspace(0, n - 1, initial + 2, dtype=np.int64)[1:-1])
    x = values[:, :CORE] * WEIGHTS
    t = np.arange(n)
    while len(keys) < budget:
        seg = np.minimum(np.searchsorted(keys, t, side="right") - 1, len(keys) - 2)
        a, b = keys[seg], keys[seg + 1]
        u = ((t - a) / (b - a))[:, None]
        residual = np.abs(x - x[a] - u * (x[b] - x[a]))
        error = residual.max(1) + 0.0002 * np.minimum(t - a, b - t)
        if tolerance is not None:
            error -= tolerance
        error[keys] = -1
        maximum = np.maximum.reduceat(error, keys[:-1])
        candidates = t[(error == maximum[seg]) & (error >= 0)]
        _, first = np.unique(seg[candidates], return_index=True)
        candidates = candidates[first]
        take = min(len(candidates), budget - len(keys))
        chosen = candidates[np.argsort(-error[candidates], kind="stable")[:take]]
        if not take:
            break
        keys = np.sort(np.r_[keys, chosen])
    return keys


def velocity(x):
    delta = np.empty_like(x)
    if len(x) < 2:
        return np.zeros_like(x)
    delta[1:-1] = 0.5 * (x[2:] - x[:-2])
    delta[0], delta[-1] = x[1] - x[0], x[-1] - x[-2]
    return delta * FPS


def positions(curves):
    n = len(curves)
    hands = curves[:, 9:15].reshape(n, 2, 3)
    feet = curves[:, 15:21].reshape(n, 2, 3)
    return np.concatenate(
        (curves[:, None, :3] + vec(heading(curves[:, 3])[:, None], hands), feet), axis=1
    )


def condition(curves):
    """The only network condition. Invariant to horizontal translations and turns."""
    n = len(curves)
    root = curves[:, :3]
    yaw, pitch, twist, tilt, lean, roll = curves[:, 3:9].T
    inv = tr(heading(yaw))
    tips = positions(curves)
    local = vec(inv[:, None], tips - root[:, None])
    tip_vel = vec(inv[:, None], velocity(tips))
    result = np.column_stack(
        (
            root[:, 1],
            vec(inv, velocity(root)),
            velocity(yaw),
            six(trunk(np.zeros_like(yaw), tilt, roll)),
            six(trunk(twist, pitch, lean)),
            local.reshape(n, 12),
            tip_vel.reshape(n, 12),
            curves[:, CORE:],
        )
    )
    if result.shape != (n, CONDITION) or not np.isfinite(result).all():
        raise ValueError("Invalid condition")
    return result.astype(np.float32)


@dataclass
class Program:
    frames: int
    times: np.ndarray
    values: np.ndarray
    bindings: list[dict] = field(default_factory=list)
    events: list[int] = field(default_factory=list)
    chart: float = 0.0
    tracks: dict = field(default_factory=dict)
    arcs: dict = field(default_factory=dict)

    def __post_init__(self):
        self.chart = float(self.chart)
        if not np.isfinite(self.chart):
            raise ValueError("Invalid interpolation coordinates")
        self.times = np.asarray(self.times)
        self.values = np.asarray(self.values, np.float32)
        if (
            not isinstance(self.frames, (int, np.integer))
            or self.frames < 1
            or self.times.ndim != 1
            or len(self.times) < 1
            or self.times[0] != 0
            or not np.issubdtype(self.times.dtype, np.integer)
            or self.times[-1] != self.frames - 1
            or not (np.diff(self.times) > 0).all()
            or self.values.shape
            not in ((len(self.times), WIDTH), (len(self.times), CORE))
            or not np.isfinite(self.values).all()
        ):
            raise ValueError("Invalid motion program")
        for t in self.events:
            if not isinstance(t, (int, np.integer)) or not 0 <= t < self.frames:
                raise ValueError("Invalid event frame")
        for j, track in self.tracks.items():
            if j not in TRACK_WIDTH or (
                j in SLICES and SLICES[j].stop > self.values.shape[1]
            ):
                raise ValueError(f"Unknown or unavailable independent track {j}")
            sample_track(track, np.array([0]), TRACK_WIDTH[j])
            time = np.asarray(track)[:, 0]
            if time[0] < 0 or time[-1] >= self.frames or np.any(time != np.rint(time)):
                raise ValueError("Track times must be frame indices on this program")
        if self.arcs or type(self.arcs) is not dict:
            from .arcs import validate

            validate(self.arcs, self.frames)
        intervals = {j: [] for j in EFFECTORS}
        for b in self.bindings:
            if (
                b["joint"] not in EFFECTORS
                or b.get("space", "world") not in ("world", "actor")
                or not isinstance(b["start"], int)
                or not isinstance(b["end"], int)
                or not 0 <= b["start"] <= b["end"] < self.frames
            ):
                raise ValueError("Invalid binding interval or joint")
            spans = intervals[b["joint"]]
            if any(a <= b["end"] and z >= b["start"] for a, z in spans):
                raise ValueError("Overlapping bindings on one effector")
            spans.append((b["start"], b["end"]))
            sample_track(b["track"], np.array([b["start"]]))
            if "point" in b or "carrier" in b:
                from .interaction import orientation

                p = np.asarray(b.get("point"), float)
                if p.shape != (3,) or not np.isfinite(p).all() or "carrier" not in b:
                    raise ValueError(
                        "Socket needs a finite prop-space point and carrier rotation"
                    )
                orientation(b["carrier"], [b["start"]])
            if "toe_support" in b and (
                b["toe_support"] != "roll"
                or b["joint"] not in EFFECTORS[2:]
                or b.get("space", "world") != "world"
                or "orientation" not in b
                or "marker" not in b
                or "carrier" in b
                or "point" in b
            ):
                raise ValueError("A toe support needs an oriented world foot socket")
            if "palm_support" in b and (
                b["palm_support"] not in ("plant", "slide")
                or b["joint"] not in EFFECTORS[:2]
                or b.get("space", "world") != "world"
                or "orientation" not in b
                or "marker" not in b
            ):
                raise ValueError("A palm support needs a world hand socket")
            if "cylinder_radius" in b:
                radius = float(b["cylinder_radius"])
                if (
                    b["joint"] not in EFFECTORS[:2]
                    or "orientation" not in b
                    or not np.isfinite(radius)
                    or radius <= 0
                ):
                    raise ValueError(
                        "Cylinder needs an oriented hand and a positive radius"
                    )
            if "orientation" in b or "marker" in b:
                from .interaction import marker, orientation

                offset = marker(b)
                if "toe_support" in b and (
                    not np.any(offset)
                    or not np.allclose(
                        np.asarray(b["track"], float)[:, 1:],
                        np.asarray(b["track"], float)[0, 1:],
                        atol=1.0e-6,
                        rtol=0.0,
                    )
                ):
                    raise ValueError(
                        "Toe pivot needs a stationary site and a toe offset"
                    )
                if "orientation" in b:
                    orientation(b["orientation"], [b["start"]])

        if any("box" in b for b in self.bindings):
            from .surface import geometry

            geometry(self)

    @classmethod
    def fit(
        cls,
        curves,
        stride=6,
        events=(),
        bindings=(),
        detail=True,
        quantize=True,
        tolerance=None,
    ):
        k = select_knots(curves, stride, events, tolerance)
        if tolerance is not None:
            # A single missed extremum can invert a strike. Measure actual
            # world-space interpolation after yaw composition and protect it.
            target = positions(curves)
            while len(k) < len(curves):
                est = interpolate(k, curves[k, :CORE], np.arange(len(curves)))
                dist = np.linalg.norm(positions(est) - target, axis=-1).max(1)
                missed = np.flatnonzero(dist > tolerance * 2.5)
                if not len(missed):
                    break
                # Protect one peak per disconnected excursion. Adding a key
                # changes adjacent PCHIP tangents, so test the final curve again.
                spans = np.split(missed, np.flatnonzero(np.diff(missed) > 1) + 1)
                extra = [a[np.argmax(dist[a])] for a in spans]
                new = np.union1d(k, extra)
                if len(new) == len(k):
                    break
                k = new
        v = curves[k, : WIDTH if detail else CORE].copy()
        if quantize:
            v[:, :3] = np.round(v[:, :3], 3)
            v[:, 3:9] = np.radians(np.round(np.degrees(v[:, 3:9]), 1))
            v[:, 9:] = np.round(v[:, 9:], 3)
        return cls(len(curves), k, v, list(bindings), list(events))

    @classmethod
    def independent(
        cls, frames, tracks, *, events=(), bindings=(), chart=0.0, arcs=None
    ):
        """Use the author's exact key times and tangents independently per channel.

        Only events and endpoints share a clock. The shared values are a cache
        for editors. Execution reads the original sparse keys at every sample.
        """
        if not set(CORE_TRACKS).issubset(tracks) or not set(tracks).issubset(
            TRACK_WIDTH
        ):
            raise ValueError("Expected root, body, tilt, both hands and both feet")
        width = WIDTH if set(tracks).difference(CORE_TRACKS, POLES) else CORE
        times = np.unique([0, frames - 1, *events])
        p = cls(
            frames,
            times,
            np.zeros((len(times), width), np.float32),
            list(bindings),
            sorted(set(events)),
            chart,
            dict(tracks),
            {} if arcs is None else arcs,
        )
        p.values = p.render_tracks(times)
        return p

    def dense(self):
        """Evaluate unbound keys once before applying a nonlinear frame transform."""
        if not self.tracks:
            return self
        time = np.arange(self.frames)
        return replace(
            self,
            times=time,
            values=self.render_tracks(time),
            tracks={k: v for k, v in self.tracks.items() if k in POLES},
        )

    @classmethod
    def from_dict(cls, d):
        if d.get("fps", FPS) != FPS:
            raise ValueError("Resample at 30 Hz before compiling")
        if d.get("format") == "tracks-v1":
            if "values" in d or "times" in d:
                raise ValueError("Ambiguous program format")
            return cls.independent(
                d["frames"],
                d["tracks"],
                events=d.get("events", []),
                bindings=d.get("bindings", []),
                chart=d.get("chart", 0.0),
                arcs=d.get("arcs", {}),
            )
        return cls(
            d["frames"],
            d["times"],
            d["values"],
            d.get("bindings", []),
            d.get("events", []),
            d.get("chart", 0.0),
            d.get("tracks", {}),
            d.get("arcs", {}),
        )

    def to_dict(self):
        if set(CORE_TRACKS).issubset(self.tracks) and all(
            k in self.tracks or not self.values[:, sl].any() for k, sl in SLICES.items()
        ):
            return {
                "format": "tracks-v1",
                **({"arcs": self.arcs} if self.arcs else {}),
                "fps": FPS,
                "frames": int(self.frames),
                "chart": self.chart,
                "events": [int(t) for t in self.events],
                "bindings": self.bindings,
                "tracks": {k: np.asarray(v).tolist() for k, v in self.tracks.items()},
            }
        return {
            "fps": FPS,
            "frames": int(self.frames),
            "times": self.times.tolist(),
            **({"arcs": self.arcs} if self.arcs else {}),
            "values": self.values.astype(float).round(7).tolist(),
            "bindings": self.bindings,
            "events": [int(t) for t in self.events],
            "chart": self.chart,
            **(
                {"tracks": {k: np.asarray(v).tolist() for k, v in self.tracks.items()}}
                if self.tracks
                else {}
            ),
        }

    @classmethod
    def author(cls, source, stride=None):
        """Compile independent, editable tracks written in metres and degrees.

        A named relation alone is not a hard constraint. A binding has to
        specify a point or curve. Scene animation can supply that curve.
        """
        n = source["frames"]
        if not isinstance(n, int) or n < 1 or source.get("fps", FPS) != FPS:
            raise ValueError("Expected positive frames at 30 Hz")
        hands, feet = source["arms"], source["feet"]
        if len(hands) != 2 or len(feet) != 2:
            raise ValueError("Expected both hand and both foot tracks")
        tracks = {
            "root": source["root"],
            "body": source["body"],
            "tilt": source.get("tilt", [[0, 0, 0, 0]]),
            **dict(zip(EFFECTORS, (*hands, *feet), strict=True)),
        }
        for key in ("body", "tilt"):
            a = np.asarray(tracks[key], float)
            sample_track(a, [0])
            tracks[key] = np.column_stack((a[:, 0], np.deg2rad(a[:, 1:]))).tolist()
        # A pole suggests the side of the reach line on which to place the
        # elbow. Only a detail key supplies an actual elbow position.
        for name, pole in (source.get("poles") or {}).items():
            if name not in ("L", "R"):
                raise ValueError("Unknown pole side")
            tracks[name + "pole"] = pole
        for name, keys in (source.get("detail") or {}).items():
            if name not in (*BEND_TRACKS, *ROTATIONS):
                raise ValueError("Unknown detail track")
            if name in BEND_TRACKS[:2]:
                tracks.pop(name[0] + "pole", None)
            tracks[name if name in BEND_TRACKS else name + "Axis"] = keys
        events = set(source.get("poses", [])) | set(source.get("events", []))
        for frame, _ in source.get("phases", []):
            events.add(frame)
        if "focus" in source:
            events.add(source["focus"])
        for _, start, end in source.get("relations", []):
            events.update([start, end])
        for b in source.get("bindings", []):
            events.update([b["start"], b["end"]])
        program = cls.independent(
            n, tracks, events=sorted(events), bindings=source.get("bindings", [])
        )
        if stride is not None:
            program = cls.fit(
                program.render_tracks(np.arange(n)),
                stride,
                sorted(events),
                program.bindings,
                program.values.shape[1] == WIDTH,
                tolerance=0.025,
            )
            program = replace(
                program, tracks={k: v for k, v in tracks.items() if k in POLES}
            )
        objects = source.get("objects")
        scene_data = source.get("scene")
        if scene_data:
            if (
                objects
                or not isinstance(scene_data, dict)
                or "objects" not in scene_data
            ):
                raise ValueError(
                    "Provide one scene with an objects list of rigid tracks"
                )
            objects = scene_data["objects"]
        if objects:
            from .interaction import scene

            program = scene(program, objects)
        if "arcs" in source:
            program = replace(program, arcs=source["arcs"])
        return program

    @property
    def key_count(self):
        """Independent plus shared keys, excluding derived caches and object paths."""
        shared = 0 if set(CORE_TRACKS).issubset(self.tracks) else len(self.times)
        return (
            shared
            + sum(map(len, self.tracks.values()))
            + sum(map(len, self.arcs.values()))
        )

    def render_tracks(self, t):
        """Interpolate in the original author axes even after rigid placement.

        Component-wise shape-preserving tangents depend on the axes. Merely
        rotating the knots can otherwise change speeds and contact paths.
        """
        out = self._base_tracks(t)
        for name, track in self.tracks.items():
            if name in POLES:
                continue
            sl = SLICES[name]
            out[:, sl] = sample_track(
                track,
                t,
                sl.stop - sl.start,
                chart=self.chart if name in WORLD_TRACKS else 0.0,
            )
        return out

    def _base_tracks(self, t):
        if not self.chart:
            return interpolate(self.times, self.values, t).astype(np.float32)
        r = heading(self.chart)
        a = self.values.astype(float)
        for i in (0, 15, 18):
            a[:, i : i + 3] = vec(tr(r), a[:, i : i + 3])
        out = interpolate(self.times, a, t)
        for i in (0, 15, 18):
            out[:, i : i + 3] = vec(r, out[:, i : i + 3])
        return out.astype(np.float32)

    def execute(self):
        t = np.arange(self.frames)
        v = self.render_tracks(t)
        if v.shape[1] == CORE:
            v = np.pad(v, ((0, 0), (0, WIDTH - CORE)))
        for i in range(5):
            a = 33 + i * 6
            for j in (a, a + 3):
                part = v[:, j : j + 3]
                part /= np.maximum(1e-6, np.linalg.norm(part, axis=-1, keepdims=True))
        seen = np.zeros((self.frames, 4), bool)
        for bind in self.bindings:
            span = slice(bind["start"], bind["end"] + 1)
            j = EFFECTORS.index(bind["joint"])
            if seen[span, j].any():
                raise ValueError("Overlapping bindings on one effector")
            seen[span, j] = True
            from .interaction import execute

            x = execute(bind, t[span], v[span, 3], v[span], j, self.chart)
            actor = bind.get("space", "world") == "actor"
            if j < 2 and not actor:
                x = vec(tr(heading(v[span, 3])), x - v[span, :3])
            if j >= 2 and actor:
                x = vec(heading(v[span, 3]), x) + v[span, :3]
            v[span, 9 + 3 * j : 12 + 3 * j] = x
        return v
