"""An optional clock for an untimed, independently authored performance.

Estimate only total duration. All temporal positions remain inside the
program. Mandatory timestamps and interactions require an explicit edit.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from itertools import islice

import numpy as np

from .kinematics import FPS, norm
from .program import Program, positions


def integer_clock(ticks, frames, gaps=None):
    """Least-squares uniform tempo on a strictly increasing integer clock.

    Shift by knot index to reduce strict ordering to isotonic regression.
    The first and last frames are pinned. Rounding pooled levels is an
    integer optimum, since nearest-integer rounding is monotone.
    """
    ticks = np.asarray(ticks)
    if (
        ticks.ndim != 1
        or len(ticks) < 2
        or ticks[0] != 0
        or not np.issubdtype(ticks.dtype, np.integer)
        or not (ticks[1:] > ticks[:-1]).all()
        or not isinstance(frames, (int, np.integer))
        or frames < len(ticks)
    ):
        raise ValueError("Need enough target frames for all distinct instants")
    if gaps is None:
        gaps = np.ones(len(ticks) - 1, dtype=int)
    else:
        gaps = np.asarray(gaps)
        if (
            gaps.shape != (len(ticks) - 1,)
            or not np.issubdtype(gaps.dtype, np.integer)
            or gaps.min() < 1
            or gaps.sum() >= frames
        ):
            raise ValueError("Infeasible minimum spacing")
    shift = np.r_[0, np.cumsum(gaps, dtype=np.int64)]
    desired = ticks.astype(float) * ((frames - 1) / ticks[-1]) - shift
    blocks = []
    for h in desired[1:-1]:
        blocks.append((h, 1))
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            b, k = blocks.pop()
            a, j = blocks.pop()
            blocks.append(((a * j + b * k) / (j + k), j + k))
    levels = np.array([a for a, j in blocks for _ in range(j)])
    levels = np.clip(np.rint(levels), 0, frames - 1 - shift[-1]).astype(int)
    return np.r_[0, levels + shift[1:-1], frames - 1]


def instants(program):
    t = set(program.events) | set(program.times.tolist())
    for rows in program.arcs.values():
        t.update(row[0] for row in rows)
    for values in program.tracks.values():
        t.update(int(key[0]) for key in values)
    return np.array(sorted(t), dtype=int)


def rates(program, render=None):
    c = program.execute() if render is None else render(program)
    targets = positions(c)
    delta = norm(np.diff(c[:, :3], axis=0))
    spin = norm(np.diff(c[:, 3:9], axis=0))
    speed = norm(np.diff(targets, axis=0))
    demand = FPS * np.column_stack(
        [delta, spin, speed[:, :2].max(1), speed[:, 2:].max(1)]
    )
    return demand


def spacings(demand, ticks, limits):
    limits = np.asarray(limits, dtype=float)
    if limits.shape != (4,) or not np.isfinite(limits).all() or limits.min() <= 0:
        raise ValueError("Supply four positive finite clock rates")
    budget = np.max(demand / limits, axis=1).clip(0.5, 1.0)
    return np.ceil(np.add.reduceat(budget, ticks[:-1])).astype(int)


def pace(program: Program, frames, *, limits=None, render=None):
    """Retime a free program while preserving every key, event and coincidence."""
    if not isinstance(frames, (int, np.integer)) or frames < 2 or program.frames < 2:
        raise ValueError("Need at least two frames on both clocks")
    if program.bindings:
        raise ValueError("Bound programs require explicit editing of the scene clock")
    if frames == program.frames:
        return program
    t = instants(program)
    gaps = None
    if limits is not None:
        speed = rates(program, render)
        gaps = spacings(speed, t, limits)
        frames = max(int(gaps.sum() + 1), frames)
    result = map_clock(program, t, frames, gaps)
    if limits is not None:
        # Interpolation between nearby knots can be faster than its chord.
        # Try slower clocks, then keep the source if no candidate is safe.
        bound = np.maximum(limits, speed.max(axis=0))
        for _ in range(6):
            ratio = float(np.max(rates(result, render).max(axis=0) / bound))
            if ratio <= 1 + 1e-5:
                return result
            if frames >= program.frames:
                break
            frames = min(
                program.frames, frames + max(1, round((ratio - 1) * frames * 0.54))
            )
            result = map_clock(program, t, frames, gaps)
        return program
    return result


def prior(frames, neighbors, strength=0.6, cap=1.75):
    """Use a soft geometric mean of nearby training caption durations.

    Supply descending text similarities and frame counts for different
    training assets. The writer keeps control when no neighbors are known.
    """
    if (
        not isinstance(frames, (int, np.integer))
        or frames < 2
        or not 0 <= strength <= 1
        or not np.isfinite(cap)
        or cap < 1
    ):
        raise ValueError("Invalid source clock or range")
    data = np.array(list(islice(neighbors, 32)), float)
    if not len(data):
        return frames
    if (
        data.ndim != 2
        or data.shape[1] != 2
        or not np.isfinite(data).all()
        or (data[:, 1] <= 0).any()
        or (np.diff(data[:, 0]) > 0).any()
    ):
        raise ValueError("Provide descending (similarity, frames) pairs")
    if data[0, 0] <= 0 or len(data) < 4:
        return frames
    scale = max(0.03, data[0, 0] - data[-1, 0])
    sim, n = data[:16].T
    weights = np.exp(2 * (sim - sim[0]) / scale)
    delta = np.average(np.log(n / frames), weights=weights)
    return max(
        2, round(frames * np.exp(np.clip(delta * strength, -np.log(cap), np.log(cap))))
    )


def map_clock(program, t, frames, gaps):
    return apply_clock(program, t, integer_clock(t, frames, gaps))


def apply_clock(program, t, new):
    """Move every channel and event to the new, common integer clock."""
    t, new = np.asarray(t), np.asarray(new)
    if (
        not np.array_equal(t, instants(program))
        or t.shape != new.shape
        or not len(t)
        or not np.issubdtype(new.dtype, np.integer)
        or new[0] != 0
        or np.any(new[1:] <= new[:-1])
        or program.bindings
    ):
        raise ValueError("Expected matching unbound clocks")
    frames = int(new[-1]) + 1
    mapping = {int(a): int(b) for a, b in zip(t, new, strict=True)}
    tracks = {
        k: [[mapping[row[0]], *row[1:]] for row in path]
        for k, path in program.tracks.items()
    }
    from .arcs import clock

    result = replace(
        program,
        arcs=clock(program.arcs, mapping.__getitem__),
        frames=int(frames),
        times=np.array([mapping[i] for i in program.times]),
        events=[mapping[i] for i in program.events],
        tracks=tracks,
    )
    if tracks:
        # Independent tracks take precedence over the integer-key cache.
        result.values = result.render_tracks(result.times)
    return result


LIMITS = (4.0, 12.0, 10.0, 9.0)


def responsive(
    program, neighbors, *, strength=0.60, cap=1.75, limits=LIMITS, render=None
):
    """Apply timing to a free draft. The caller elects to use the free clock."""
    frames = prior(program.frames, neighbors, strength, cap)
    return pace(
        program, max(frames, len(instants(program))), limits=limits, render=render
    )


@dataclass(frozen=True)
class CaptionClock:
    """Optional macro tempo for a writer whose caption supplies no duration.

    lookup(caption) returns up to 32 (similarity, frames) pairs ordered by
    text similarity. Identify the training split, index and search policy in
    source. Do not enable on captions containing absolute timing directions.
    """

    source: str
    lookup: Callable[[str], Iterable[tuple[float, int]]]
    strength: float = 0.6
    cap: float = 1.75
    limits: tuple[float, float, float, float] = LIMITS

    def __post_init__(self):
        if not self.source.strip() or not callable(self.lookup):
            raise ValueError("Supply the provenance and query function of the clock")
        prior(2, (), self.strength, self.cap)
        if (
            len(self.limits) != 4
            or not np.isfinite(self.limits).all()
            or min(self.limits) <= 0
        ):
            raise ValueError("Invalid speed limits")

    def identity(self):
        return {
            "source": self.source,
            "strength": self.strength,
            "cap": self.cap,
            "limits": self.limits,
            "version": 1,
        }

    def author(self, data, caption, *, render=None):
        """Retime only unbound independent writer JSON, before contact compilation."""
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError("Missing caption for tempo lookup")
        if (
            data.get("objects")
            or data.get("scene")
            or data.get("bindings")
            or data.get("events")
            or data.get("fingers")
        ):
            return data
        p = Program.author(data)
        if p.frames < 2:
            return data
        adjusted = responsive(
            p,
            self.lookup(caption),
            strength=self.strength,
            cap=self.cap,
            limits=self.limits,
            render=render,
        )
        if adjusted.frames == p.frames:
            return data
        clock = dict(
            zip(instants(p).tolist(), instants(adjusted).tolist(), strict=True)
        )

        def keys(x):
            return [[clock[t], *v] for t, *v in x]

        result = dict(data, frames=adjusted.frames)
        for k in ("root", "body", "tilt"):
            if data.get(k):
                result[k] = keys(data[k])
        for k in ("arms", "feet"):
            result[k] = [keys(x) for x in data[k]]
        for k in ("poles", "detail"):
            if data.get(k):
                result[k] = {j: keys(x) for j, x in data[k].items()}
        if "poses" in data:
            result["poses"] = [clock[t] for t in data["poses"]]
        if "focus" in data:
            result["focus"] = clock[data["focus"]]
        if "phases" in data:
            result["phases"] = keys(data["phases"])
        if "relations" in data:
            result["relations"] = [
                [j, clock[a], clock[b]] for j, a, b in data["relations"]
            ]
        return result


def support_clock(original, adjusted):
    """Carry confirmed floor contacts through a time-only author edit.

    Apply before executing either clock. Never detect a contact a second
    time. The old palm position, side and orientation belong to the old
    geometric path, even if different samples would change a median.
    """
    from .program import sample_track

    if adjusted.bindings or any(
        b.get("palm_support") not in {"plant", "slide"} for b in original.bindings
    ):
        raise ValueError("This clock only carries inferred palm supports")
    if not original.bindings:
        return adjusted
    before, after = instants(original), instants(adjusted)
    if len(before) != len(after) or original.tracks.keys() != adjusted.tracks.keys():
        raise ValueError("Expected a time-only edit")
    for name, keys in original.tracks.items():
        a, b = np.asarray(keys), np.asarray(adjusted.tracks[name])
        if not np.array_equal(a[:, 1:], b[:, 1:]) or not np.array_equal(
            np.searchsorted(before, a[:, 0]), np.searchsorted(after, b[:, 0])
        ):
            raise ValueError("Expected matching track values and coincidences")
    lookup = dict(zip(before.tolist(), range(len(before)), strict=True))
    if [lookup[i] for i in original.events] != np.searchsorted(
        after, adjusted.events
    ).tolist():
        raise ValueError("Expected matching event identities")

    # Detection requires at least three samples. If the support bounds have
    # no other instant between them, reserve a two-frame advance explicitly.
    gaps = np.ones(len(before) - 1, dtype=int)
    for b in original.bindings:
        a, h = lookup[b["start"]], lookup[b["end"]]
        if h <= a or b["end"] - b["start"] < 2:
            raise ValueError("Expected a three-frame support")
        if h == a + 1:
            gaps[a] = 2
    if np.any(np.diff(after) < gaps):
        target = max(int(gaps.sum()) + 1, adjusted.frames)
        adjusted = map_clock(adjusted, after, target, gaps)
        after = instants(adjusted)
    links = []
    for b in original.bindings:
        a, h = (int(after[lookup[b[k]]]) for k in ("start", "end"))
        # bind_palms stores a constant orientation for both contact types.
        if len(b["orientation"]) != 1:
            raise ValueError("An oriented scene binding requires a scene edit")
        updated = dict(b, start=a, end=h, orientation=[[a, *b["orientation"][0][1:]]])
        if b["palm_support"] == "plant":
            if len(b["track"]) != 1:
                raise ValueError("Expected one stationary hand target")
            updated["track"] = [[a, *b["track"][0][1:]]]
        else:
            frames = np.arange(a, h + 1)
            elapsed = np.interp(frames, after, before)
            path = sample_track(b["track"], elapsed)
            updated["track"] = np.column_stack((frames, path)).tolist()
        links.append(updated)
    return replace(adjusted, bindings=links)
