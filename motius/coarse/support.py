"""Optional stance correction for noisy proposals with world-space ankles."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .adapt import constraints, fair
from .kinematics import FPS, norm
from .program import Program, velocity
from .project import runs


def stance_spans(points, root, other, free, *, height=0.073, distance=0.095, minimum=4):
    """Find stationary support only at low, locally slow parts of a step.

    A fast-moving root can coexist with a planted foot. Penalize displacement
    and drift over an entire candidate span as well as single-frame speed.
    """
    p = np.asarray(points, float)
    if len(p) < minimum:
        return []
    v = norm(velocity(gaussian_filter1d(p, 0.8, axis=0, mode="nearest")))
    rv = norm(velocity(root))
    ov = norm(velocity(other))
    low = np.clip((0.168 - p[:, 1]) / 0.055, 0, 1)
    rate = (0.53 + 0.21 * rv + 0.12 * ov).clip(0.5, 1.55)
    score = (1.25 * low - 0.25) - (v / rate) ** 2
    # Do not pin a glide by the whole character or split a slide into a
    # ladder of artificial contacts.
    mask = free & (score > 0.0)
    spans = []
    for i, j in runs(mask):
        if j - i < minimum:
            continue
        a, b = i, j
        while b - a >= minimum:
            anchor = np.median(p[a:b], axis=0)
            anchor[1] = height
            residual = norm(p[a:b] - anchor)
            if residual.max() <= distance:
                stationary = norm(p[a] - p[b - 1]) * FPS / (b - a - 1)
                if (
                    stationary < 0.37
                    or stationary < 0.38 * rv[a:b].mean()
                    or np.mean(ov[a:b]) > 1.1
                ):
                    spans.append((a, b, anchor))
                break
            if residual[0] > residual[-1]:
                a += 1
            else:
                b -= 1
    return spans


def settle(
    program: Program, *, height=0.073, distance=0.095, minimum=4, stiffness=12.0
):
    """Stabilize low-speed unscripted ankles, retaining the original timeline.

    Run explicitly on free text proposals. Prescribed bindings and scheduled
    poses take precedence. Never use this to reinterpret an authored slide.
    """
    if height <= 0 or distance <= 0 or minimum < 2 or stiffness < 0:
        raise ValueError("Invalid stance options")
    if program.frames < minimum:
        return program
    raw = replace(program, bindings=[]).execute()
    world, relative = constraints(program)
    out = raw.copy()
    knots = set(map(int, program.times))
    tracks = program.tracks.copy()
    for j in range(2):
        name = ("Lfoot", "Rfoot")[j]
        anchors = set()
        sl = slice(15 + 3 * j, 18 + 3 * j)
        v = raw[:, sl]
        protected = world[:, 2 + j] | relative[:, 2 + j]
        protected[list(program.events)] = True
        spans = stance_spans(
            v,
            raw[:, :3],
            raw[:, slice(18 - 3 * j, 21 - 3 * j)],
            ~protected,
            height=height,
            distance=distance,
            minimum=minimum,
        )
        if not spans:
            continue
        target = v.copy()
        fixed = protected.copy()
        for a, b, z in spans:
            fixed[a:b] = True
            target[a:b] = z
            anchors.update((a, b - 1))
        # Keep an existing foot swing. Remove only the drift into and out of
        # the stance interval. No extra neural contact channel is introduced.
        out[:, sl] = fair(v, target, fixed, stiffness)
        low = np.minimum(v[:, 1], height)
        out[:, sl.start + 1] = np.maximum(out[:, sl.start + 1], low)
        out[fixed, sl] = target[fixed]
        existing = {int(r[0]) for r in tracks[name]} if name in tracks else knots
        times = np.array(sorted(existing | anchors | set(program.events)), np.int64)
        tracks[name] = np.column_stack((times, out[times, sl])).tolist()
    return replace(program, tracks=tracks)
