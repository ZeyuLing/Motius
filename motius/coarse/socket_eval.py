"""Test off-centre rigid interaction constraints on held-out body motions.

A virtual prop follows a marker 72 mm from the source wrist. No prop
annotations are needed. This is a kinematic intervention, not evidence that
the motion originally touched an object or that the text mentions a grip.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .adapt import bind_curves
from .clearance import lift_object, palm_clearance
from .continuity import rotvec
from .interaction import bind_socket, rotation_track
from .kinematics import (
    BODY73,
    TIPS,
    fk,
    heading,
    indices,
    norm,
    quat_matrix,
    to_global,
    tr,
    vec,
)
from .pack import atomic, encode, file_hash
from .program import Program, observed
from .project import project
from .sample import Sampler


def make_contact(program, world, xyz, side, displacement, turn):
    n = program.frames
    count = min(n, max(5, min(60, round(n * 0.33))))
    start = (n - count) // 2
    t = np.arange(start, start + count)
    j = TIPS[side]
    offset = np.array([0.0, 0.0, 0.072])
    transform = world[t, j]
    direction = vec(heading(program.execute()[t, 3]), np.array([1.0, 0.0, 0.0]))
    weight = np.sin(np.linspace(0, np.pi, count)) ** 2
    point = (
        xyz[t, j]
        + vec(transform, offset)
        + direction * (weight * displacement)[:, None]
    )
    rotation = heading(weight * np.radians(turn)) @ transform
    command = bind_socket(
        program,
        ("Lhand", "Rhand")[side],
        int(t[0]),
        int(t[-1]),
        np.column_stack((t, point)),
        np.zeros(3),
        rotation_track(t, rotation),
        grip=[0.0, 0.0, 0.0, 1.0],
        offset=offset,
    )
    return command, point, rotation, t, offset


def probe(
    sampler,
    local,
    root,
    offsets,
    side,
    seed=51,
    steps=8,
    displacement=0.0,
    turn=0.0,
    movable=False,
):
    world = to_global(local)
    xyz = fk(world, offsets, root)
    p = Program.fit(
        observed(world, root, offsets), stride=5, tolerance=0.026, detail=False
    )
    p, point, rotation, t, offset = make_contact(
        p, world, xyz, side, displacement, turn
    )
    floor_bound = float(palm_clearance(p, sampler.rig).min())
    shift = np.zeros(3)
    if movable:
        p, shift = lift_object(p, sampler.rig)
        point = point + shift
    curves = bind_curves(p)
    raw = sampler.generate(curves, seed=seed, steps=steps)
    solved = project(raw, curves, sampler.rig, p)
    idx = TIPS[side]
    angular = np.rad2deg(norm(rotvec(local[1:] @ tr(local[:-1]))))
    source_max = float(angular.max(initial=0.0))
    source_jerk = (
        float(norm(np.diff(xyz, n=3, axis=0)).mean() * 1000) if len(local) > 3 else 0.0
    )

    def measure(q, r):
        w = to_global(q[:, BODY73])
        pos = fk(w, sampler.rig.body, r)
        hand = pos[t, idx] + vec(w[t, idx], offset)
        err = norm(hand - point) * 1000
        angle = np.rad2deg(norm(rotvec(w[t, idx] @ tr(rotation))))
        active = norm(pos - xyz).mean(axis=1)
        outside = np.ones(len(q), bool)
        outside[t] = False
        below = np.maximum(0.0, -sampler.rig.positions(q, r)[..., 1])
        peak = np.rad2deg(norm(rotvec(q[1:, BODY73] @ tr(q[:-1, BODY73])))).max(
            initial=0.0
        )
        return {
            "marker_mm": float(err.mean()),
            "peak_mm": float(err.max()),
            "peak_deg": float(angle.max()),
            "angle_deg": float(angle.mean()),
            "body_mm": float(np.mean(active) * 1000),
            "outside_mm": float(active[outside].mean() * 1000)
            if outside.any()
            else 0.0,
            "below_mm": float(below.max() * 1000),
            "max_step": float(peak),
            "jerk_mm": float(norm(np.diff(pos, n=3, axis=0)).mean() * 1000)
            if len(q) > 3
            else 0.0,
            "peak_over_source_deg": max(0.0, float(peak) - source_max),
            "finger_deg": float(
                np.rad2deg(norm(rotvec(q[1:, 13:36] @ tr(q[:-1, 13:36])))).max(
                    initial=0.0
                )
            )
            if side == 1
            else float(
                np.rad2deg(norm(rotvec(q[1:, 40:63] @ tr(q[:-1, 40:63])))).max(
                    initial=0.0
                )
            ),
        }

    result = {
        "frames": len(raw),
        "source_max_step": source_max,
        "source_jerk_mm": source_jerk,
        "palm_floor_mm": floor_bound * 1000,
        "moved_mm": float(shift[1] * 1000),
        "count": len(t),
        "side": side,
        "turn": turn,
        "displacement": displacement,
        "raw": measure(raw, curves[:, :3]),
        "final": measure(solved.local, solved.root),
        "contact_below_mm": float(solved.grip_penetration * 1000),
        "root_delta_mm": float(norm(solved.root - curves[:, :3]).max() * 1000),
        "auto_support_mm": float(
            solved.residual[solved.support].max(initial=0.0) * 1000
        ),
    }
    try:
        solved.check()
        result["feasible"] = True
    except ValueError as e:
        result.update(feasible=False, reason=str(e))
    return result


def initialize(model):
    global SAMPLER
    torch.set_num_threads(1)
    SAMPLER = Sampler.load(model, "cpu")


def one_shard(task):
    s, items, steps, offset, angle, movable = task
    out = []
    with np.load(s["cache"], allow_pickle=False) as z:
        body = indices(z["names"], z["parents"])
        q, root, b = z["q"][:, body], z["root"], z["offsets"][:, body]
    for j, clip in items:
        a, n = clip["start"], clip["size"]
        subset = slice(a, a + n)
        path = root[subset].copy()
        path[:, ::2] -= path[0, ::2]
        side = int(clip["key"][:8], 16) % 2
        records = probe(
            SAMPLER,
            quat_matrix(q[subset]),
            path,
            b[j],
            side,
            steps=steps,
            displacement=offset,
            turn=angle,
            movable=movable,
        )
        out.append(dict(source=s["dataset"], key=clip["key"], **records))
    return out


def summary(rows):
    reduction = {}
    for stage in ("raw", "final"):
        fields = {}
        for k in rows[0][stage]:
            values = np.array([v[stage][k] for v in rows])
            fields[k] = {
                "mean": float(values.mean()),
                "median": float(np.median(values)),
                "p95": float(np.quantile(values, 0.95)),
                "max": float(values.max()),
            }
        reduction[stage] = fields
    return dict(
        clips=len(rows),
        feasible=sum(v["feasible"] for v in rows),
        contacts=sum(v["count"] for v in rows),
        within_mm=sum(v["final"]["peak_mm"] <= 1.0 for v in rows),
        below=sum(v["contact_below_mm"] > 1.0 for v in rows),
        shifted=sum(v["moved_mm"] > 0 for v in rows),
        max_shift_mm=max(v["moved_mm"] for v in rows),
        **reduction,
    )


def evaluate(
    index, checkpoint, dest, split, workers, first, steps, offset, angle, movable=False
):
    shards = json.loads(index.read_text())["shards"]
    tasks = []
    for s in shards:
        items = [(j, c) for j, c in enumerate(s["clips"]) if c["split"] == split]
        if items:
            tasks.append((s, items, steps, offset, angle, movable))
    if first:
        tasks = tasks[:first]
    if not tasks:
        raise ValueError("Empty split")
    started = time.monotonic()
    print(
        index,
        file_hash(index),
        checkpoint,
        file_hash(checkpoint),
        len(tasks),
        flush=True,
    )
    rows = []
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(checkpoint,)
    ) as pool:
        for i, x in enumerate(pool.map(one_shard, tasks)):
            rows.extend(x)
            if i % 100 == 0:
                print(
                    "shard",
                    i,
                    "clips",
                    len(rows),
                    "seconds",
                    round(time.monotonic() - started, 2),
                    flush=True,
                )
    totals = summary(rows)
    print(json.dumps(totals), flush=True)
    atomic(
        dest,
        encode(
            {
                "split": split,
                "offset": offset,
                "angle": angle,
                "movable": movable,
                "index": file_hash(index),
                "checkpoint": file_hash(checkpoint),
                "steps": steps,
                "summary": totals,
                "rows": rows,
            }
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("index", "checkpoint", "dest"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--offset", type=float, default=0.0)
    parser.add_argument("--angle", type=float, default=0.0)
    parser.add_argument("--movable", action="store_true")
    evaluate(**vars(parser.parse_args()))
