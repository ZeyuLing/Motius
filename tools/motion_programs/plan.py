"""Try only edits the scene explicitly allows. Return the resolved program."""

from copy import deepcopy

import numpy as np

from geometry import hits
from scene import evaluate, execute, norm


def variants(p):
    yield p, "fixed"
    for name, o in p["objects"].items():
        if "grip_range" in o:
            for spread in [0.65, 1.0]:
                q = deepcopy(p)
                q["poles"] = {"L": [[0, spread, -1, 0]], "R": [[0, -spread, -1, 0]]}
                yield q, f"elbows {spread:.2f}"
            for value in np.linspace(o["grip_z"], o["grip_range"][0], 5)[1:]:
                q = deepcopy(p)
                q["objects"][name]["grip_z"] = float(value)
                q["poles"] = {"L": [[0, 1, -1, 0]], "R": [[0, -1, -1, 0]]}
                yield q, f"grip {value:.4f}"
    placement = p.get("placement")
    if placement in ("approach", "movable_start"):
        for zz in [0.04, 0.08, 0.12, 0.16, 0.2, 0.24, 0.28]:
            for z in [-zz, zz]:
                q = deepcopy(p)
                if placement == "approach":
                    start, stop = p["approach_frames"]
                    for row in q["root"]:
                        row[3] += z * min(1, max(0, (row[0] - start) / (stop - start)))
                    for foot in q["feet"]:
                        for i, row in enumerate(foot):
                            row[3] += z * min(1, i / 2)
                else:
                    for part in [q["root"]] + q["feet"]:
                        for row in part:
                            row[3] += z
                yield q, placement + f" {z:+.2f}"


def inspect(p, m, b):
    scores = evaluate(p, m, b)
    hand = max([s["max_mm"] for s in scores.values()] + [0])
    angle = max([s.get("max_deg", 0.0) for s in scores.values()] + [0.0])
    inside = int(hits(p, m).any(1).sum())
    foot = norm(m["xyz"][:, 7:9] - m["feet"]).max() * 1000
    return {
        "wrist_mm": float(hand),
        "grip_deg": angle,
        "inside": inside,
        "foot_mm": float(foot),
        "lean": float(m["lean"].max()),
        "ok": bool(max(hand, foot) < 1 and angle < 0.01 and not inside),
        "links": scores,
    }


def plan(p, b):
    best = None
    for q, edit in variants(p):
        m = execute(q, b)
        s = inspect(q, m, b)
        if s["ok"]:
            if best is None or s["lean"] < best[-1]["lean"]:
                best = (q, edit, m, s)
            if s["lean"] < 20 or edit == "fixed":
                break
    if best is None:
        raise ValueError("No valid plan in the permitted edit range")
    return best
