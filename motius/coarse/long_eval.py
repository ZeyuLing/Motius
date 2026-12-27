"""Check seam errors, generated-prefix drift, and motion style over uncut timelines."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .evaluate import load_split, to_world
from .flow import STATE, standardize
from .kinematics import TIPS
from .objective import Positions
from .pack import atomic, encode, file_hash
from .recurrence import Recurrence
from .sample import Sampler, solve
from .space import change_state, moving


def seam(error, reference, window, overlap, delay=0):
    # For delayed streaming, measure the transition from committed to new outputs.
    # Exclude a partial final block without a successor.
    borders = np.arange(window - 1, len(error), window - overlap) - delay
    if not len(borders):
        raise ValueError("Seam evaluation requires at least two blocks")
    indices = borders[:, None] + np.arange(-10, 11)
    nearby = indices[
        (indices >= 0)
        & (indices < len(error))
        & (np.abs(indices - borders[:, None]) > 1)
    ]
    v = error[borders]
    rest = error[nearby]
    return {
        "seams": len(v),
        "seam_mm": float(np.mean(v) * 1000),
        "adjacent_mm": float(np.mean(rest) * 1000),
        "reference_seam_mm": float(np.mean(reference[borders]) * 1000),
        "reference_adjacent_mm": float(np.mean(reference[nearby]) * 1000),
    }


def compare(x, y, window, overlap, delay=0):
    d = np.linalg.norm(x - y, axis=-1)
    a, b = np.diff(x, axis=0), np.diff(y, axis=0)
    v = np.linalg.norm(a - b, axis=-1).mean(-1)
    velocity = np.linalg.norm(b, axis=-1).mean(-1)
    part = len(d) // 4

    # Style cue retention uses wrist span, pelvis-relative head height,
    # toe speed, and shoulder height asymmetry. Measure actual drift of these
    # statistics relative to each GT subclip, not absolute stationarity.
    def features(z):
        speed = np.linalg.norm(np.diff(z[:, [19, 23]], axis=0), axis=-1)
        return np.array(
            [
                np.linalg.norm(z[:, 15] - z[:, 11], axis=-1).mean(),
                (z[:, 7, 1] - z[:, 0, 1]).mean(),
                speed.mean() * 30,
                np.mean(z[:, 13, 1] - z[:, 9, 1]),
            ]
        )

    style = abs(
        (features(x[-part:]) - features(x[:part]))
        - (features(y[-part:]) - features(y[:part]))
    )
    return dict(
        frames=len(x),
        body_mm=float(1000 * d.mean()),
        early_mm=float(1000 * d[:part].mean()),
        late_mm=float(1000 * d[-part:].mean()),
        tip_mm=float(1000 * d[:, TIPS].mean()),
        velocity_mm=float(1000 * v.mean()),
        wrist_span_drift_mm=float(style[0] * 1000),
        head_height_drift_mm=float(style[1] * 1000),
        toe_speed_drift_ms=float(style[2]),
        shoulder_height_drift_mm=float(style[3] * 1000),
        **seam(v, velocity, window, overlap, delay),
    )


def summary(rows):
    metrics = {
        k: float(np.mean([r[k] for r in rows]))
        for k, v in rows[0].items()
        if isinstance(v, (float, int))
    }
    totals = {k: sum(r[k] for r in rows) for k in ("frames", "seams")}
    return dict(metrics, **totals, clips=len(rows))


@torch.inference_mode()
def bench(
    model,
    cases,
    modes,
    window=128,
    overlap=48,
    steps=8,
    seed=91,
    detail=False,
    recurrence=0.0,
):
    fk = Positions(model.rig.body).to(model.stats["cm"].device)
    out = {m: [] for m in modes}
    generator = torch.Generator(device=fk.bones.device).manual_seed(seed)
    for source, entry, v, path, _ in cases:
        values = torch.from_numpy(v.astype(np.float32)).to(fk.bones.device).unsqueeze(0)
        gt = values[..., 83:]
        c = values[..., :83].clone()
        if not detail:
            c[..., 41:] = 0
        c, frames = moving(c, model.net.cfg.moving_frames)
        c = standardize(c, model.stats)
        valid = torch.ones(1, len(v), device=c.device, dtype=torch.bool)
        noise = torch.randn(1, len(v), STATE, device=c.device, generator=generator)
        if recurrence:
            memory = Recurrence(window, patch=model.net.cfg.patch, strength=recurrence)
            noise = memory.apply(c[0], noise[0])[None]
        q = torch.as_tensor(path, device=c.device)[None]
        y = to_world(fk(gt), q) + q[:, :, None, -3:]
        for mode in modes:
            block = mode == "independent"
            z = solve(
                model.net,
                c,
                valid,
                noise,
                steps,
                window,
                0 if block else overlap,
                "history" if block else mode,
            )
            pred = change_state(
                z * model.stats["std"] + model.stats["mean"], frames, inverse=True
            )
            x = to_world(fk(pred), q) + q[:, :, None, :3]
            scores = compare(
                x[0].cpu().numpy(),
                y[0].cpu().numpy(),
                window,
                0 if block else overlap,
                overlap // 2 if mode in ("buffered", "cached") else 0,
            )
            out[mode].append(dict(source=source, key=entry["key"], **scores))
    return out


def main(
    index, model, output, minimum, split, device, modes, first, steps, recurrence=0.0
):
    table = json.loads(index.read_text())
    for s in table["shards"]:
        for c in s["clips"]:
            if c["size"] < minimum:
                c["split"] = "skip"
    cases = load_split(table["shards"], split, 0)
    if first:
        cases = cases[-first:]
    if not cases:
        raise ValueError("No long cases")
    start = time.monotonic()
    sampler = Sampler.load(model, device)
    data = bench(sampler, cases, modes, steps=steps, recurrence=recurrence)
    aggregates = {m: summary(r) for m, r in data.items()}
    print(
        output.name,
        json.dumps(aggregates),
        "sec",
        round(time.monotonic() - start, 2),
        flush=True,
    )
    atomic(
        output,
        encode(
            {
                "index": file_hash(index),
                "model": file_hash(model),
                "split": split,
                "steps": steps,
                "recurrence": recurrence,
                "summary": aggregates,
                "records": data,
            }
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "model", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--minimum", type=int, default=480)
    cli.add_argument("--split", default="test")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--modes", nargs="+", default=["independent", "joint", "history"])
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--steps", type=int, default=8)
    cli.add_argument("--recurrence", type=float, default=0.0)
    main(**vars(cli.parse_args()))
