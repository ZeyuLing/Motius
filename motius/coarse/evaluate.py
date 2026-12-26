"""Paired evaluation. Split assignments are inherited from the packed asset manifest."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .flow import STATE, standardize
from .kinematics import BENDS, EXTRA73, TIPS
from .objective import Positions, project6
from .pack import atomic, encode, file_hash
from .prepare import CONDITION
from .sample import Sampler, solve
from .space import change_state, moving


def load_split(shards, split, view):
    def read(shard):
        selected = [c for c in shard["clips"] if c["split"] == split]
        if not selected:
            return []
        with np.load(shard["path"], allow_pickle=False) as z:
            v = z["views"][:, view].copy()
            p = z["paths"]
            ext = z.get("extra", None)
        segments = []
        for c in selected:
            a, n = c["start"], c["size"]
            sig = slice(a, a + n)
            path = np.column_stack((p[sig, 4 * view : 4 * view + 4], p[sig, -3:]))
            segments.append(
                (
                    shard["dataset"],
                    c,
                    v[sig].copy(),
                    path,
                    ext[sig].copy() if ext is not None else None,
                )
            )
        return segments

    with ThreadPoolExecutor(max_workers=8) as pool:
        data = [v for group in pool.map(read, shards) for v in group]
    return sorted(data, key=lambda a: (a[1]["size"], a[1]["key"]))


def angle(r, s):
    cos = ((r * s).sum((-1, -2)) - 1) * 0.5
    return torch.rad2deg(torch.acos(cos.clamp(-1, 1)))


def to_world(pos, path):
    c, s = path[..., 3:4].cos(), path[..., 3:4].sin()
    x, y, z = pos.unbind(-1)
    return torch.stack((c * x + s * z, y, -s * x + c * z), -1)


def average(values, valid):
    a = values.flatten(2).mean(-1) if values.ndim > 2 else values
    return (a * valid).sum(-1) / valid.sum(-1).clamp(min=1)


def measure(fk, pred, gt, path, c, valid, rig):
    truth, output = fk(gt), fk(pred)
    rel = (output - truth).norm(dim=-1)
    px = to_world(output, path) + path[:, :, None, :3]
    gx = to_world(truth, path) + path[:, :, None, -3:]
    control = c[..., 17:29].reshape(*c.shape[:2], 4, 3)
    drift = (output[..., TIPS, :] - control).norm(dim=-1)
    err = (px - gx).norm(dim=-1)
    angles = angle(
        project6(pred.unflatten(-1, (73, 6))), project6(gt.unflatten(-1, (73, 6)))
    )
    # Do not let constant finger end-sites dilute angular error.
    moving = [24 + i for i, idx in enumerate(EXTRA73) if idx in rig.parents]
    a, b = px.diff(dim=1), gx.diff(dim=1)
    acc, true_acc = a.diff(dim=1), b.diff(dim=1)
    metrics = {
        "body_mm": 1000 * average(err, valid),
        "relative_mm": 1000 * average(rel, valid),
        "tip_mm": 1000 * average(err[..., TIPS], valid),
        "bend_mm": 1000 * average(err[..., BENDS], valid),
        "control_mm": 1000 * average(drift, valid),
        "peak_mm": 1000 * (drift * valid[..., None]).amax((1, 2)),
        "root_mm": 1000 * average(err[..., 0], valid),
        "body_deg": average(angles[..., :24], valid),
        "digit_deg": average(angles[..., moving], valid),
        "velocity_mm": 1000 * average((a - b).norm(dim=-1), valid[:, 1:]),
        "accel_error_mm": 1000 * average((acc - true_acc).norm(dim=-1), valid[:, 2:]),
        "acceleration_mm": 1000 * average(acc.norm(dim=-1), valid[:, 2:]),
        "reference_acc_mm": 1000 * average(true_acc.norm(dim=-1), valid[:, 2:]),
    }
    array = torch.stack(list(metrics.values()), dim=-1).cpu().numpy()
    if not np.isfinite(array).all():
        raise FloatingPointError("Non-finite evaluation")
    return [dict(zip(metrics, map(float, row))) for row in array]


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"]].append(row)
        groups["all"].append(row)
    result = {}
    for key, data in groups.items():
        metrics = {"clips": len(data), "frames": sum(v["frames"] for v in data)}
        for field in (k for k in rows[0] if k.endswith(("_mm", "_deg"))):
            vals = [v[field] for v in data if v[field] is not None]
            if vals:
                metrics[field] = round(float(np.mean(vals)), 4)
                metrics["p95_" + field] = round(float(np.percentile(vals, 95)), 4)
        result[key] = metrics
    return result


@torch.inference_mode()
def run(
    model,
    data,
    seed=73,
    steps=8,
    window=128,
    overlap=48,
    mode="joint",
    detail=False,
    batch_size=64,
    token_limit=20000,
):
    device = model.stats["cm"].device
    fk = Positions(model.rig.body).to(device)
    records = []
    rng = torch.Generator(device=device).manual_seed(seed)
    lo = 0
    while lo < len(data):
        hi = lo + 1
        while (
            hi < min(lo + batch_size, len(data))
            and (hi - lo + 1) * data[hi][1]["size"] <= token_limit
        ):
            hi += 1
        n = data[hi - 1][1]["size"]
        b = hi - lo
        x = np.zeros((b, n, CONDITION + STATE), np.float32)
        path = np.zeros((b, n, 7), np.float32)
        lengths = []
        for j, (_, entry, v, p, ext) in enumerate(data[lo:hi]):
            k = entry["size"]
            lengths.append(k)
            x[j, :k, : v.shape[-1]] = v
            if ext is not None:
                x[j, :k, -ext.shape[-1] :] = ext
            path[j, :k] = p
        x = torch.from_numpy(x).to(device)
        path = torch.from_numpy(path).to(device)
        valid = (
            torch.arange(n, device=device)[None]
            < torch.tensor(lengths, device=device)[:, None]
        )
        c, gt = x[..., :CONDITION], x[..., CONDITION:]
        if not detail:
            c[..., 41:] = 0
        noise = torch.randn(b, n, STATE, device=device, generator=rng)
        controls, basis = moving(c, model.net.cfg.moving_frames)
        z = solve(
            model.net,
            standardize(controls, model.stats),
            valid,
            noise,
            steps=steps,
            window=window,
            overlap=overlap,
            mode=mode,
        )
        pred = change_state(
            z * model.stats["std"] + model.stats["mean"], basis, inverse=True
        )
        scores = measure(fk, pred, gt, path, c, valid, model.rig)
        for (src, entry, *_), values in zip(data[lo:hi], scores, strict=True):
            if not entry["full"]:
                values["digit_deg"] = None
            records.append(
                dict(
                    key=entry["key"],
                    asset=entry["asset"],
                    source=src,
                    frames=entry["size"],
                    **values,
                )
            )
        lo = hi
    return records


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("index", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("models", nargs="+", help="label=path")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--splits", nargs="+", default=["valid", "test"])
    cli.add_argument("--views", type=int, nargs="+", default=[0, 1])
    cli.add_argument("--modes", nargs="+", default=["core", "detail"])
    cli.add_argument("--steps", type=int, default=8)
    cli.add_argument("--seed", type=int, default=73)
    args = cli.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    index = json.loads(args.index.read_text())
    index_sha = file_hash(args.index)
    models = {}
    for spec in args.models:
        key, path = spec.split("=", 1)
        models[key] = Sampler.load(path, args.device), file_hash(path)
    for split in args.splits:
        for view in args.views:
            data = load_split(index["shards"], split, view)
            if not data:
                raise ValueError(f"No clips on {split}")
            for m in args.modes:
                if m not in ("core", "detail", "history"):
                    raise ValueError(m)
                for key, (net, sha) in models.items():
                    start = time.monotonic()
                    label = f"{key}_{split}_{view}_{m}"
                    rows = run(
                        net,
                        data,
                        seed=args.seed,
                        steps=args.steps,
                        mode="history" if m == "history" else "joint",
                        detail=m == "detail",
                    )
                    stats = summary(rows)
                    print(
                        label,
                        len(rows),
                        "body",
                        stats["all"]["body_mm"],
                        "control",
                        stats["all"]["control_mm"],
                        "elapsed",
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
                    atomic(
                        args.dest / f"{label}.json",
                        encode(
                            {
                                "checkpoint": sha,
                                "index": index_sha,
                                "split": split,
                                "view": view,
                                "mode": m,
                                "steps": args.steps,
                                "seed": args.seed,
                                "summary": stats,
                                "records": rows,
                            }
                        ),
                    )
            del data


if __name__ == "__main__":
    main()
