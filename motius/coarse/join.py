"""Audit whether independently sampled caption drafts can safely use source frames.

The source condition comes from the original performance at full resolution.
Agreement is evaluated on a phase grid, including a within-source negative
control. A good semantic match alone cannot authorize per-frame supervision.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .adapt import level_for_sampling, prepare_draft
from .kinematics import Rig, from_six, heading, norm
from .pack import file_hash
from .phase import correspondence, observable, sample_at
from .prepare import CONDITION
from .program import condition, observed
from .sketch import decode

FIELDS = (
    "endpoints_mm",
    "hands_mm",
    "ankles_mm",
    "trunk_deg",
    "height_mm",
    "velocity_m_s",
    "limbs",
    "whole",
    "any",
    "clock",
    "duration",
)


def grid(c, count):
    return sample_at(c[:, :41], np.linspace(0, len(c) - 1, count)).astype("f")


def _source(task):
    path, clips, offsets, n = task
    result = []
    with np.load(path, allow_pickle=False) as f:
        rot = f["views"][:, 0, CONDITION:]
        route = f["paths"]
    for index, a, length in clips:
        track = route[a : a + length]
        q = rot[a : a + length].astype("f").reshape(length, 24, 6)
        world = heading(track[:, 3])[:, None] @ from_six(q)
        c = condition(observed(world, track[:, -3:], offsets))
        result.append((index, grid(c, n)))
    return result


def _draft(task):
    code, n, smooth, stance = task
    p = decode(code, smooth=smooth)
    if stance:
        from .support import settle

        p = settle(p)
    return grid(condition(level_for_sampling(prepare_draft(p))[0]), n), p.frames


def _condition(args):
    a, b = args
    return np.stack([observable(c, len(c)) for c in a]), np.stack(
        [observable(c, len(c)) for c in b]
    )


def scores(x, y, ratios, phase):
    """One result row per clip. Length ratios convert velocities to draft time."""
    b, n = x.shape[:2]
    i = np.floor(phase).astype("i")
    j = np.minimum(i + 1, n - 1)
    rows = np.arange(b)[:, None]
    v = y[rows, i]
    h = v + (y[rows, j] - v) * (phase - i)[..., None]

    def ends(c, offset):
        return c[..., offset : offset + 12].reshape(b, n, 4, 3)

    def axes(c):
        return from_six(c[:, :, 5:17].reshape(b, n, 2, 6))

    tip = norm(ends(x - h, 17))
    rate = ratios[:, None] * np.gradient(phase, axis=1)
    velocity = norm(ends(x, 29) - ends(h, 29) * rate[:, :, None, None])
    dot = (axes(x) * axes(h)).sum((-2, -1))
    angle = np.rad2deg(np.arccos(((dot - 1) / 2).clip(-1, 1)))
    height = abs(x[..., 0] - h[..., 0])
    aligned = (
        (tip < 0.08)
        & (velocity < 1.25)
        & (np.repeat(angle[..., ::-1], 2, axis=-1) < 20)
        & (height[:, :, None] < 0.10)
    )
    return np.stack(
        [
            tip.mean((1, 2)) * 1000,
            tip[:, :, :2].mean((1, 2)) * 1000,
            tip[:, :, 2:].mean((1, 2)) * 1000,
            angle.mean((1, 2)),
            height.mean(1) * 1000,
            velocity.mean((1, 2)),
            aligned.mean((1, 2)),
            aligned.all(2).mean(1),
            aligned.any(2).mean(1),
            abs(phase - np.arange(n)).mean(1) / (n - 1),
            abs(np.log(ratios)),
        ],
        axis=1,
    ).astype("f")


def audit(
    index, drafts, out, split, workers=6, count=48, batch=128, smooth=0.65, settle=False
):
    if count < 3 or batch < 1:
        raise ValueError("Invalid audit dimensions")
    rng = np.random.default_rng(3541)
    stamp = {
        "source": file_hash(index),
        "drafts": file_hash(drafts),
        "count": count,
        "split": split,
        "smooth": smooth,
        "settle": settle,
    }
    print(stamp, flush=True)
    manifest = json.loads(Path(index).read_text())
    rig = Rig(**manifest["rig"])
    with np.load(drafts, allow_pickle=False) as z, ProcessPoolExecutor(workers) as pool:
        keys = z["keys"]
        keylist = keys.tolist()
        byid = dict(zip(keylist, range(len(keys)), strict=True))
        if len(byid) != len(keys) or not len(keys):
            raise ValueError("Missing or duplicate draft identifiers")
        reference = np.empty((len(keys), count, 41), np.float32)
        lengths = np.zeros(len(keys), int)
        dataset = [""] * len(keys)
        asset = [""] * len(keys)
        tasks = []
        for shard in manifest["shards"]:
            clips = []
            for c in shard["clips"]:
                if c["split"] != split or c["key"] not in byid:
                    continue
                idx = byid[c["key"]]
                if lengths[idx]:
                    raise ValueError("Ambiguous source join")
                lengths[idx] = c["size"]
                dataset[idx] = shard["dataset"]
                asset[idx] = c["asset"]
                clips.append((idx, c["start"], c["size"]))
            if clips:
                tasks.append((shard["path"], clips, rig.body, count))
        if lengths.min() < 2:
            raise ValueError("A requested draft is missing or in the wrong partition")
        for start in range(0, len(tasks), 512):
            for rows in pool.map(_source, tasks[start : start + 512], chunksize=4):
                for i, value in rows:
                    reference[i] = value
        print("joined", len(keys), int(lengths.sum()), flush=True)
        if "observations" in z:
            if settle:
                raise ValueError(
                    "Postprocessing unavailable on an already compiled bank"
                )
            sizes = z["sizes"]
            v = z["observations"]
            if len(v) != sum(sizes) or len(sizes) != len(keys) or min(sizes) < 2:
                raise ValueError("Mismatched draft lengths")
            starts = sizes.cumsum() - sizes
            x = np.empty_like(reference)
            for i, a in enumerate(starts):
                x[i] = grid(v[a : a + sizes[i]], count)
            del v
        else:
            codes = z["sketches"]
            if len(codes) != len(keys):
                raise ValueError("Mismatched sketch lengths")
            x = np.empty_like(reference)
            sizes = np.empty_like(lengths)
            for start in range(0, len(codes), 4096):
                ts = ((q, count, smooth, settle) for q in codes[start : start + 4096])
                for i, (feat, n) in enumerate(
                    pool.map(_draft, ts, chunksize=16), start
                ):
                    x[i] = feat
                    sizes[i] = n

    dataset = np.array(dataset)
    asset = np.array(asset)
    wrong = negative_pairs(dataset, asset, rng)
    score = {}
    for key, ids in [("same", np.arange(len(keys))), ("swap", wrong)]:
        result = []
        w = []
        for i in range(0, len(keys), batch):
            sel = slice(i, i + batch)
            a, b = x[sel], reference[ids[sel]]
            ratios = (lengths[ids[sel]] - 1) / (sizes[sel] - 1)
            p = correspondence(*_condition((a, b)))
            direct = scores(a, b, ratios, np.broadcast_to(np.arange(count), p.shape))
            retimed = scores(a, b, ratios, p)
            result.append(np.stack([direct, retimed], axis=1))
            if key == "same":
                w.append(p)
        score[key] = np.concatenate(result)
        print(key, len(keys), np.round(score[key].mean(0), 4), flush=True)
        if key == "same":
            score["phase"] = np.concatenate(w)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".pending")
    with temp.open("wb") as f:
        np.savez_compressed(
            f,
            keys=keys,
            assets=asset,
            dataset=dataset,
            negative=wrong,
            fields=FIELDS,
            lengths=lengths,
            sizes=sizes,
            provenance=json.dumps(stamp),
            **score,
        )
    temp.replace(out)
    print(out, file_hash(out), flush=True)


def negative_pairs(dataset, asset, rng):
    """Permute clips within each domain without matching any original asset."""
    wrong = np.empty(len(dataset), int)
    for label in np.unique(dataset):
        idx = np.flatnonzero(dataset == label)
        rows = rng.permutation(idx)
        rows = rows[np.argsort(asset[rows], kind="stable")]
        largest = np.unique(asset[rows], return_counts=True)[1].max()
        if largest > len(idx) // 2:
            raise ValueError(f"No disjoint permutation exists for {label}")
        wrong[rows] = np.roll(rows, rng.integers(largest, len(idx) - largest + 1))
    if (asset == asset[wrong]).any() or not np.array_equal(dataset, dataset[wrong]):
        raise ValueError("Invalid negative control")
    return wrong


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("drafts", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=["train", "valid", "test"], required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--smooth", type=float, default=0.65)
    p.add_argument("--settle", action="store_true")
    audit(**vars(p.parse_args()))
