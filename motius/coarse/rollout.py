"""Run the same text author used at inference and compile the sampled programs.

Use the draw command on an embedding bank. The compile command produces an
observation-only bank, distribution diagnostics, or a readable program archive.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .adapt import level_for_sampling, prepare_draft
from .distribution import descriptors
from .pack import atomic, encode, file_hash
from .program import condition
from .sketch import decode


def draw(
    embeddings,
    checkpoint,
    output,
    batch=384,
    seed=971,
    device="cuda",
    steps=24,
    guidance=2.0,
    brief=0.0,
    limit=0,
    anchor=None,
    start=0,
):
    from .author import Author

    if not 0 <= brief <= 1 or batch < 1 or limit < 0:
        raise ValueError("Invalid draw schedule")
    output.parent.mkdir(exist_ok=True, parents=True)
    model = Author.load(checkpoint, device)
    rng = np.random.default_rng(seed)
    stamp = {
        "source": file_hash(embeddings),
        "model": file_hash(checkpoint),
        "seed": seed,
        "batch": batch,
        "steps": steps,
        "guidance": guidance,
        "brief": brief,
        "limit": limit,
    }
    with np.load(embeddings, allow_pickle=False) as z:
        keys = z["keys"]
        feature = z["feature"]
        index = z["index"]
        source = z["source"].item() if start else None
    paired = None
    if start:
        if anchor is None:
            raise ValueError("Source-conditioned sampling requires paired sketches")
        with np.load(anchor, allow_pickle=False) as z:
            if source != z["captions"].item() or not np.array_equal(z["keys"], keys):
                raise ValueError("Source sketches must match the ordered captions")
            paired = z["sketches"]
        if len(paired) != len(keys) or not np.isfinite(paired).all():
            raise ValueError("Invalid paired sketches")
        stamp.update(start=start, anchor=file_hash(anchor))
    elif anchor is not None:
        raise ValueError("Omit the anchor for pure text input")
    take = (
        np.arange(len(keys))
        if not limit or limit >= len(keys)
        else np.sort(rng.choice(len(keys), limit, replace=False))
    )
    pick = rng.random(len(take)) < brief
    selected = index[pick.astype(int), take]
    started = time.monotonic()
    result = []
    for a in range(0, len(selected), batch):
        x = feature[selected[a : a + batch]]
        sample = model.sample(
            x,
            seed=int(rng.integers(1, 2**31)),
            steps=steps,
            guidance=guidance,
            anchor=None if paired is None else paired[take[a : a + batch]],
            start=start,
        )
        result.append(sample)
        if a % (32 * batch) == 0 or a + len(x) == len(take):
            print(
                "draw",
                a + len(x),
                len(take),
                "sec",
                round(time.monotonic() - started, 2),
                flush=True,
            )
    raw = np.concatenate(result)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite sketch samples")
    with output.with_suffix(".partial").open("wb") as f:
        np.savez(f, keys=keys[take], brief=pick, sketches=raw, recipe=json.dumps(stamp))
    output.with_suffix(".partial").replace(output)
    print(output, raw.shape, file_hash(output), stamp, flush=True)


def render(task):
    key, z, sigma, program, diagnostic, stance = task
    p = decode(z, smooth=sigma)
    if stance:
        from .support import settle

        p = settle(p)
    v, _ = level_for_sampling(prepare_draft(p))
    c = condition(v)
    d = descriptors(c, v[:, :4]) if diagnostic else None
    return (
        key,
        c,
        len(p.times) + sum(len(v) for v in p.tracks.values()),
        p.to_dict() if program else None,
        d,
    )


def compile_tracks(
    source,
    destination,
    workers=8,
    smooth=0.65,
    archive=False,
    diagnostic=False,
    bank=True,
    settle=False,
):
    if not any((archive, diagnostic, bank)):
        raise ValueError("Select at least one output format")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    stamp = {"source": file_hash(source), "smooth": smooth, "settle": settle}
    with np.load(source, allow_pickle=False) as z:
        codes, keys = z["sketches"], z["keys"]
        stamp["recipe"] = json.loads(z["recipe"].item())
    if len(set(keys)) != len(codes) or len(keys) != len(codes):
        raise ValueError("Duplicate or missing rollout")
    times, desc, sizes = [], [], []
    started = time.monotonic()
    programs = {}
    name = destination / source.stem
    # Append to disk rather than accumulating millions of rendered frames in RAM.
    path = name.with_suffix(".frames." + str(os.getpid()))
    with ProcessPoolExecutor(workers) as pool, path.open("wb") as file:
        # Limit queued results too, especially when the first clips are long.
        for a in range(0, len(codes), 4096):
            tasks = (
                (keys[i], codes[i], smooth, archive, diagnostic, settle)
                for i in range(a, min(len(codes), a + 4096))
            )
            for key, c, n, d, stats in pool.map(render, tasks, chunksize=12):
                if key != keys[len(sizes)]:
                    raise ValueError("Changed key order")
                times.append(n)
                sizes.append(len(c))
                if bank:
                    c.tofile(file)
                if archive:
                    programs[str(key)] = d
                if diagnostic:
                    desc.append(list(stats.values()))
                    fields = list(stats.keys())
            print(
                "rendered",
                len(sizes),
                "frames",
                sum(sizes),
                "sec",
                round(time.monotonic() - started, 2),
                flush=True,
            )
    summary = dict(
        **stamp,
        clips=len(keys),
        frames=sum(sizes),
        knots=sum(times),
        median_length=float(np.median(sizes)),
        median_knots=float(np.median(times)),
    )
    outputs = []
    if bank:
        from .program import CONDITION

        feature = np.memmap(
            path, dtype=np.float32, mode="r", shape=(sum(sizes), CONDITION)
        )
        out = name.with_suffix(".npz")
        temp = out.with_suffix(".pending")
        with temp.open("wb") as f:
            np.savez(
                f,
                keys=keys,
                sizes=sizes,
                observations=feature,
                knots=times,
                recipe=json.dumps(stamp),
            )
        temp.replace(out)
        outputs.append(out)
        del feature
    path.unlink()
    if archive:
        out = name.with_suffix(".json.gz")
        atomic(out, gzip.compress(encode(programs), mtime=0))
        outputs.append(out)
    if diagnostic:
        out = name.with_suffix(".desc.npz")
        matrix = np.array(desc, np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError("Nonfinite rollout features")
        np.savez_compressed(
            out,
            keys=keys,
            sizes=sizes,
            names=fields,
            x=matrix,
            knots=times,
            recipe=json.dumps(stamp),
        )
        outputs.append(out)
    summary["outputs"] = {p.name: file_hash(p) for p in outputs}
    atomic(name.with_suffix(".receipt.json"), encode(summary))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True)
    a = sub.add_parser("draw")
    a.set_defaults(fn=draw)
    for k in ("embeddings", "checkpoint", "output"):
        a.add_argument(k, type=Path)
    a.add_argument("--batch", type=int, default=384)
    a.add_argument("--seed", type=int, default=971)
    a.add_argument("--device", default="cuda")
    a.add_argument("--steps", type=int, default=24)
    a.add_argument("--guidance", type=float, default=2.0)
    a.add_argument("--brief", type=float, default=0.0)
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--anchor", type=Path)
    a.add_argument("--start", type=int, default=0)
    a = sub.add_parser("compile")
    a.set_defaults(fn=compile_tracks)
    a.add_argument("source", type=Path)
    a.add_argument("destination", type=Path)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--smooth", type=float, default=0.65)
    a.add_argument("--archive", action="store_true")
    a.add_argument("--settle", action="store_true")
    a.add_argument("--diagnostic", action="store_true")
    a.add_argument("--no-bank", dest="bank", action="store_false")
    args = vars(cli.parse_args())
    args.pop("fn")(**args)
