"""Build executable programs, frame-aligned flow targets and disjoint split indexes."""

from __future__ import annotations

import argparse
import io
import json
import time
from concurrent import futures
from pathlib import Path

import numpy as np

from .kinematics import (
    BODY73,
    EXTRA73,
    TIPS,
    Rig,
    fk,
    heading,
    indices,
    norm,
    quat_matrix,
    six,
    to_global,
    tr,
)
from .pack import atomic, digest, encode, file_hash, fingerprint
from .program import CONDITION, Program, condition, observed, positions

VIEWS = ((5, 0.026), (9, 0.064))
BOUNDS = ((0.018, 4.0), (0.04, 8.0))
STRIDE = CONDITION + 24 * 6
VERSION = "paired-tracks-v1"


def shape_program(q, root, b, body_index, *, bounded=False):
    """Compile both temporal resolutions. Fingers never enter the condition."""
    world = to_global(quat_matrix(q[:, body_index]))
    data = observed(world, root, b)
    reference = fk(world, b, root)[:, TIPS]
    views, path, keys, frames, metrics = [], [], [], [], []
    for i, (stride, tolerance) in enumerate(VIEWS):
        if bounded:
            from .keyframes import bounded_program

            position, angle = BOUNDS[i]
            program = bounded_program(data, position=position, angle=angle)
        else:
            program = Program.fit(data, stride=stride, tolerance=tolerance)
        values = program.execute()
        x = condition(values)
        target = six(tr(heading(values[:, 3]))[:, None] @ world).reshape(len(q), 144)
        views.append(np.column_stack((x, target)))
        path.append(values[:, :4])
        keys.append(program.values)
        frames.append(program.times)
        err = norm(positions(values) - reference)
        metrics.append(
            [
                len(program.times),
                round(float(err.mean()) * 1000, 3),
                round(float(err.max()) * 1000, 3),
            ]
        )
    return (
        np.stack(views, 1),
        np.stack(path, 1),
        np.concatenate(keys),
        np.concatenate(frames),
        metrics,
    )


def signature(q, root):
    # Quaternion sign is immaterial. Round only the grouping signature.
    rep = np.rint(np.abs(q[:, 1:].astype(np.float32)) * 500).astype("<i2")
    displacement = np.rint(np.diff(root, axis=0) * 100).astype("<i2")
    return digest(rep.tobytes() + displacement.tobytes())[:32]


def convert_arrays(data, *, bounded=False):
    q, root, b = data["q"], data["root"], data["offsets"]
    names, parents, sizes = data["names"].tolist(), data["parents"], data["sizes"]
    body_index = indices(names, parents)
    full = len(names) == 73
    if full and not np.array_equal(body_index, BODY73):
        raise ValueError("Incorrect full skeleton ordering")
    raw = json.loads(data["records"].tobytes())
    clips, views, paths, knots, times = [], [], [], [], []
    start = 0
    for j, (entry, size) in enumerate(zip(raw, sizes, strict=True)):
        n = int(size)
        take = slice(start, start + n)
        x = root[take].copy()
        x[:, ::2] -= x[0, ::2].copy()
        speed = float(norm(np.diff(x, axis=0)).max(initial=0) * 30)
        skip = "short" if n < 8 else "root_jump" if speed > 45 else ""
        # Reject discontinuous trajectories before differentiation or float16
        # encoding. Keep the source frame indices valid for all subsequent clips.
        if skip:
            a = np.zeros((n, len(VIEWS), STRIDE), np.float32)
            r = np.zeros((n, len(VIEWS), 4), np.float32)
            k = np.empty((0, 63), np.float32)
            t = np.empty(0, np.int32)
            metrics = [[0, None, None] for _ in VIEWS]
        else:
            a, r, k, t, metrics = shape_program(
                q[take], x, b[j, body_index], body_index, bounded=bounded
            )
        views.append(a)
        paths.append(np.column_stack((r.reshape(n, -1), x)))
        knots.append(k)
        times.append(t)
        if not np.isfinite(a).all() or np.abs(a).max() > 60000:
            raise ValueError(f"Ill-conditioned sample {entry['key']}")
        clips.append(
            {
                "key": entry["key"],
                "asset": entry["asset"],
                "project": entry["project"],
                "caption": bool(entry["text"]),
                "start": start,
                "size": n,
                "full": full,
                "skip": skip,
                "signature": entry["key"]
                if skip
                else signature(q[take][:, body_index], x),
                "codec": metrics,
            }
        )
        start += n
    if start != len(q):
        raise ValueError("Motion boundaries do not cover frame bank")
    arrays = {
        "views": np.concatenate(views).astype(np.float16),
        "paths": np.concatenate(paths).astype(np.float32),
        "values": np.concatenate(knots).astype(np.float32),
        "times": np.concatenate(times).astype(np.int32),
        "offsets": b[:, body_index],
    }
    if full:
        arrays["extra"] = (
            six(quat_matrix(q[:, EXTRA73])).reshape(len(q), -1).astype(np.float16)
        )
    return arrays, clips


def compile_shard(args):
    root, entry, version, bounded = args
    source = Path(entry["cache"])
    uid = fingerprint(version + entry["receipt"]["sha256"])
    output = root / uid[:2] / (uid + ".npz")
    receipt = output.with_suffix(".json")
    if receipt.exists():
        info = json.loads(receipt.read_text())
        if (
            output.exists()
            and info["sha256"] == file_hash(output)
            and info["input_sha256"] == entry["receipt"]["sha256"]
        ):
            return info
    if file_hash(source) != entry["receipt"]["sha256"]:
        raise OSError(f"Unexpected source cache {source}")
    with np.load(source, allow_pickle=False) as data:
        arrays, clips = convert_arrays(data, bounded=bounded)
    f = io.BytesIO()
    np.savez(f, **arrays)
    payload = f.getvalue()
    info = {
        "input_sha256": entry["receipt"]["sha256"],
        "sha256": digest(payload),
        "path": str(output),
        "clips": clips,
        "bytes": len(payload),
    }
    atomic(output, payload)
    if file_hash(output) != info["sha256"]:
        raise OSError("File mismatch after writing " + str(output))
    atomic(receipt, encode(info))
    return info


def partition(shards):
    """Protect official tests first. Hold out whole assets for train-only datasets."""
    has_val = {s["dataset"] for s in shards if s["source_split"] != "train"}
    ranks = {"train": 0, "valid": 1, "test": 2}
    groups = {}
    for shard in shards:
        for c in shard["clips"]:
            split = shard["source_split"]
            if shard["dataset"] not in has_val:
                bucket = int(c["asset"][:8], 16) % 100
                split = "test" if bucket < 5 else "valid" if bucket < 10 else "train"
            groups[c["asset"]] = max(groups.get(c["asset"], 0), ranks[split])
    counts = {}
    # If an identical body appears under another asset, keep only the copy
    # on the most protected split. Prefer full supervision for ties.
    order = sorted(
        (
            (groups[c["asset"]], c["full"], shard["dataset"], c["key"], i, j)
            for i, shard in enumerate(shards)
            for j, c in enumerate(shard["clips"])
        ),
        reverse=True,
    )
    seen = set()
    for rank, _, dataset, _, i, j in order:
        c = shards[i]["clips"][j]
        if not c["skip"] and (c["signature"] in seen or c["key"] in seen):
            c["skip"] = "duplicate"
        if not c["skip"]:
            seen.update((c["signature"], c["key"]))
        c["split"] = ("train", "valid", "test")[rank]
        if c["skip"]:
            c["split"] = "skip"
        record = counts.setdefault(dataset + "/" + (c["skip"] or c["split"]), [0, 0, 0])
        record[0] += 1
        record[1] += c["size"]
        record[2] += int(c["caption"])
    return counts


def build(ready, bank, index, workers=8, rig_file=None, bounded=False):
    started = time.monotonic()
    data = json.loads(ready.read_text())
    bank = bank.resolve()
    bank.mkdir(parents=True, exist_ok=True)
    inputs = data["rows"]
    if rig_file:
        rig = Rig(**json.loads(Path(rig_file).read_text()))
    else:
        rig_row = next(
            (
                s
                for s in inputs
                if s["receipt"]["joints"] == 73 and s["split"] == "train"
            ),
            None,
        )
        if rig_row is None:
            raise ValueError(
                "Provide the fixed Vicon73 output skeleton with --rig-file for body-only data"
            )
        with np.load(rig_row["cache"]) as z:
            rig = Rig(z["names"].tolist(), z["parents"], z["offsets"][0])
    views = (
        [{"position": position, "angle": angle} for position, angle in BOUNDS]
        if bounded
        else VIEWS
    )
    version = fingerprint(
        VERSION
        + str(views)
        + "".join(
            file_hash(Path(__file__).with_name(f))
            for f in (
                "prepare.py",
                "program.py",
                "kinematics.py",
                *(["keyframes.py"] if bounded else []),
            )
        )
    )
    shards = []
    with futures.ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = ((bank, r, version, bounded) for r in inputs)
        for i, info in enumerate(pool.map(compile_shard, tasks)):
            row = inputs[i]
            shards.append(
                dict(
                    dataset=row["dataset"],
                    source_split=row["split"],
                    cache=row["cache"],
                    **info,
                )
            )
            if i % 200 == 0 or i + 1 == len(inputs):
                print(
                    "compiled",
                    i + 1,
                    len(inputs),
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
    counts = partition(shards)
    print(json.dumps(counts, indent=1), flush=True)
    atomic(
        index,
        encode(
            {
                "version": version,
                "ready_sha256": file_hash(ready),
                "views": views,
                "rig": rig.as_dict(),
                "shards": shards,
                "summary": counts,
            }
        ),
    )
    print(
        "index",
        index,
        file_hash(index),
        "elapsed",
        round(time.monotonic() - started, 3),
        flush=True,
    )


def load_program(shard, clip_index, view=0, detail=False):
    record = shard["clips"][clip_index]
    if record["skip"]:
        raise ValueError("Skipped source has no training program")
    first = sum(v[0] for c in shard["clips"][:clip_index] for v in c["codec"])
    first += sum(v[0] for v in record["codec"][:view])
    interval = slice(first, first + record["codec"][view][0])
    with np.load(shard["path"], allow_pickle=False) as d:
        return Program(
            record["size"],
            d["times"][interval],
            d["values"][interval, : None if detail else 21],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ready", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rig-file", type=Path)
    parser.add_argument(
        "--bounded",
        action="store_true",
        help="Select knots using decoded world-space errors",
    )
    build(**vars(parser.parse_args()))
