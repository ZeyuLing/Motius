"""Fit a population stance map from an unmodified training bank and its motion index.

Use the same captions for population coverage. There is no mapping from writer
frames to recorded frames and no requirement that the clip durations agree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .api import execution
from .kinematics import Rig, from_six, heading
from .native import digest, encode, lines
from .pack import file_hash
from .program import CONDITION, Program, condition, observed
from .stance import StanceMap


def _selection(bank, rig, limit, seed):
    info = json.loads((bank / "receipt.json").read_bytes())
    recipe = info["recipe"]
    if info["split"] != "train" or not recipe.get("authored") or "stance" in recipe:
        raise ValueError("Expected a raw training bank without stance correction")
    if recipe["rig"] != digest(encode(rig.as_dict())):
        raise ValueError("The bank and motion index use different rigs")
    for name in ("train.npz", "programs.jsonl.gz"):
        if file_hash(bank / name) != info["hashes"][name]:
            raise ValueError(f"Unexpected bank hash for {name}")
    with np.load(bank / "train.npz", allow_pickle=False) as data:
        if str(data["split"]) != "train" or json.loads(str(data["recipe"])) != recipe:
            raise ValueError("Bank metadata differs from its receipt")
        keys = data["keys"].tolist()
    if len(keys) != info["clips"] or not keys or len(set(keys)) != len(keys):
        raise ValueError("Invalid training bank keys")
    if limit is not None:
        if limit < 1:
            raise ValueError("Use a positive sample limit")
        rng = np.random.default_rng(seed)
        selected = set(rng.choice(sorted(keys), min(len(keys), limit), replace=False))
    else:
        selected = set(keys)
    rows = {}
    for key, row in zip(keys, lines(bank / "programs.jsonl.gz"), strict=True):
        if row["key"] != key or not row["asset"]:
            raise ValueError("Training program mismatches observation bank")
        if key in selected:
            rows[key] = row
    return rows, recipe


def _sources(shards, rows):
    # Validate the entire split before reading any motion. Repeated takes of
    # one asset must not be split between training and evaluation.
    tasks = []
    seen = set()
    assets = {r["asset"] for r in rows.values()}
    for shard in shards:
        selected = []
        for j, clip in enumerate(shard["clips"]):
            if clip["skip"]:
                continue
            key = clip["key"]
            if (key in rows or clip["asset"] in assets) and clip["split"] != "train":
                raise ValueError("Evaluation asset in training selection")
            if key in rows:
                if rows[key]["asset"] != clip["asset"] or key in seen:
                    raise ValueError("Mismatched or duplicate training source")
                seen.add(key)
                selected.append((j, clip["start"], clip["size"]))
        if selected:
            tasks.append((shard, selected))
    if seen != set(rows):
        raise ValueError("Selected program missing from training index")
    return tasks


def _references(tasks):
    for shard, selected in tasks:
        path = Path(shard["path"])
        if file_hash(path) != shard["sha256"]:
            raise ValueError(f"Unexpected motion shard hash for {path}")
        with np.load(path, allow_pickle=False) as data:
            rotations = data["views"][:, 0, CONDITION:]
            routes = data["paths"]
            offsets = data["offsets"]
        for j, start, n in selected:
            if start < 0 or n < 2 or start + n > min(len(routes), len(rotations)):
                raise ValueError("Invalid motion boundaries")
            track = routes[start : start + n]
            q = rotations[start : start + n].astype("f").reshape(n, 24, 6)
            world = heading(track[:, 3])[:, None] @ from_six(q)
            yield observed(world, track[:, -3:], offsets[j])


def _observations(bank, selected):
    """Stream selected observations with bounded memory, including zipped banks."""
    with np.load(bank / "train.npz", allow_pickle=False) as data:
        keys, sizes = data["keys"].tolist(), data["sizes"]
    if sizes.shape != (len(keys),) or sizes.dtype.kind not in "iu" or np.any(sizes < 1):
        raise ValueError("Invalid program lengths")
    with ZipFile(bank / "train.npz") as archive, archive.open("observations.npy") as f:
        fmt = np.lib.format
        version = fmt.read_magic(f)
        header = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}
        if version not in header:
            raise ValueError("Unsupported observation format")
        shape, fortran, dtype = header[version](f)
        if fortran or dtype != np.float32 or shape != (int(sizes.sum()), CONDITION):
            raise ValueError("Invalid observation layout")
        start = f.tell()
        for key, size in zip(keys, sizes, strict=True):
            n = int(size) * CONDITION * dtype.itemsize
            if key in selected:
                f.seek(start)
                value = f.read(n)
                row = selected[key]
                if (
                    len(value) != n
                    or hashlib.sha256(value).hexdigest() != row["observation_sha"]
                ):
                    raise ValueError(f"Unexpected observations for {key}")
                yield row, np.frombuffer(value, dtype).reshape(-1, CONDITION)
            start += n


def _drafts(bank, rows, recipe, rig, stats):
    options = {k: recipe[k] for k in ("authored", "hip_drop", "literal")}
    for row, stored in _observations(bank, rows):
        p = Program.from_dict(row["program"])
        curves, staged, _ = execution(p, rig, **options)
        # The archived bytes are checked exactly. CPU math libraries may differ
        # in the last bits of the repeated float32 interpolation and velocities.
        x = condition(staged)
        if x.shape != stored.shape or not np.allclose(x, stored, rtol=2e-6, atol=1e-5):
            raise ValueError(f"Program replay differs for {row['key']}")
        delta = float(np.max(np.abs(x - stored)))
        stats["max_error"] = max(stats["max_error"], delta)
        stats["exact"] += int(np.array_equal(x, stored))
        yield curves[:, :21].copy()


def fit(bank, index, *, limit=1000, seed=42):
    """Fit on training observations only. Return a map and its provenance."""
    manifest = json.loads(Path(index).read_bytes())
    rig = Rig(**manifest["rig"])
    bank = Path(bank)
    rows, recipe = _selection(bank, rig, limit, seed)
    tasks = _sources(manifest["shards"], rows)
    stats = {"max_error": 0.0, "exact": 0}
    model = StanceMap.fit(
        _drafts(bank, rows, recipe, rig, stats), _references(tasks), rig, stabilize=True
    )
    return model, {
        "index": file_hash(index),
        "receipt": file_hash(bank / "receipt.json"),
        "selection": digest(encode(sorted(rows))),
        "clips": len(rows),
        "shards": len(tasks),
        "seed": seed,
        "limit": limit,
        "version": model.version,
        "replay": stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()
    if a.output.exists():
        parser.error("Choose an unused output path")
    model, report = fit(a.bank, a.index, limit=a.limit, seed=a.seed)
    with a.output.open("x", encoding="utf-8") as f:
        f.write(encode(model.identity()) + "\n")
    print(encode(dict(report, sha256=file_hash(a.output))))


if __name__ == "__main__":
    main()
