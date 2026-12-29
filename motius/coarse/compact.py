"""Build one lossless training file from independent native writer shards.

Each source directory is the output of native.build for the train split.
Keep the source directories for editing and replay. The compact file only
contains the tensors used in training and their provenance.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from .flow import OPTIONAL
from .pack import file_hash
from .program import CONDITION

LAYOUT = "motius-shared-v1"


def rows(table, index):
    """Gather first. Zero-extend only the current mini-batch on the device."""
    x = table[index]
    return (
        torch.nn.functional.pad(x, (0, CONDITION - OPTIONAL))
        if x.shape[-1] == OPTIONAL
        else x
    )


def _read(folder, recipe):
    receipt = folder / "receipt.json"
    meta = json.loads(receipt.read_bytes())
    if meta["split"] != "train" or meta["recipe"] != recipe or meta["clips"] < 1:
        raise ValueError(f"Only compatible training banks can be combined at {folder}")
    bank = folder / "train.npz"
    log = folder / "programs.jsonl.gz"
    for path in (bank, log):
        if file_hash(path) != meta["hashes"][path.name]:
            raise ValueError(f"Modified writer output at {path}")
    with np.load(bank, allow_pickle=False) as f:
        if str(f["split"]) != "train" or json.loads(str(f["recipe"])) != recipe:
            raise ValueError(f"Inconsistent recipe at {bank}")
        names, sizes, knots = f["keys"], f["sizes"], f["knots"]
        if (
            names.shape != (meta["clips"],)
            or names.dtype.kind != "U"
            or sizes.shape != names.shape
            or sizes.dtype.kind not in "iu"
            or (sizes < 3).any()
            or knots.shape != names.shape
            or knots.dtype.kind not in "iu"
            or (knots < 1).any()
            or sum(map(int, sizes)) != meta["frames"]
        ):
            raise ValueError(f"Inconsistent clip metadata at {bank}")
        x, g = f["observations"], f["ground"]
    n = meta["frames"]
    if (
        x.dtype != np.float32
        or x.shape != (n, CONDITION)
        or not np.isfinite(x).all()
        or g.dtype != np.float32
        or g.shape != (n, 4)
        or not np.isfinite(g).all()
        or not np.allclose(np.linalg.norm(g[:, 1:], axis=-1), 1.0, atol=1.0e-5)
    ):
        raise ValueError(f"Invalid training tensors at {bank}")
    if x[:, OPTIONAL:].view(np.uint32).any():
        raise ValueError("Explicit detail channels require the full draft bank")
    start = 0
    with gzip.open(log, "rt", encoding="utf-8") as stream:
        for key, length, line in zip(names, sizes, stream, strict=True):
            item = json.loads(line)
            stop = start + int(length)
            if (
                not key
                or item["key"] != key
                or not item["asset"]
                or hashlib.sha256(np.ascontiguousarray(x[start:stop])).hexdigest()
                != item["observation_sha"]
            ):
                raise ValueError(f"Inconsistent program or observation for {key}")
            start = stop
    return names, sizes, knots, x[:, :OPTIONAL], g, file_hash(receipt)


def build(folders, output):
    """Verify and append shards in input order, holding only one full shard."""
    folders = [Path(folder) for folder in folders]
    if not folders:
        raise ValueError("Provide at least one native training bank")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    recipe = json.loads((folders[0] / "receipt.json").read_bytes())["recipe"]
    if not isinstance(recipe, dict) or not recipe:
        raise ValueError("Missing writer recipe")
    output.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    sizes = []
    knots = []
    receipts = []
    known = set()
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        with (stage / "x").open("wb") as samples, (stage / "g").open("wb") as planes:
            for folder in folders:
                names, duration, count, x, g, sig = _read(folder, recipe)
                unique = set(names.tolist())
                if len(unique) != len(names) or known.intersection(unique):
                    raise ValueError("Duplicate training key")
                known.update(unique)
                keys.extend(names.tolist())
                sizes.extend(duration.tolist())
                knots.extend(count.tolist())
                receipts.append(sig)
                np.ascontiguousarray(x).tofile(samples)
                np.ascontiguousarray(g).tofile(planes)
                del x, g
        n = sum(sizes)
        shared = np.memmap(stage / "x", dtype=np.float32, mode="r", shape=(n, OPTIONAL))
        ground = np.memmap(stage / "g", dtype=np.float32, mode="r", shape=(n, 4))
        target = stage / "compact.npz"
        np.savez(
            target,
            layout=LAYOUT,
            split="train",
            keys=keys,
            sizes=sizes,
            knots=knots,
            shared=shared,
            ground=ground,
            receipts=receipts,
            recipe=json.dumps(recipe, sort_keys=True, allow_nan=False),
        )
        del shared, ground
        # Link a finished file only. Concurrent writers cannot overwrite a bank.
        os.link(target, output)
    return {
        "clips": len(keys),
        "frames": n,
        "shards": len(folders),
        "sha256": file_hash(output),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("banks", nargs="+", type=Path)
    opts = parser.parse_args()
    print(json.dumps(build(opts.banks, opts.output), sort_keys=True))


if __name__ == "__main__":
    main()
