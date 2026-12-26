"""Fixed-size coordinates for a continuous text-to-program prior.

The latent lives only inside the program author. The interface to the
full-body flow remains the editable program and rendered [time,63] curves.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .captions import corpus
from .kinematics import FPS, angles, from_six, heading, tr, vec
from .pack import file_hash
from .program import Program, condition, interpolate

LENGTH = 64
CHANNELS = (
    29  # root height, two displacement components, turn, 2 axes, tips, log duration
)


def resample(v, length):
    z = np.linspace(0.0, len(v) - 1, length)
    i = np.floor(z).astype(int)
    j = np.minimum(i + 1, len(v) - 1)
    return v[i] + (v[j] - v[i]) * (z - i)[:, None]


def code(features, root, length=LENGTH):
    """Carry horizontal increments in the previous heading frame."""
    n = len(root)
    if n < 2 or len(features) != n or features.shape[1] < 29 or root.shape[1] != 4:
        raise ValueError("Invalid program feature stream")
    path = resample(root, length)
    dyaw = np.diff(path[:, 3])
    diff = vec(tr(heading(path[:-1, 3])), np.diff(path[:, :3], axis=0))
    return np.column_stack(
        [
            path[:, 1],
            np.vstack([diff[0], diff])[:, ::2],
            np.r_[dyaw[0], dyaw],
            resample(features[:, 5:29], length),
            np.full(length, np.log(n / FPS)),
        ]
    ).astype(np.float32)


def encode_program(program):
    c = program.execute()
    return code(condition(c), c[:, :4])


def decode(z, frames=None, smooth=0.0, stride=6, tolerance=0.025):
    """Decode code coordinates into sparse, editable, hip-centred tracks."""
    if z.shape != (LENGTH, CHANNELS) or not np.isfinite(z).all():
        raise ValueError("Invalid sketch code")
    raw = np.array(z, dtype=float)
    n = int(
        np.clip(
            np.rint(FPS * np.exp(float(raw[:, -1].mean().clip(-2.0, 5.0)))), 12, 750
        )
    )
    if frames is not None:
        n = int(frames)
    if n < 2:
        raise ValueError("Need two or more output frames")
    if smooth:
        raw = gaussian_filter1d(raw, smooth, axis=0, mode="nearest")
    yaw = np.r_[0.0, np.cumsum(raw[1:, 3])]
    dx = np.column_stack((raw[1:, 1], np.zeros(LENGTH - 1), raw[1:, 2]))
    path = np.vstack((np.zeros(3), np.cumsum(vec(heading(yaw[:-1]), dx), axis=0)))
    path[:, 1] = raw[:, 0]
    _, tilt, roll = angles(from_six(raw[:, 4:10]))
    twist, pitch, lean = angles(from_six(raw[:, 10:16]))
    feet = path[:, None] + vec(
        heading(yaw)[:, None], raw[:, 22:28].reshape(LENGTH, 2, 3)
    )
    src = np.column_stack(
        (
            path,
            yaw,
            pitch,
            twist,
            tilt,
            lean,
            roll,
            raw[:, 16:22],
            feet.reshape(LENGTH, 6),
        )
    )
    values = interpolate(np.linspace(0.0, n - 1, LENGTH), src, np.arange(n))
    return Program.fit(values, stride=stride, detail=False, tolerance=tolerance)


def extract_one(task):
    indices, shard = task
    if not indices:
        return []
    out = []
    with np.load(shard["path"], allow_pickle=False) as z:
        x = z["views"][:, 0, :29].astype(np.float32)
        path = z["paths"][:, :4]
    for i, j, uid in indices:
        clip = shard["clips"][j]
        if clip["key"] != uid or clip["skip"]:
            raise ValueError("Mismatched caption")
        a = clip["start"]
        s = slice(a, a + clip["size"])
        out.append((i, code(x[s], path[s])))
    return out


def extract(index, source, output, workers=6):
    meta = json.loads(index.read_text())
    output.mkdir(exist_ok=True, parents=True)
    for split in ("test", "valid", "train"):
        rows = corpus(source, split)
        if not rows:
            continue
        shards = meta["shards"]
        tasks = [[] for _ in shards]
        for i, r in enumerate(rows):
            if r["split"] != split:
                raise ValueError("Wrong caption split")
            tasks[r["shard"]].append((i, r["clip"], r["key"]))
        buf = np.full((len(rows), LENGTH, CHANNELS), np.nan, dtype=np.float32)
        with ProcessPoolExecutor(workers) as pool:
            for records in pool.map(
                extract_one, zip(tasks, shards, strict=True), chunksize=6
            ):
                for j, z in records:
                    buf[j] = z
        if not np.isfinite(buf).all():
            raise ValueError("Uncovered program")
        path = output / (split + ".npz")
        np.savez(
            path,
            sketches=buf,
            keys=[r["key"] for r in rows],
            index=file_hash(index),
            captions=file_hash(source / (split + ".json.gz")),
        )
        print(
            split,
            buf.shape,
            file_hash(path),
            "motion range",
            buf.min(),
            buf.max(),
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("index", "source", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--workers", type=int, default=6)
    extract(**vars(cli.parse_args()))
