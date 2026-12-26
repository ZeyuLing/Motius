"""Assess the domain of *model inputs* independently of the predicted poses.

Features are invariant to translation and global heading. Separate phase,
native-time and support descriptors keep retiming from hiding a domain gap.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from .kinematics import FPS, heading, norm, vec
from .program import CONDITION, condition


def rate95(x):
    r = norm(np.diff(x, axis=0))
    return np.quantile(r, 0.95)


def signal(x):
    v = np.diff(x, axis=0)
    power = np.sum(np.abs(np.fft.rfft(v - v.mean(0), axis=0)) ** 2, axis=(1, 2))
    energy = np.sum(power[np.fft.rfftfreq(len(v), 1 / FPS) >= 5])
    return {
        "speed95": np.quantile(norm(v), 0.95) * FPS,
        "velocity": np.mean(norm(v)) * FPS,
        "acceleration": np.mean(norm(np.diff(v, axis=0))) * FPS**2,
        "jerk": np.mean(norm(np.diff(v, n=2, axis=0))) * FPS**3,
        "high_freq": energy / max(1.0e-7, power.sum()),
    }


def descriptors(c, path):
    """Use only non-optional observations. No names, captions, labels, or padding."""
    n = len(c)
    if n < 4:
        raise ValueError("At least four frames needed")
    root, yaw = path[:, :3], path[:, 3]
    local = c[:, 17:29].reshape(n, 4, 3)
    relative = vec(heading(yaw)[:, None], local)
    hands = relative[:, :2]
    feet = relative[:, 2:] + root[:, None]
    tilt = np.arccos(c[:, 12].clip(-1, 1))
    phase = {
        "span": norm(np.ptp(root[:, ::2], axis=0)),
        "lift": np.ptp(root[:, 1]),
        "root_travel": rate95(root) * (n - 1),
        "arm_travel": rate95(hands) * (n - 1),
        "wrist_lift": np.ptp(hands[..., 1], axis=0).mean(),
        "wrist_width": norm(hands[:, 0] - hands[:, 1]).mean(),
        "foot_travel": rate95(feet) * (n - 1),
        "ankle_lift": np.ptp(feet[..., 1], axis=0).mean(),
        "step_width": norm(feet[:, 0] - feet[:, 1]).mean(),
        "low": (feet[..., 1] < 0.11).mean(),
        "tilt_mean": tilt.mean(),
        "tilt_range": np.ptp(tilt),
    }
    low = np.maximum(feet[1:, :, 1], feet[:-1, :, 1]) < 0.11
    v = norm(np.diff(feet, axis=0)) * FPS
    still = low & (v < 0.08)
    support = {
        "still": still.mean(),
        "double": still.all(-1).mean(),
        "flight": (np.min(feet[..., 1], axis=1) > 0.15).mean(),
        "contact_switch": np.logical_xor(still[:-1], still[1:]).mean() * FPS,
        "height": np.median(root[:, 1]),
        "floor": np.quantile(feet[..., 1], 0.05),
        "cross": norm(local[:, 0] - local[:, 1]).min(),
        "reach": norm(local[:, 2:]).max(),
        "yaw_abs": np.sum(abs(np.diff(yaw))),
        "yaw_net": abs(yaw[-1] - yaw[0]),
    }
    temporal = {
        "duration": (n - 1) / FPS,
        "spin95": np.quantile(abs(np.diff(yaw)), 0.95) * FPS,
    }
    for key, v in (("root", root[:, None]), ("hand", hands), ("foot", feet)):
        for name, value in signal(v).items():
            temporal[key + "_" + name] = value
    return {
        prefix + "_" + k: float(v)
        for prefix, data in (("phase", phase), ("base", support), ("time", temporal))
        for k, v in data.items()
    }


def describe(curves):
    return descriptors(condition(curves), curves[:, :4])


def shift(first, second, splits, reference=None):
    """Grouped cross-fit with fixed scale for marginal Wasserstein distances.

    Inputs must be in matched order. A score near 0.5 does not prove equality.
    """
    first, second = np.asarray(first), np.asarray(second)
    if first.shape != second.shape or first.ndim != 2 or first.shape[0] != len(splits):
        raise ValueError("Expected matched 2D arrays and one split per query")
    ref = second if reference is None else np.asarray(reference)
    predictions = np.zeros((len(first), 2))
    w = np.zeros(first.shape[1])
    for fold in np.unique(splits):
        test = np.asarray(splits) == fold
        if np.all(test):
            raise ValueError("At least two folds required")
        a, b = first[~test], second[~test]
        pooled = np.concatenate((a, b), axis=0)
        direction = (b.mean(0) - a.mean(0)) / pooled.var(0).clip(1e-10)
        center = pooled.mean(0)
        for j, side in enumerate((first, second)):
            signed = (side[test] - center) @ direction * (2 * j - 1)
            predictions[test, j] = (signed > 0) + 0.5 * (signed == 0)
        scale = np.concatenate((a, ref[~test]), axis=0).std(0).clip(1e-5)
        w += (
            test.mean()
            * np.array(
                [
                    wasserstein_distance(u, v)
                    for u, v in zip(first[test].T, second[test].T, strict=True)
                ]
            )
            / scale
        )
    return float(predictions.mean()), float(w.mean()), predictions, w


def read_shard(task):
    shard, view = task
    rows = []
    with np.load(shard["path"]) as z:
        controls = z["views"][:, view, :CONDITION].astype(np.float32)
        path = z["paths"][:, 4 * view : 4 * view + 4]
    for clip in shard["clips"]:
        if clip["skip"]:
            continue
        a = clip["start"]
        s = slice(a, a + clip["size"])
        stats = descriptors(controls[s], path[s])
        rows.append((clip["key"], shard["dataset"], clip["split"], stats))
    return rows


def capture(index, dest, workers, view):
    bank = json.loads(index.read_text())
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = ((s, view) for s in bank["shards"])
        for i, entries in enumerate(pool.map(read_shard, tasks, chunksize=4)):
            rows.extend(entries)
            if i % 500 == 0:
                print("shards", i, "clips", len(rows), flush=True)
    x = np.array([list(r[3].values()) for r in rows], np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Invalid feature bank")
    np.savez_compressed(
        dest,
        x=x,
        keys=[r[0] for r in rows],
        names=list(rows[0][3]),
        source=[r[1] for r in rows],
        split=[r[2] for r in rows],
        view=view,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("index", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--view", type=int, default=0)
    capture(**vars(cli.parse_args()))
