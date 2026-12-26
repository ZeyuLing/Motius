"""Compare two program distributions without fitting a motion evaluator.

Use held-out groups for both sides of a paired two-sample test. The bootstrap
resamples groups of already scored predictions. Its interval quantifies
evaluation-set variation conditional on the fitted classifiers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from .pack import atomic, encode, file_hash


def prediction(a, b, groups, seed=1187, folds=5, features=128):
    """Cross-fitted balanced accuracy with a linear and a nonlinear probe.

    The input is two arrays [experiments,features] in matched order. Cross
    validation groups are shared by a pair and all dependent examples.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    groups = np.asarray(groups)
    if (
        a.ndim != 2
        or a.shape != b.shape
        or not a.shape[1]
        or groups.shape != (len(a),)
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Expected matched finite matrices and a group per row")
    unique, gi = np.unique(groups, return_inverse=True)
    if len(unique) < 2 or folds < 2 or features < 1:
        raise ValueError("Need multiple groups and a positive feature count")
    rng = np.random.default_rng(seed)
    folds = min(len(unique), folds)
    split = rng.permutation(len(unique))[gi] % folds
    result = np.empty((len(a), 2, 2))
    for i in range(folds):
        select = split == i
        train = np.concatenate([a[~select], b[~select]])
        test = np.concatenate([a[select], b[select]])
        mid = np.median(train, axis=0)
        scale = np.maximum(
            np.median(np.abs(train - mid), axis=0), train.std(axis=0) * 0.12
        ).clip(1.0e-7)
        x = np.arcsinh((train - mid) / scale)
        y = np.arcsinh((test - mid) / scale)
        m = x.mean(0)
        s = x.std(0).clip(0.05)
        x, y = (x - m) / s, (y - m) / s
        w = rng.normal(size=(x.shape[1], features)) / np.sqrt(x.shape[1])
        bias = rng.uniform(0, 2 * np.pi, size=features)
        for j in range(2):
            if j:
                # RBF features are drawn independently of the held-out groups.
                x = np.cos(x @ w + bias)
                y = np.cos(y @ w + bias)
                m = x.mean(0)
                s = x.std(0).clip(0.05)
                x, y = (x - m) / s, (y - m) / s
            label = np.repeat([-1.0, 1.0], len(x) // 2)
            beta = np.linalg.solve(
                x.T @ x + np.eye(x.shape[1]) * 0.12 * len(x), x.T @ label
            )
            if np.linalg.norm(beta) < 1.0e-10:
                result[select, j] = 0.5
            else:
                signed = (y @ beta).reshape(2, -1).T * np.array([-1.0, 1.0])
                result[select, j] = (signed > 0) + 0.5 * (signed == 0)
    return result


def interval(score, groups, seed=51, repeats=1000):
    """Group bootstrap for clip-averaged predictions or paired differences."""
    rng = np.random.default_rng(seed)
    unique, ix = np.unique(groups, return_inverse=True)
    values = np.asarray(score, dtype=float)
    count = np.bincount(ix)
    total = np.bincount(ix, weights=values)
    estimates = []
    for start in range(0, repeats, 40):
        rows = rng.integers(len(unique), size=(min(repeats - start, 40), len(unique)))
        estimates.extend(total[rows].sum(1) / count[rows].sum(1))
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high)}


def compare(first, second, groups, reference, fields, seed=1187, folds=5):
    first, second = np.asarray(first, float), np.asarray(second, float)
    reference = np.asarray(reference, float)
    if (
        reference.ndim != 2
        or reference.shape[1] != len(fields)
        or not len(reference)
        or not np.isfinite(reference).all()
        or first.ndim != 2
        or first.shape[1] != len(fields)
    ):
        raise ValueError(
            "Supply fixed reference observations with the same feature order"
        )
    pred = prediction(first, second, groups, seed=seed, folds=folds)
    # One denominator for every competing sampler. Compute on the designated
    # reference partition once, without adapting it to the proposal.
    scale = reference.std(0).clip(0.01)
    w = (
        np.array(
            [wasserstein_distance(u, v) for u, v in zip(first.T, second.T, strict=True)]
        )
        / scale
    )
    distance = np.abs(first - second) / scale
    d = distance.clip(0, 8).mean(1)
    out = {
        "pairs": len(first),
        "groups": len(np.unique(groups)),
        "linear": interval(pred[:, 0].mean(1), groups),
        "nonlinear": interval(pred[:, 1].mean(1), groups),
        "w1": float(w.mean()),
        "fields": dict(zip(map(str, fields), w.tolist(), strict=True)),
        "paired_distance": interval(d, groups),
    }
    for prefix in ("phase_", "time_", "base_"):
        keep = [str(k).startswith(prefix) for k in fields]
        if any(keep):
            out[prefix + "w1"] = float(w[keep].mean())
    return out


def load(path):
    with np.load(path, allow_pickle=False) as z:
        keys = z["keys"].tolist()
        if len(keys) != len(set(keys)) or len(keys) != len(z["x"]):
            raise ValueError("Duplicate or missing observations")
        return keys, z["x"], z["names"].tolist()


def main(first, second, reference, groups, dest, seed):
    ids, a, names = load(first)
    keys, b, fields = load(second)
    _, ref, labels = load(reference)
    if set(keys) != set(ids) or fields != names or names != labels:
        raise ValueError("Expected the same query IDs and feature names")
    table = dict(zip(keys, b, strict=True))
    y = np.asarray([table[k] for k in ids])
    split = json.loads(groups.read_text())
    result = compare(a, y, [split[k] for k in ids], ref, names, seed=seed)
    result["files"] = {
        k: file_hash(p)
        for k, p in zip(
            ("first", "second", "reference", "groups"),
            (first, second, reference, groups),
            strict=True,
        )
    }
    result["seed"] = seed
    print(json.dumps({k: v for k, v in result.items() if k != "fields"}))
    dest.parent.mkdir(parents=True, exist_ok=True)
    atomic(dest, encode(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("first", "second", "reference", "groups", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--seed", type=int, default=1187)
    main(**vars(parser.parse_args()))
