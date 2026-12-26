"""Sample a *program* from text. Paired labels follow the selected program.

The original fine motion attached to a different text query is never used
as supervision for its nearest program. All branches share the same codec.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .captions import corpus
from .kinematics import heading, vec
from .pack import file_hash
from .prepare import load_program
from .program import Program


def probabilities(scores, top=8, temperature=0.03):
    scores = np.asarray(scores, dtype=np.float64)
    if (
        scores.ndim != 2
        or not 0 < top <= scores.shape[1]
        or not np.isfinite(scores).all()
        or temperature < 0
    ):
        raise ValueError("Invalid proposal scores or sampling temperature")
    logits = scores[:, :top]
    if not temperature:
        return np.eye(top)[logits.argmax(-1)]
    z = np.exp((logits - logits.max(-1, keepdims=True)) / temperature)
    return z / z.sum(-1, keepdims=True)


def choose(scores, rng, top=8, temperature=0.03):
    p = probabilities(scores, top, temperature)
    return np.minimum(
        (rng.random((len(p), 1)) > np.cumsum(p, axis=-1)).sum(-1), top - 1
    )


def distribution(candidates, scores, database_size, top=8, temperature=0.03):
    """Exact marginal of a uniform query and a draw from the top-k policy."""
    prob = probabilities(scores, top, temperature)
    if scores.shape != candidates.shape:
        raise ValueError("Different numbers of samples and scores")
    return np.bincount(
        candidates[:, :top].reshape(-1),
        weights=prob.reshape(-1),
        minlength=database_size,
    ) / len(candidates)


def load_rank(path, rows, label="both"):
    with np.load(path, allow_pickle=False) as file:
        if not np.array_equal(file["keys"], [r["key"] for r in rows]):
            raise ValueError("Query list is not in rank-table order")
        return file[label + "_index"], file[label + "_score"]


def policy_mass(rows, table, top=8, temperature=0.03, short=0.5):
    """Prior probability for every paired program under the text sampler."""
    if not 0 <= short <= 1:
        raise ValueError("Invalid mixture")
    result = np.zeros(len(rows))
    for label, rate in (("brief", short), ("both", 1.0 - short)):
        ids, scores = load_rank(table, rows, label)
        if ids.min() < 0 or ids.max() >= len(rows):
            raise ValueError("Invalid training row reference")
        groups = np.array([v["asset"] for v in rows])
        if np.any(groups[ids] == groups[:, None]):
            raise ValueError("Self-retrieval in training")
        result += rate * distribution(ids, scores, len(rows), top, temperature)
    if not np.isclose(result.sum(), 1.0):
        raise ValueError("Probability mass lost")
    return result


def anchor_transform(program: Program, angle=0.0, offset=(0.0, 0.0, 0.0)):
    """Move a performance and its scene together by a planar rigid transform."""
    r = heading(float(angle))
    d = np.asarray(offset, float)
    if d.shape != (3,) or d[1]:
        raise ValueError("Use horizontal translation or change the ground plane")
    val = program.values.copy()
    val[:, :3] = vec(r, val[:, :3]) + d
    val[:, 3] += angle
    val[:, 15:21] = (vec(r, val[:, 15:21].reshape(-1, 2, 3)) + d).reshape(-1, 6)
    bindings = []
    for b in program.bindings:
        if b.get("space", "world") == "actor":
            bindings.append(b.copy())
        else:
            path = np.array(b["track"], dtype=float, copy=True)
            path[:, 1:] = vec(r, path[:, 1:]) + d
            revised = dict(b, track=path.tolist())
            for field in ("orientation", "carrier"):
                if field not in b:
                    continue
                from .interaction import orientation, rotation_track

                frames = np.asarray(b[field])[:, 0]
                revised[field] = rotation_track(
                    frames, r @ orientation(b[field], frames)
                )
            bindings.append(revised)
    tracks = {}
    for key, data in program.tracks.items():
        independent = np.array(data, dtype=float, copy=True)
        if key in ("root", "Lfoot", "Rfoot"):
            independent[:, 1:] = vec(r, independent[:, 1:]) + d
        if key == "body":
            independent[:, 1] += angle
        tracks[key] = independent.tolist()
    return Program(
        program.frames,
        program.times,
        val,
        bindings,
        program.events.copy(),
        program.chart + angle,
        tracks,
    )


class CorpusPolicy:
    """The same offline and runtime proposal distribution. Retrieval is optional."""

    def __init__(self, bank, directory, embeddings):
        self.rows = corpus(directory, "train")
        self.shards = bank["shards"]
        with np.load(embeddings, allow_pickle=False) as z:
            if not np.array_equal(z["keys"], [r["key"] for r in self.rows]):
                raise ValueError("Caption bank mismatch")
            f = z["feature"]
            self.full, self.short = (f[i] for i in z["index"])

    def rank(self, full, short, limit=32, exclude=None):
        a = np.asarray(full, np.float32)
        b = np.asarray(short, np.float32)
        if np.linalg.norm(a) < 1e-6 or np.linalg.norm(b) < 1e-6:
            raise ValueError("Empty embedding")
        # Half-precision cosine scores matching the offline ranking protocol.
        score = (
            (self.full @ a).astype(np.float16).astype(np.float32)
            + (self.short @ b).astype(np.float16).astype(np.float32)
        ) * 0.5
        if exclude is not None:
            score[np.array([r["asset"] == exclude for r in self.rows])] = -np.inf
        if limit > np.isfinite(score).sum() or limit < 1:
            raise ValueError("Too few candidate programs")
        ids = np.argpartition(-score, limit - 1)[:limit]
        ids = ids[np.argsort(-score[ids], kind="stable")]
        return ids, score[ids]

    def program(self, index, detail=False, view=0):
        row = self.rows[index]
        s = self.shards[row["shard"]]
        c = s["clips"][row["clip"]]
        if c["split"] != "train" or row["key"] != c["key"]:
            raise ValueError("The returned motion must come from the training bank")
        return load_program(s, row["clip"], view=view, detail=detail)

    def draft(
        self, text, encoder, seed=0, top=8, temperature=0.03, detail=False, view=0
    ):
        from .language import brief

        feat = encoder.embed([text, brief(text)])
        ids, scores = self.rank(*feat, limit=top)
        j = choose(scores[None], np.random.default_rng(seed), top, temperature)[0]
        k = ids[j]
        return (
            self.program(k, detail=detail, view=view),
            self.rows[k]["key"],
            float(scores[j]),
        )


def main(source, rank, output, top, temperature):
    rows = corpus(source, "train")
    p = policy_mass(rows, rank, top=top, temperature=temperature)
    meta = {
        "train": file_hash(source / "train.json.gz"),
        "scores": file_hash(rank),
        "top": top,
        "temperature": temperature,
        "effective_size": float(1 / np.sum(p * p)),
        "support": int((p > 0).sum()),
        "size": len(rows),
    }
    print(json.dumps(meta), flush=True)
    np.savez_compressed(
        output, keys=[r["key"] for r in rows], prob=p, meta=json.dumps(meta)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "rank", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--top", type=int, default=8)
    cli.add_argument("--temperature", type=float, default=0.03)
    main(**vars(cli.parse_args()))
