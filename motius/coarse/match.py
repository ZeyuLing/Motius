"""Construct text-conditioned proposal lists, always excluding the query asset."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .captions import corpus
from .pack import file_hash


def load(source, bank, split):
    records = (
        corpus(source, split)
        if split != "query"
        else json.loads((source / "queries.json").read_text())
    )
    with np.load(bank / (split + ".npz"), allow_pickle=False) as z:
        if not np.array_equal(z["keys"], [r["key"] for r in records]):
            raise ValueError("Embeddings and captions are not aligned")
        feature = z["feature"]
        rows = z["index"]
    return records, feature, rows


@torch.no_grad()
def shortlist(
    q1, q2, x1, x2, query_groups, database_groups, batch=512, top=32, weight=0.5
):
    """Combine two cosine similarities while limiting memory to [batch, corpus]."""
    if not (0 <= weight <= 1) or top < 1 or batch <= 0:
        raise ValueError("Invalid retrieval options")
    scores, indices = [], []
    for a in range(0, len(q1), batch):
        s = slice(a, a + batch)
        score = (q1[s] @ x1.T).float()
        score.lerp_((q2[s] @ x2.T).float(), weight)
        score.masked_fill_(query_groups[s, None] == database_groups[None], -torch.inf)
        v, i = score.topk(top)
        scores.append(v.cpu())
        indices.append(i.cpu())
    values = torch.cat(scores)
    if not torch.isfinite(values).all():
        raise ValueError("Insufficient distinct candidate assets")
    return values.numpy(), torch.cat(indices).numpy()


def main(source, bank, output, device, top, batch):
    data, x, idx = load(source, bank, "train")
    database = torch.as_tensor(x, device=device)
    group_ids = {r["asset"]: i for i, r in enumerate(data)}
    unique = torch.as_tensor([group_ids[r["asset"]] for r in data], device=device)
    x1, x2 = database[idx[0]], database[idx[1]]
    output.mkdir(exist_ok=True, parents=True)
    for split in ("query", "test", "valid", "train"):
        if split == "query" and not (source / "queries.json").exists():
            continue
        start = time.monotonic()
        if split == "train":
            queries, q1, q2, group = data, x1, x2, unique
        else:
            queries, y, ix = load(source, bank, split)
            group = torch.as_tensor(
                [group_ids.get(r.get("asset"), -1) for r in queries], device=device
            )
            if (group >= 0).any():
                raise ValueError("Evaluation asset present in training data")
            q1, q2 = (torch.as_tensor(y[o], device=device) for o in ix)
        # Probe retrieval given just the short instruction, and the full caption with a synopsis.
        content = {}
        for label, a, b in (("brief", q2, q2), ("both", q1, q2)):
            v, i = shortlist(a, b, x1, x2, group, unique, batch, top)
            content[label + "_index"] = i.astype(np.int32)
            content[label + "_score"] = v
            print(
                split,
                label,
                len(v),
                float(v[:, 0].mean()),
                float(v[:, -1].mean()),
                "seconds",
                round(time.monotonic() - start, 3),
                flush=True,
            )
        target = output / (split + ".npz")
        np.savez_compressed(
            target,
            **content,
            keys=[r["key"] for r in queries],
            database=file_hash(bank / "train.npz"),
            query=file_hash(bank / (split + ".npz")),
        )
        print(target.name, file_hash(target), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "bank", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--top", type=int, default=32)
    parser.add_argument("--batch", type=int, default=512)
    main(**vars(parser.parse_args()))
