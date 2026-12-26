"""Offline caption embeddings for sampling executable programs.

These vectors index the text corpus. The motion refiner never consumes text.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .captions import clean, corpus
from .pack import atomic, encode, file_hash


def brief(text):
    """Extract the action sentence from existing descriptions with a process section."""
    import re

    s = clean(text)
    return (
        re.split(
            r"(具体流程|具体表现|动作流程|动作过程|具体动作如下|动作细节|动作描述)", s
        )[0].rstrip(" ，。：；、.,;:")
        or s
    )


class Encoder:
    def __init__(self, path, device="cuda"):
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, padding_side="right"
        )
        self.tokenizer.padding_side = "right"
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = (
            AutoModel.from_pretrained(
                path,
                local_files_only=True,
                torch_dtype=dtype,
                attn_implementation="sdpa",
            )
            .to(self.device)
            .eval()
        )
        self.width = self.model.config.hidden_size

    @torch.inference_mode()
    def embed(self, texts, max_tokens=128, max_batch=256, max_total=8192):
        if not texts or min(max_total, max_tokens, max_batch) <= 0:
            raise ValueError("No captions or invalid batch")
        tokenizer = self.tokenizer
        token_ids = tokenizer(
            list(texts),
            truncation=True,
            max_length=max_tokens,
            padding=False,
            return_attention_mask=False,
        )["input_ids"]
        lengths = np.array(list(map(len, token_ids)))
        if lengths.min() < 1 or lengths.max() > max_total:
            raise ValueError("Invalid tokenized length")
        order = np.argsort(lengths, kind="stable")
        result = np.empty((len(texts), self.width), dtype=np.float16)
        done = 0
        start = time.monotonic()
        batches = 0
        while done < len(order):
            take = min(len(order) - done, max_batch)
            while take * lengths[order[done + take - 1]] > max_total:
                take = max(1, int(max_total // lengths[order[done + take - 1]]))
            ids = order[done : done + take]
            length = int(lengths[ids[-1]])
            x = np.full((take, length), tokenizer.pad_token_id, dtype=np.int64)
            for i, j in enumerate(ids):
                x[i, : lengths[j]] = token_ids[j]
            # Causal attention and right padding: the last valid output never sees padding.
            feat = self.model(
                input_ids=torch.as_tensor(x, device=self.device), use_cache=False
            ).last_hidden_state
            pooled = feat[
                torch.arange(take, device=self.device),
                torch.as_tensor(lengths[ids] - 1, device=self.device),
            ]
            result[ids] = F.normalize(pooled.float(), dim=-1).cpu().numpy()
            done += take
            batches += 1
            if batches % 50 == 0 or done == len(order) or batches == 1:
                print(
                    "embedded",
                    done,
                    len(order),
                    "length",
                    length,
                    "sec",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        if not np.isfinite(result).all():
            raise FloatingPointError("Invalid text embedding")
        return result


def precompute(
    source, encoder, destination, queries=None, device="cuda", batch_size=256
):
    engine = Encoder(encoder, device)
    start = time.monotonic()
    destination.mkdir(parents=True, exist_ok=True)
    info = {}
    for split in ("test", "valid", "train", "query"):
        if split == "query" and not queries:
            continue
        source_file = source / (split + ".json.gz") if split != "query" else queries
        records = (
            corpus(source, split)
            if split != "query"
            else json.loads(queries.read_text())
        )
        texts = [r["motion"] for r in records]
        if not texts or not all(isinstance(t, str) and t.strip() for t in texts):
            raise ValueError("Empty caption fields")
        pool = [*texts, *map(brief, texts)]
        unique = list(dict.fromkeys(pool))
        pos = {s: i for i, s in enumerate(unique)}
        out = destination / (split + ".npz")
        stamp = file_hash(source_file)
        print(split, stamp, len(texts), len(unique), flush=True)
        if out.exists():
            with np.load(out, allow_pickle=False) as z:
                if z["source"].item() != stamp or not np.array_equal(
                    z["keys"], [r["key"] for r in records]
                ):
                    raise ValueError("Stale embedding bank")
        else:
            features = engine.embed(unique, max_batch=batch_size)
            if not info:
                a = engine.embed(unique[:4], max_batch=1)
                cosine = np.sum(a.astype(np.float32) * features[:4], axis=-1)
                print("padding cosine", cosine)
                if cosine.min() < 0.995:
                    raise ValueError("Padding changed caption semantics")
            inds = np.array([pos[s] for s in pool], dtype=np.int32).reshape(2, -1)
            with out.with_suffix(".tmp").open("wb") as f:
                np.savez(
                    f,
                    keys=[r["key"] for r in records],
                    source=stamp,
                    feature=features,
                    index=inds,
                )
            out.with_suffix(".tmp").replace(out)
        info[split] = {
            "sha256": file_hash(out),
            "captions": len(records),
            "unique": len(unique),
            "input": stamp,
        }
        print(
            out.name,
            info[split],
            "seconds",
            round(time.monotonic() - start, 2),
            flush=True,
        )
    atomic(destination / "embedding.json", encode(info))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("encoder", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--queries", type=Path)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--batch-size", type=int, default=256)
    precompute(**vars(cli.parse_args()))
