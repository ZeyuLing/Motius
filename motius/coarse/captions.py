"""Caption side of the compiler. Preserve provenance without using filenames as text."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags, load_npz, save_npz

from .pack import atomic, encode, file_hash
from .prepare import load_program


def clean(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s))).strip()


def fields(text):
    """Normalize structured captions and their Markdown serialization."""
    sections = {}
    doc = text.get("structure_markdown_format", "")
    chunks = re.split(r"(?:^|\n)\s*#+\s*(structure_\w+)\s*(?:\n|$)", doc)
    for k, v in zip(chunks[1::2], chunks[2::2]):
        sections[k] = clean(v)
    for k, v in text.items():
        if k != "structure_markdown_format" and clean(v):
            sections[k] = clean(v)
    motion = (
        sections.get("structure_core_motion")
        or sections.get("merged_description")
        or ""
    )
    if not motion:
        return None
    return {
        "motion": motion,
        "constraint": sections.get("structure_constraint", ""),
        "scene": sections.get("structure_env", ""),
    }


def scan(task):
    i, shard = task
    if not any(c["caption"] for c in shard["clips"]):
        return []
    with np.load(shard["cache"], allow_pickle=False) as z:
        records = json.loads(z["records"].tobytes())
    out = []
    for j, (r, clip) in enumerate(zip(records, shard["clips"], strict=True)):
        if clip["skip"]:
            continue
        if r["key"] != clip["key"]:
            raise ValueError("Wrong caption join")
        t = fields(r["text"])
        if t:
            out.append(
                dict(
                    **t,
                    dataset=shard["dataset"],
                    asset=clip["asset"],
                    key=clip["key"],
                    shard=i,
                    clip=j,
                    split=clip["split"],
                    frames=clip["size"],
                )
            )
    return out


def build(index, destination):
    shards = json.loads(index.read_text())["shards"]
    with ThreadPoolExecutor(max_workers=10) as pool:
        rows = [x for group in pool.map(scan, enumerate(shards)) for x in group]
    destination.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        clips = [r for r in rows if r["split"] == split]
        stat = {
            "clips": len(clips),
            "assets": len({r["asset"] for r in clips}),
            "unique_texts": len({r["motion"] for r in clips}),
            "frames": sum(r["frames"] for r in clips),
        }
        print(split, stat, flush=True)
        atomic(
            destination / (split + ".json.gz"),
            gzip.compress(
                json.dumps(clips, ensure_ascii=False, separators=(",", ":")).encode(),
                mtime=0,
            ),
        )
    atomic(destination / "origin.json", encode({"index": file_hash(index)}))


def tokenize(s):
    s = clean(s).lower()
    for w in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", s):
        if w[0].isascii():
            yield w
        else:
            for size in (1, 2, 3):
                for j in range(len(w) - size + 1):
                    yield w[j : j + size]


def matrix(texts, vocab=None):
    grow = vocab is None
    if grow:
        vocab = {}
    col, ind = [], [0]
    for s in texts:
        for term in tokenize(s):
            if grow:
                idx = vocab.setdefault(term, len(vocab))
            else:
                idx = vocab.get(term, -1)
            if idx >= 0:
                col.append(idx)
        ind.append(len(col))
    x = csr_matrix(
        (np.ones(len(col), np.float32), col, ind), shape=(len(ind) - 1, len(vocab))
    )
    x.sum_duplicates()
    return x, vocab


def encode_text(x, idf):
    x.data = 1 + np.log(x.data)
    x = x.multiply(idf).tocsr()
    return (
        diags(1 / np.sqrt(np.asarray(x.power(2).sum(1)).ravel().clip(1e-7))) @ x
    ).tocsr()


def corpus(directory, split):
    return json.loads(
        gzip.decompress((Path(directory) / (split + ".json.gz")).read_bytes())
    )


def lexicon(directory):
    """An optional text-only proposal. The flow only sees the resulting trajectory."""
    rows = corpus(directory, "train")
    raw, terms = matrix(r["motion"] for r in rows)
    df = np.asarray((raw > 0).sum(0)).ravel()
    keep = np.flatnonzero(df >= 2)
    idf = np.log((len(rows) + 1) / (df[keep] + 1)).astype(np.float32)
    x = encode_text(raw[:, keep], idf)
    words = list(terms)
    save_npz(directory / "index.npz", x.T.tocsr())
    np.savez_compressed(
        directory / "terms.npz", idf=idf, terms=[words[i] for i in keep]
    )
    print(len(rows), "texts", len(keep), "terms", x.nnz, "postings", flush=True)


class Proposals:
    """Look up editable seed programs by short descriptions. No action taxonomy."""

    def __init__(self, directory):
        directory = Path(directory)
        self.rows = corpus(directory, "train")
        self.x = load_npz(directory / "index.npz")
        with np.load(directory / "terms.npz") as v:
            self.vocab = {t: i for i, t in enumerate(v["terms"].tolist())}
            self.idf = v["idf"]

    def search(self, texts, top=5):
        scores = encode_text(matrix(texts, self.vocab)[0], self.idf) @ self.x
        for row in scores:
            ids = row.indices
            ranking = np.argsort(-row.data, kind="stable")
            seen, selected = set(), []
            for i in ranking:
                entry = self.rows[ids[i]]
                if entry["asset"] not in seen:
                    seen.add(entry["asset"])
                    selected.append((float(row.data[i]), entry))
                    if len(selected) == top:
                        break
            yield selected

    def propose(self, text, index, rank=0, detail=False, view=0):
        matches = next(self.search([text], top=rank + 1))
        if not matches or len(matches) <= rank or rank < 0:
            raise ValueError("No matching description, provide authored tracks")
        score, entry = matches[rank]
        shard = index["shards"][entry["shard"]]
        clip = shard["clips"][entry["clip"]]
        if clip["key"] != entry["key"] or clip["split"] != "train":
            raise ValueError("Proposal does not match training index")
        return (
            load_program(shard, entry["clip"], view=view, detail=detail),
            score,
            entry,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("index", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    build(args.index, args.destination)
    lexicon(args.destination)
