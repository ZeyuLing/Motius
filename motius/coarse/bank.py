"""Local, verified frame storage. All sampling respects original motion boundaries."""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .kinematics import Rig
from .pack import file_hash
from .prepare import CONDITION, STRIDE
from .space import change_state, moving


def validate(index, local_root=None, checksum=True):
    manifest = json.loads(Path(index).read_text())
    seen, logged = {}, set()
    for s in manifest["shards"]:
        file = Path(s["path"]).resolve(strict=True)
        if local_root is not None and not file.is_relative_to(
            Path(local_root).resolve(strict=True)
        ):
            raise ValueError(f"Non-local shard {file}")
        if s["dataset"] not in logged:
            logged.add(s["dataset"])
            # Open using the same loader and path used by the trainer.
            with np.load(file, allow_pickle=False) as z:
                shape = z["views"].shape
                if shape[2] != STRIDE:
                    raise ValueError("Model and feature dimensions differ")
            mount = subprocess.check_output(
                ["findmnt", "-n", "-o", "TARGET,SOURCE,FSTYPE", "-T", str(file)],
                text=True,
            ).strip()
            print("loader", s["dataset"], file, shape, mount, flush=True)
        for c in s["clips"]:
            if c["skip"]:
                continue
            for key in ("asset", "key", "signature"):
                ident = (key, c[key])
                if seen.setdefault(ident, c["split"]) != c["split"]:
                    raise ValueError(f"Split leakage {key}")
    if checksum:

        def check(row):
            if file_hash(row["path"]) != row["sha256"]:
                raise OSError(f"Unexpected shard checksum {row['path']}")

        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(check, manifest["shards"]))
    print(
        "bank_valid",
        file_hash(index),
        "sources",
        len(logged),
        "shards",
        len(manifest["shards"]),
        flush=True,
    )
    return manifest


def domain_weights(duration, tags, count, balance=0.25):
    """Sample clips by length while tempering the total mass of each source.

    A value of zero keeps original mass. A value of one gives equal total
    sampling probability to each represented source on this rank.
    """
    if not 0 <= balance <= 1 or count < 1:
        raise ValueError("Expected a nonnegative source balance up to one")
    if duration.ndim != 1 or tags.shape != duration.shape or not len(duration):
        raise ValueError("Pass aligned source IDs and durations")
    if not torch.isfinite(duration).all() or duration.min() <= 0:
        raise ValueError("Invalid clip length")
    corpus = duration.new_zeros(count).scatter_add_(0, tags, duration)
    weight = duration / corpus[tags].pow(balance)
    return weight.double() / weight.double().sum()


class FrameBank:
    """Keep half-precision features resident on the trainer's device.

    A table of starts, lengths and hand indices avoids padding complete clips.
    Host-side sorted chunks can be loaded per rank for a larger corpus.
    """

    def __init__(
        self,
        manifest,
        device,
        split="train",
        rank=0,
        world=1,
        policy=None,
        mixture=0.0,
        balance=0.25,
    ):
        self.device = device
        self.rig = Rig(**manifest["rig"])
        self.tags = sorted({s["dataset"] for s in manifest["shards"]})
        shards = [
            s
            for i, s in enumerate(manifest["shards"])
            if i % world == rank and any(c["split"] == split for c in s["clips"])
        ]
        selected = [[c for c in s["clips"] if c["split"] == split] for s in shards]
        self.keys = [c["key"] for group in selected for c in group]
        self.sharded = world > 1
        total = sum(c["size"] for group in selected for c in group)
        extra_count = sum(c["size"] for group in selected for c in group if c["full"])
        if not total:
            raise ValueError("Empty training partition")
        views = np.empty((total, len(manifest["views"]), STRIDE), np.float16)
        extra = np.zeros((extra_count + 1, 49 * 6), np.float16)
        destinations, table = [], []
        start, ext = 0, 1
        for s, clips in zip(shards, selected, strict=True):
            destinations.append((s["path"], clips, start, ext))
            for c in clips:
                table.append(
                    (
                        start,
                        c["size"],
                        ext if c["full"] else 0,
                        self.tags.index(s["dataset"]),
                    )
                )
                start += c["size"]
                ext += c["size"] * int(c["full"])

        def load(task):
            path, group, start, ext = task
            with np.load(path, allow_pickle=False) as z:
                vs = z["views"]
                ex = z.get("extra", None)
            for clip in group:
                n, a = clip["size"], clip["start"]
                views[start : start + n] = vs[a : a + n]
                if clip["full"]:
                    extra[ext : ext + n] = ex[a : a + n]
                    ext += n
                start += n

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(load, destinations))
        self.x = torch.from_numpy(views).to(device)
        self.extra = torch.from_numpy(extra).to(device)
        self.table = torch.tensor(table, dtype=torch.long, device=device)
        # Soften the contribution of very long recordings and very large domains.
        duration = self.table[:, 1].float().clamp(min=30).pow(0.75)
        prob = domain_weights(duration, self.table[:, 3], len(self.tags), balance)
        if not 0 <= mixture <= 1 or (mixture > 0 and not policy):
            raise ValueError(
                "An explicit training policy is required for nonzero mixture"
            )
        if mixture:
            if split != "train":
                raise ValueError("Cannot reweight a held-out set")
            with np.load(policy, allow_pickle=False) as z:
                keys, weights = z["keys"], z["prob"]
            if (
                len(set(keys)) != len(weights)
                or not np.isfinite(weights).all()
                or weights.min() < 0
                or not np.isclose(weights.sum(), 1.0)
            ):
                raise ValueError("Invalid program probabilities")
            allowed = {
                c["key"]
                for s in manifest["shards"]
                for c in s["clips"]
                if c["split"] == split
            }
            if not set(keys).issubset(allowed):
                raise ValueError("Policy includes programs outside the training split")
            mass = dict(zip(keys, weights, strict=True))
            text = torch.tensor(
                [mass.get(c["key"], 0.0) for group in selected for c in group],
                device=device,
                dtype=torch.float64,
            )
            if text.sum() <= 0:
                raise ValueError("No captioned candidates on this rank")
            prob = prob.lerp(text / text.sum(), mixture)
            print(
                "policy",
                file_hash(policy),
                "mixture",
                mixture,
                "effective",
                float(1 / prob.square().sum()),
            )
        mass = prob.new_zeros(len(self.tags)).scatter_add_(0, self.table[:, 3], prob)
        print(
            "source_weights",
            split,
            dict(zip(self.tags, mass.tolist(), strict=True)),
            flush=True,
        )
        self.cdf = prob.cumsum(0).float()
        self.cdf[-1] = 1
        print(
            "resident",
            split,
            "clips",
            len(table),
            "frames",
            total,
            "full",
            extra_count,
            "GB",
            (views.nbytes + extra.nbytes) / 1e9,
            flush=True,
        )

    @torch.no_grad()
    def moments(self, moving_frames=False):
        samples = self.x[:: max(1, len(self.x) // 130000), 0].float()
        ext = self.extra[1 :: max(1, len(self.extra) // 130000)].float()

        def stats(a, total):
            if torch.distributed.is_initialized():
                # Pool moments using actual frame counts even if one rank
                # has no hand annotations or a different subsampling step.
                scale = total / max(1, len(a))
                moments = torch.cat(
                    (a.sum(0) * scale, a.square().sum(0) * scale, a.new_tensor([total]))
                )
                torch.distributed.all_reduce(moments)
                if moments[-1] > 0:
                    mean, second = (moments[:-1] / moments[-1]).chunk(2)
                    return mean, (second - mean.square()).clamp(min=0.12**2).sqrt()
            elif len(a):
                return a.mean(0), a.std(0, unbiased=False).clamp(min=0.12)
            return a.new_zeros(a.shape[-1]), a.new_ones(a.shape[-1])

        controls, frames = moving(samples[:, :CONDITION], moving_frames)
        cm, cs = stats(controls, len(self.x))
        bm, bs = stats(change_state(samples[:, CONDITION:], frames), len(self.x))
        em, es = stats(ext, len(self.extra) - 1)
        return {
            "cm": cm,
            "cs": cs,
            "mean": torch.cat([bm, em]),
            "std": torch.cat([bs, es]),
        }

    def sample(self, batch, frames, views=True):
        def random(n):
            return torch.rand(n, device=self.device)

        rows = torch.searchsorted(self.cdf, random(batch), right=True)
        start, length, extra, tags = self.table[rows].unbind(1)
        a = (random(batch) * (length - frames + 1).clamp(min=1)).long()
        t = a[:, None] + torch.arange(frames, device=self.device)
        valid = t < length[:, None]
        t = torch.minimum(t, length[:, None] - 1)
        view = (
            (random(batch) * self.x.shape[1]).long()
            if views
            else torch.zeros_like(rows)
        )
        x = self.x[start[:, None] + t, view[:, None]].float()
        full = extra != 0
        digit = self.extra[(extra[:, None] + t) * full[:, None]].float()
        return (
            x[..., :CONDITION],
            torch.cat((x[..., CONDITION:], digit), -1),
            valid,
            full,
            tags,
        )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("index")
    cli.add_argument("local_root")
    args = cli.parse_args()
    validate(args.index, args.local_root)
