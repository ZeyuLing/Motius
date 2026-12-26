"""Train or sample a caption-conditioned flow in executable track coordinates.

The text encoder is only used by this author. Both an LLM and this author
return Program objects accepted by the same text-free refinement network.
"""

from __future__ import annotations

import argparse
import copy
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .engine import optimize, save_file
from .flow import Block, Config
from .pack import atomic, encode, file_hash
from .sketch import CHANNELS, LENGTH, decode


@dataclass(frozen=True)
class AuthorConfig:
    text: int
    width: int = 384
    depth: int = 8
    head: int = 64


class TrackFlow(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        block = Config(width=d, depth=cfg.depth, head=cfg.head, patch=1)
        self.input = nn.Linear(CHANNELS, d)
        self.pos = nn.Parameter(torch.randn(1, LENGTH, d) * 0.02)
        self.text = nn.Sequential(
            nn.Linear(cfg.text, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d)
        )
        self.time = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        self.layers = nn.ModuleList([Block(block) for _ in range(cfg.depth)])
        self.output = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, CHANNELS))
        self.register_buffer(
            "tfreq", 1000 * 10000.0 ** (-torch.arange(64).float() / 64)
        )
        phase = torch.arange(LENGTH)[:, None] * 10000.0 ** (
            -torch.arange(0, cfg.head, 2).float() / cfg.head
        )
        self.register_buffer("cos", phase.cos())
        self.register_buffer("sin", phase.sin())
        for layer in (self.output[-1], self.mod[-1]):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)
        for module in self.layers:
            with torch.no_grad():
                module.scale_shift[[2, 5]] += 0.2

    def forward(self, z, t, caption):
        x = self.input(z)
        x = x + self.pos.to(x.dtype)
        phase = t[:, None] * self.tfreq
        te = self.time(torch.cat([phase.cos(), phase.sin()], -1))
        mod = self.mod(te + self.text(caption)).unflatten(-1, (6, self.cfg.width))
        cos, sin = self.cos.to(x.dtype), self.sin.to(x.dtype)
        for layer in self.layers:
            x = layer(x, mod, cos, sin, None)
        return self.output(x).float()


def text_input(features, stats):
    return ((features.float() - stats["xm"]) / stats["xs"]).clamp(-5.0, 5.0)


@torch.inference_mode()
def draw(
    model,
    stats,
    text,
    initial,
    steps=24,
    guidance=2.0,
    temperature=1.0,
    anchor=None,
    start=0,
):
    """Integrate the text author, optionally starting on a paired FM path.

    start=0 is ordinary text inference. For k>0 use the training interpolation
    (1-k/N) * noise + (k/N) * source and run the last N-k solver steps.
    Use the same codec and caption features in both cases. Source agreement
    and distribution shift must be measured separately for every k.
    """
    if initial.shape != (len(text), LENGTH, CHANNELS) or steps < 1 or temperature <= 0:
        raise ValueError("Expected noise [B,64,29] and a positive sample schedule")
    if not isinstance(start, int) or not 0 <= start <= steps:
        raise ValueError("Invalid start on the sampling schedule")
    z = initial * temperature
    if start:
        if anchor is None or anchor.shape != z.shape:
            raise ValueError("Expected one paired sketch per noise sample")
        anchor = torch.as_tensor(anchor, device=z.device, dtype=z.dtype)
        if start == steps:
            return anchor
        y = ((anchor - stats["ym"]) / stats["ys"]).clamp(-10.0, 10.0)
        z = torch.lerp(z, y, start / steps)
    cond = text_input(text, stats)
    guided = guidance != 1.0
    if guided:
        cond = torch.cat((torch.zeros_like(cond), cond))
    for k in range(start, steps):
        t = torch.full((len(cond),), k / steps, device=z.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            output = model(torch.cat((z, z)) if guided else z, t, cond)
        if guided:
            uncond, cond_pred = output.chunk(2)
            output = torch.lerp(uncond, cond_pred, guidance)
        z = torch.lerp(z, output, 1 / (steps - k))
    return z * stats["ys"] + stats["ym"]


@dataclass
class Author:
    model: TrackFlow
    stats: dict

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = TrackFlow(AuthorConfig(**checkpoint["config"]))
        model.load_state_dict(checkpoint["ema"])
        return cls(
            model.to(device).eval(),
            {k: v.to(device) for k, v in checkpoint["stats"].items()},
        )

    def sample(self, features, seed=0, **kwargs):
        device = self.stats["xm"].device
        text = torch.as_tensor(features, device=device)
        z = torch.randn(
            len(text),
            LENGTH,
            CHANNELS,
            device=device,
            generator=torch.Generator(device=device).manual_seed(seed),
        )
        return draw(self.model, self.stats, text, z, **kwargs).cpu().numpy()

    def program(self, text, encoder, frames=None, smooth=0.65, **kwargs):
        features = encoder.embed([text])
        return decode(self.sample(features, **kwargs)[0], frames=frames, smooth=smooth)


class SketchData:
    def __init__(self, source, sketch, split, device):
        filename = split + ".npz"
        x, y = Path(source) / filename, Path(sketch) / filename
        self.hashes = {"captions": file_hash(x), "sketch": file_hash(y)}
        with np.load(x, allow_pickle=False) as a, np.load(y, allow_pickle=False) as b:
            if (
                not np.array_equal(a["keys"], b["keys"])
                or a["source"].item() != b["captions"].item()
            ):
                raise ValueError("Track and caption bank mismatch")
            self.feature = torch.as_tensor(a["feature"], device=device)
            self.index = torch.as_tensor(a["index"], device=device).long()
            self.y = torch.as_tensor(b["sketches"], device=device).float()
        n = len(self.y)
        if (
            self.y.shape != (n, LENGTH, CHANNELS)
            or self.index.shape != (2, n)
            or not torch.isfinite(self.y).all()
            or not torch.isfinite(self.feature).all()
        ):
            raise ValueError("Invalid paired training data")
        print(split, n, self.feature.shape, self.hashes, flush=True)

    def moments(self):
        feat = self.feature.float()
        xm = feat.mean(0)
        xs = feat.std(0, unbiased=False).clamp(min=0.003)
        y = self.y.flatten(0, 1)
        ym = y.mean(0)
        ys = y.std(0, unbiased=False).clamp(min=0.022)
        # A few records have very long travel or an Euler pole. Limit their influence.
        trimmed = (y - ym).clamp(min=-6 * ys, max=6 * ys) + ym
        return {
            "xm": xm,
            "xs": xs,
            "ym": trimmed.mean(0),
            "ys": trimmed.std(0, unbiased=False).clamp(min=0.022),
        }

    def batch(self, batch, brief):
        device = self.index.device
        ids = torch.randint(len(self.y), (batch,), device=device)
        row = (torch.rand(batch, device=device) < brief).long()
        return self.feature[self.index[row, ids]], self.y[ids]


def loss(model, stats, features, targets, drop, weight):
    device, b = features.device, len(features)
    text = text_input(features, stats)
    text = text * (torch.rand(b, 1, device=device) >= drop)
    y = ((targets - stats["ym"]) / stats["ys"]).clamp(-10.0, 10.0)
    t = torch.rand(b, device=device)
    z = torch.lerp(torch.randn_like(y), y, t[:, None, None])
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
        pred = model(z, t, text)
    diff = pred - y
    w = 0.3 / ((1 - t).square() + 0.15)
    endpoint = (diff.square().mean((1, 2)) * w).mean()
    delta = (diff.diff(dim=1).abs().mean((1, 2)) * w).mean()
    total = endpoint + weight * delta
    return total, torch.stack([total, endpoint, delta]).detach()


@torch.no_grad()
def validate(model, stats, val, batch=256):
    device = val.y.device
    with torch.random.fork_rng(
        devices=[torch.cuda.current_device()] if device.type == "cuda" else []
    ):
        torch.manual_seed(32)
        text, target = val.batch(batch, 0.3)
        noise = torch.randn_like(target)
        output = draw(model, stats, text, noise, steps=12)
        distance = lambda x: float((x - target).abs().div(stats["ys"]).mean())
        shuffled = distance(output.roll(1, 0))
        same = distance(output)
        return {
            "paired": same,
            "shuffled": shuffled,
            "gap": shuffled - same,
            "duration_mae": float(
                (output[..., -1].mean(1) - target[:, 0, -1]).abs().mean()
            ),
            "hand_mm": float(
                (output[..., 16:22] - target[..., 16:22])
                .unflatten(-1, (2, 3))
                .norm(dim=-1)
                .mean()
                * 1000
            ),
        }


def train(opts):
    torch.manual_seed(opts.seed)
    device = torch.device(opts.device)
    torch.set_float32_matmul_precision("high")
    out = Path(opts.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train.jsonl").exists() and not opts.resume:
        raise FileExistsError("Use a new run directory or resume")
    data, val = (
        SketchData(opts.source, opts.sketch, split, device)
        for split in ("train", "valid")
    )
    stats = data.moments()
    cfg = AuthorConfig(data.feature.shape[1], opts.width, opts.depth, opts.head)
    model = TrackFlow(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    count = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=opts.lr,
        weight_decay=0.02,
        betas=(0.9, 0.95),
        fused=device.type == "cuda",
    )
    info = {
        "config": asdict(cfg),
        "train": data.hashes,
        "valid": val.hashes,
        "params": count,
        "code": os.environ.get("CODE_SHA", "local"),
    }
    atomic(out / "run.json", encode(dict(args=vars(opts), **info)))
    print("training", count, info, flush=True)
    start = 0
    if opts.resume:
        old = torch.load(opts.resume, map_location=device, weights_only=True)
        if old["train"] != data.hashes or old["config"] != info["config"]:
            raise ValueError("Incompatible checkpoint")
        model.load_state_dict(old["model"])
        ema.load_state_dict(old["ema"])
        opt.load_state_dict(old["optimizer"])
        stats = old["stats"]
        start = old["step"]
        torch.set_rng_state(old["rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(old["cuda_rng"].cpu())

    def step_loss():
        f, y = data.batch(opts.batch, opts.brief)
        total, report = loss(model, stats, f, y, opts.drop, opts.derivative)
        total.backward()
        return report

    def evaluate():
        return validate(ema, stats, val, 256 if device.type == "cuda" else 8)

    def checkpoint(step, final=False):
        state = dict(step=step, ema=ema.state_dict(), stats=stats, **info)
        save_file(
            out / "resume.pt",
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None,
                **state,
            ),
        )
        if step in opts.archive:
            save_file(out / f"step-{step:06d}.pt", state)
        save_file(out / "ema.pt", state)

    optimize(
        opts,
        model,
        ema,
        opt,
        start,
        step_loss,
        evaluate,
        checkpoint,
        out,
        ("loss", "endpoint", "velocity"),
    )


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "sketch", "out"):
        parser.add_argument(name)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--resume")
    for k, v in {
        "width": 384,
        "depth": 8,
        "head": 64,
        "steps": 30000,
        "warmup": 1200,
        "log_every": 100,
        "val_every": 1000,
        "save_every": 5000,
        "seed": 291,
        "batch": 192,
    }.items():
        parser.add_argument("--" + k.replace("_", "-"), type=int, default=v)
    for k, v in {
        "lr": 0.00028,
        "ema": 0.999,
        "brief": 0.4,
        "drop": 0.12,
        "derivative": 0.12,
    }.items():
        parser.add_argument("--" + k, type=float, default=v)
    parser.add_argument("--archive", nargs="*", type=int, default=[])
    opts = parser.parse_args()
    if opts.device == "cuda" and opts.graph:
        with torch.cuda.stream(torch.cuda.Stream()):
            train(opts)
    else:
        train(opts)


if __name__ == "__main__":
    cli()
