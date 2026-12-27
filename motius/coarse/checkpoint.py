"""Bounded writes of immutable training snapshots.

The trainer owns GPU state. At most one complete checkpoint lives on the
host. No tensor in a background write can refer to a changing parameter,
optimizer buffer or RNG state.
"""

from __future__ import annotations

import copy
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .engine import save_file


def snapshot(value):
    """Freeze the structures used by state_dict, including optimizer scalars."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, (dict, OrderedDict)):
        # Preserve version metadata on an OrderedDict returned by an nn.Module.
        out = copy.copy(value)
        if hasattr(value, "_metadata"):
            out._metadata = copy.deepcopy(value._metadata)
        for k, v in value.items():
            out[k] = snapshot(v)
        return out
    if isinstance(value, list):
        return [snapshot(v) for v in value]
    if isinstance(value, tuple):
        return tuple(snapshot(v) for v in value)
    if isinstance(value, (bool, int, float, str, bytes, type(None))):
        return value
    return copy.deepcopy(value)


def publish(directory, weights, training, archive):
    """Publish each file atomically. A resume point is always self-contained."""
    start = time.perf_counter()
    save_file(directory / "resume.pt", dict(**weights, **training))
    save_file(directory / "ema.pt", weights)
    if archive:
        name = directory / f"step-{weights['step']:06d}.pt"
        # An EMA is never mutated after publication. Later saves replace the
        # directory entry, leaving an archived inode untouched.
        tmp = name.with_suffix(".link")
        try:
            os.link(directory / "ema.pt", tmp)
        except OSError:
            # Some remote and object filesystems do not support hard links.
            save_file(name, weights)
        else:
            tmp.replace(name)
    print(
        "checkpoint published",
        weights["step"],
        "seconds",
        round(time.perf_counter() - start, 3),
        flush=True,
    )


class Checkpoints:
    """One publisher per trainer. Surface failures before the next save or exit."""

    def __init__(self, directory, background=False):
        self.directory = Path(directory)
        self.pool = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint")
            if background
            else None
        )
        self.pending = None
        self.closed = False

    def wait(self):
        if self.pending is not None:
            task = self.pending
            self.pending = None
            task.result()

    def submit(self, weights, training, archive=False):
        if self.closed:
            raise RuntimeError("Checkpoint writer is closed")
        self.wait()
        if self.pool is None:
            publish(self.directory, weights, training, archive)
            return
        start = time.perf_counter()
        a, b = snapshot(weights), snapshot(training)
        print(
            "checkpoint staged",
            weights["step"],
            "seconds",
            round(time.perf_counter() - start, 3),
            flush=True,
        )
        self.pending = self.pool.submit(publish, self.directory, a, b, archive)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        try:
            self.wait()
        finally:
            if self.pool is not None:
                self.pool.shutdown(wait=True)
