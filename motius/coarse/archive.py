"""Bounded causal noise recall for a repeated or retimed program.

Store quantized descriptors and addresses. Reconstruct a Gaussian vector only
when consuming a new frame. Cooldown enforces a different address in every
row of a contiguous sampling window. No model outputs are stored here.
"""

from __future__ import annotations

from collections import deque
from hashlib import blake2b
from numbers import Integral

import numpy as np
import torch

from .program import CONDITION, CORE, WIDTH
from .recurrence import Recurrence


class Archive(Recurrence):
    """Recall Gaussian components for similar observations, without storing poses."""

    def __init__(
        self, window, *, strength=0.989, seed=42, radius=0.37, capacity=None, patch=2
    ):
        if not isinstance(window, Integral) or isinstance(window, bool) or window < 1:
            raise ValueError("Expected a positive integer window")
        capacity = 48 * window if capacity is None else capacity
        super().__init__(
            window, strength=strength, capacity=capacity, radius=radius, patch=patch
        )
        if not isinstance(seed, Integral) or isinstance(seed, bool):
            raise TypeError("Expected an integer seed")
        self.salt = b"timeline-v1/" + str(int(seed)).encode() + b"/"
        self.centers = np.zeros(self.centers.shape, np.int8)
        self.addresses = [None] * capacity
        self.resident = set()
        self.stream = None
        self.recent = deque()
        self.weight = np.ones(capacity, np.float32)

    def _new_address(self, row):
        # A repeated quantized phrase can regenerate an old address even
        # after eviction. Ties inside the cooldown get distinct addresses.
        key = blake2b(self.salt + row.tobytes(), digest_size=16)
        value = int.from_bytes(key.digest(), "little")
        while value in self.resident:
            value = (value + 1) % (1 << 128)
        return value

    def _plan(self, controls):
        """Return causal noise addresses in 1..W new frames."""
        n = len(controls)
        if n < 1 or n > self.window:
            raise ValueError("Expected at most one window")
        raw = self._history(controls)
        q = np.rint(raw * 27).clip(-127, 127).astype(np.int8)
        f = q.astype(np.float32)
        nn = (f * f).sum(1)
        # The retired frames are selected by absolute time, independent
        # of how the caller partitions the incoming stream. No new frame
        # in this block is old enough to serve as a reference.
        take = self.used
        start = self.count
        limit = (CONDITION - (WIDTH - CORE)) * self.radius**2 * 27**2
        if take:
            # The ring holds at most 48 windows by default. An incoming block
            # only consults slots that predate its first frame. Evicted slots
            # are masked using time at the query, including within a block.
            d = (
                nn[:, None]
                + self.slot_norm[None, :take]
                - 2.0 * (f @ self.centers[:take].astype(np.float32).T)
            )
            age = start + np.arange(n)[:, None] - self.last[None, :take]
            d[(age > len(self.last)) | (age < self.window)] = np.inf
            best = d.argmin(axis=1)
            dist = d[np.arange(n), best]
        keys = []
        mix = np.ones(n, np.float32)
        for t, row in enumerate(q):
            if len(self.recent) >= self.window:
                self.resident.remove(self.recent.popleft())
            code = None
            if take and dist[t] < limit:
                j = best[t]
                # Prefer an independent innovation to a spurious match
                # when a time warp tries to use one observation twice.
                w = min(self.weight[j], 1.0 - float(dist[t]) / limit)
                if w >= 0.875 and self.addresses[j] not in self.resident:
                    code = self.addresses[j]
                    mix[t] = w
                    self.matches += 1
            if code is None:
                code = self._new_address(row)
            self.resident.add(code)
            self.recent.append(code)
            k = self.count % len(self.last)
            self.centers[k] = row
            self.slot_norm[k] = nn[t]
            self.addresses[k] = code
            self.weight[k] = mix[t]
            self.last[k] = self.count
            self.count += 1
            self.used = min(self.count, len(self.last))
            keys.append(code)
        return keys, mix * np.float32(np.sqrt(self.strength))

    @torch.no_grad()
    def apply(self, controls, noise):
        if (
            controls.ndim != 2
            or noise.ndim != 2
            or controls.shape != (len(noise), CONDITION)
            or not noise.is_floating_point()
            or not noise.shape[1]
        ):
            raise ValueError("Expected standardized controls and aligned noise")
        if not self.strength or not len(noise):
            return noise
        obs = controls.detach().float().cpu().numpy()
        if not np.isfinite(obs).all() or np.max(np.abs(obs)) > 8.0001:
            raise ValueError("Expected standardized and clipped inputs")
        fmt = (noise.shape[1], noise.device, noise.dtype)
        if self.stream is not None and self.stream != fmt:
            raise ValueError("Inconsistent noise stream")
        self.stream = fmt
        out = torch.empty_like(noise)
        for i in range(0, len(obs), self.window):
            sl = slice(i, i + self.window)
            keys, mix = self._plan(obs[sl])
            buf = np.empty((len(keys), noise.shape[1]), np.float32)
            for j, address in enumerate(keys):
                gen = np.random.Generator(np.random.Philox(key=address))
                gen.standard_normal(out=buf[j], dtype=np.float32)
            a = torch.as_tensor(buf, device=noise.device)
            t = torch.as_tensor(mix[:, None], device=noise.device)
            out[sl] = t * a + (1.0 - t.square()).clamp_min(0.0).sqrt() * noise[sl]
        return out
