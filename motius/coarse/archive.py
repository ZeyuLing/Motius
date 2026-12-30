"""Bounded causal noise recall for a repeated or retimed program.

Store quantized descriptors and addresses. Reconstruct a Gaussian vector only
when consuming a new frame. Cooldown enforces a different address in every
row of a contiguous sampling window. No model outputs are stored here.
"""

from __future__ import annotations

from collections import Counter, deque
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
    def apply(self, controls, noise, *, addresses=None):
        """Couple new noise. Optionally append the causal addresses in frame order."""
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
            if addresses is not None:
                addresses.extend(keys)
            buf = np.empty((len(keys), noise.shape[1]), np.float32)
            for j, address in enumerate(keys):
                gen = np.random.Generator(np.random.Philox(key=address))
                gen.standard_normal(out=buf[j], dtype=np.float32)
            a = torch.as_tensor(buf, device=noise.device)
            t = torch.as_tensor(mix[:, None], device=noise.device)
            out[sl] = t * a + (1.0 - t.square()).clamp_min(0.0).sqrt() * noise[sl]
        return out


class WindowAlignment:
    """Keep returns on the original sampling grid, using only consumed addresses.

    The most recent overlap votes for a phase modulo the ordinary stride.
    A strong consensus may shorten the next stride to line up a repeated
    phrase. Discard evidence from short cycles, including the first return
    after such a cycle. The past never moves and the commit lag is unchanged.
    """

    def __init__(self, window, overlap):
        if (
            not isinstance(window, Integral)
            or not isinstance(overlap, Integral)
            or overlap < 4
            or window < 2 * overlap
        ):
            raise ValueError("Alignment requires 4 <= overlap <= window / 2")
        self.window = int(window)
        self.stride = int(window - overlap)
        self.capacity = 48 * self.window
        self.minimum = (self.stride + 2) // 3
        self.threshold = (int(overlap) * 7 + 11) // 12
        self.recent = deque(maxlen=int(overlap))
        self.entries = deque()
        self.last = {}
        self.pos = 0
        self.start = 0

    def advance(self, addresses):
        """Ingest only new addresses of a full window and return the next start."""
        if not len(addresses) or self.pos + len(addresses) != self.start + self.window:
            raise ValueError("Expected the rest of one full window")
        for key in addresses:
            t = self.pos
            if self.entries and self.entries[0][0] < t - self.capacity:
                stamp, expired = self.entries.popleft()
                if self.last[expired][0] == stamp:
                    del self.last[expired]
            ref = self.last.get(key)
            vote = None
            ambiguous = False
            phase = self.start % self.stride
            if ref is not None:
                lag = t - ref[0]
                if lag < self.window:
                    raise ValueError("Duplicate address in one sampling window")
                phase = (ref[1] + lag) % self.stride
                ambiguous = lag < 2 * self.window
                if not ambiguous and not ref[2]:
                    vote = phase
            self.recent.append(vote)
            self.last[key] = (t, phase, ambiguous)
            self.entries.append((t, key))
            self.pos += 1

        step = self.stride
        votes = Counter(x for x in self.recent if x is not None)
        if votes:
            phase, count = votes.most_common(1)[0]
            if count >= self.threshold:
                proposed = self.stride - (self.start - phase) % self.stride
                # Approach a very short correction over two hops.
                step = (
                    proposed
                    if proposed >= self.minimum
                    else max(self.minimum, (self.stride + proposed) // 2)
                )
        self.start += step
        return self.start
