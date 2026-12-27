"""Couple the Gaussian draws of recurring *control* phrases, before flow sampling.

Assignments use controls and time only. A noise slot cannot recur for a full
window, so the draws inside every contiguous window retain the i.i.d. Gaussian
law, conditional on the controls. This is a property of the initial draws,
not of the recursively generated history. Correlations between windows are
intentional. Nothing in this cache stores predicted joint rotations.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np
import torch

from .program import CONDITION, CORE, WIDTH


class Recurrence:
    """Bounded, per-stream noise memory on standardized program observations."""

    def __init__(self, window, *, patch=2, strength=0.95, radius=0.37, capacity=None):
        capacity = 8 * window if capacity is None else capacity
        if (
            not 0 <= strength <= 1
            or not 0 < radius
            or not np.isfinite(radius)
            or not all(
                isinstance(n, Integral) and n >= 1 for n in (window, patch, capacity)
            )
            or capacity < window
        ):
            raise ValueError("Invalid recurrence parameters")
        self.window, self.patch = window, patch
        self.strength, self.radius = strength, radius
        self.count = self.used = self.matches = 0
        self.last = np.full(capacity, -window, dtype=np.int64)
        self.centers = np.zeros((capacity, CONDITION * 3), dtype=np.float32)
        self.slot_norm = np.zeros(capacity, dtype=np.float32)
        self.buffer = self.tail = None

    def _history(self, x):
        # Two causal lags distinguish a passing hand from the start of a hold.
        # Retain just the last twelve observations across chunk boundaries.
        if self.tail is None:
            self.tail = np.repeat(x[:1], 12, axis=0)
        v = np.concatenate((self.tail, x))
        self.tail = v[-12:].copy()
        return np.concatenate((x, v[8:-4], v[:-12]), axis=1) / np.float32(np.sqrt(3.0))

    def _slots(self, x):
        """Select distinct source slots for at most one window of new frames."""
        if len(x) > self.window:
            raise ValueError("Expected at most one attention window")
        x = self._history(x)
        slot = np.empty(len(x), dtype=np.int64)
        rho = np.zeros(len(x), dtype=np.float32)
        size = len(self.centers)
        norm2 = np.einsum("ij,ij->i", x, x)
        # Normalize by the mandatory features only. Optional channels may
        # change which phrase matches but never dilute a coarse mismatch.
        scale = CONDITION - (WIDTH - CORE)
        for i, f in enumerate(x):
            t = self.count
            j = self.used
            if t >= self.window:
                age = t - self.last[: self.used]
                aligned = age % self.patch == 0
                score = self.slot_norm[: self.used] - 2.0 * np.einsum(
                    "ij,j->i", self.centers[: self.used], f
                )
                # A better match from inside the current window vetoes an
                # out-of-phase assignment. In particular a period slightly
                # shorter than the window should couple on its second return.
                past = aligned & (age >= min(25, self.window))
                near = (
                    max(
                        float(norm2[i] + np.min(score, where=past, initial=np.inf)), 0.0
                    )
                    / scale
                )
                score[~(aligned & (age >= self.window))] = np.inf
                # Equal poses can own multiple slots when their period is
                # shorter than the window. Prefer the oldest for a stable
                # phase after an interruption. Ignore roundoff in the dot
                # product of two nearly identical float32 descriptors.
                tied = score <= score.min() + 1.6e-4
                best = int(np.argmax(age * tied))
                d = max(float(norm2[i] + score[best]), 0.0) / scale
                if d < self.radius**2 and d <= 1.6 * near + 5e-6:
                    j = best
                    rho[i] = self.strength * (1 - d / self.radius**2)
                    self.matches += 1
            if j == self.used:
                if self.used < size:
                    self.used += 1
                else:
                    j = int(self.last.argmin())
                self.centers[j] = f
                self.slot_norm[j] = norm2[i]
            slot[i] = j
            self.last[j] = t
            self.count += 1
        return slot, rho

    @torch.no_grad()
    def apply(self, controls, noise):
        """Consume new frames only. Never pass the overlap to this method twice."""
        if (
            controls.ndim != 2
            or noise.ndim != 2
            or controls.shape != (len(noise), CONDITION)
            or not noise.is_floating_point()
            or noise.shape[1] == 0
        ):
            raise ValueError("Expected standardized controls and aligned noise")
        if not self.strength or not len(noise):
            return noise
        obs = controls.detach().float().cpu().numpy()
        if not np.isfinite(obs).all():
            raise ValueError("Non-finite motion observations")
        if self.buffer is None:
            self.buffer = noise.new_zeros((len(self.centers), noise.shape[1]))
        if (
            self.buffer.shape[1] != noise.shape[1]
            or self.buffer.device != noise.device
            or self.buffer.dtype != noise.dtype
        ):
            raise ValueError("Inconsistent noise stream")
        out = torch.empty_like(noise)
        for t in range(0, len(noise), self.window):
            s = slice(t, t + self.window)
            idx, rho = self._slots(obs[s])
            ix = torch.as_tensor(idx, device=noise.device)
            r = torch.as_tensor(rho[:, None], device=noise.device)
            source = self.buffer.index_select(0, ix)
            # Keep the first independent draw as the anchor, never a mixture.
            self.buffer.index_copy_(0, ix, torch.where(r > 0, source, noise[s]))
            out[s] = source * r + noise[s] * (1 - r.square()).clamp_min(0.0).sqrt()
        return out
