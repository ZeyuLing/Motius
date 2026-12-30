"""Synchronous overlapping or history-conditioned flow sampling for any frame count."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .archive import Archive, WindowAlignment
from .fingers import FingerFilter
from .flow import BODY_DIM, STATE, Config, MotionFlow, context, standardize
from .kinematics import Rig
from .recurrence import Recurrence
from .space import change_state, moving


def endpoint(net, z, tau, c, valid, known, pool):
    """One call with only right-padding. Invalid patches are hidden from attention."""
    p = net.cfg.patch
    b, n = z.shape[:2]
    padding = (-n) % p
    time = torch.full((b,), tau, dtype=torch.float32, device=z.device)
    if padding:
        z = F.pad(z, (0, 0, 0, padding))
        c = F.pad(c, (0, 0, 0, padding))
        valid = F.pad(valid, (0, padding))
        known = F.pad(known, (0, padding))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
        return net(z, time, c, valid, known, pool)[:, :n]


def window_starts(n, window, overlap):
    if not window or n <= window:
        return [0]
    if not 0 <= overlap < window:
        raise ValueError("Expected 0 <= overlap < window")
    return list(range(0, n - window, window - overlap)) + [n - window]


def packet(net, c, valid, noise, steps, prev, delay, pool=None):
    """Denoise one block. Retain the prefix and revise only the uncommitted tail."""
    known = torch.zeros_like(valid)
    z = noise
    if pool is None:
        pool = context(c, valid)
    if prev is not None:
        overlap = prev.shape[1]
        if not 0 <= delay <= overlap < noise.shape[1]:
            raise ValueError("Invalid rolling context")
        fixed = overlap - delay
        known[:, :fixed] = True
        z = torch.cat([prev[:, :fixed], noise[:, fixed:]], 1)
        if delay:
            blend = torch.linspace(0.0, 1.0, delay + 2, device=z.device)[1:-1]
            blend = (blend * blend * (3 - 2 * blend))[None, :, None]
    for k in range(steps):
        clean = endpoint(net, z, k / steps, c, valid, known, pool)
        if prev is not None and delay:
            clean[:, fixed:overlap] = prev[:, fixed:].lerp(
                clean[:, fixed:overlap], blend
            )
        update = z.lerp(clean, 1 / (steps - k))
        z = torch.where(known[..., None], z, update) if prev is not None else update
    return z


def continuation(net, c, valid, noise, steps, previous, overlap, delay, *, carry=None):
    """Carry predicted endpoints at *each* noise level into the next window.

    Committed frames follow their original noisy path. This avoids training
    on clean motion history and then recursively feeding generated poses
    into a clean prefix at test time.
    """
    known = torch.zeros_like(valid)
    pool = context(c, valid)
    fixed = overlap - delay
    blend = torch.linspace(0.0, 1.0, delay + 2, device=noise.device)[1:-1]
    blend = (blend * blend * (3 - 2 * blend))[None, :, None]
    if carry is None:
        carry = overlap
    next_cache = []
    z = noise
    for k in range(steps):
        clean = endpoint(net, z, k / steps, c, valid, known, pool)
        if previous is not None:
            old = previous[k]
            clean[:, :fixed] = old[:, :fixed]
            clean[:, fixed:overlap] = old[:, fixed:].lerp(
                clean[:, fixed:overlap], blend
            )
        if carry:
            next_cache.append(clean[:, -carry:].clone())
        z = z.lerp(clean, 1 / (steps - k))
    return z, next_cache or None


@torch.no_grad()
def solve(
    net,
    c,
    valid,
    noise,
    steps=8,
    window=128,
    overlap=48,
    mode="joint",
    pool=None,
    limit=4096,
    *,
    addresses=None,
):
    """Time-weighted velocity v=(x1-z)/(1-t), using Euler away from t=1."""
    if (
        steps < 1
        or window < 1
        or not 0 <= overlap < window
        or mode not in ("joint", "history", "buffered", "cached")
    ):
        raise ValueError("Invalid sampling schedule")
    if (
        noise.ndim != 3
        or noise.shape != (*c.shape[:2], getattr(net, "state_dim", STATE))
        or not c.shape[1]
    ):
        raise ValueError("Inconsistent timeline or empty sequence")
    pool = context(c, valid) if pool is None else pool
    n = c.shape[1]
    known = torch.zeros_like(valid)
    alignment = None
    if addresses is not None:
        if mode != "cached" or len(noise) != 1 or len(addresses) != n:
            raise ValueError("Aligned noise memory requires a single cached timeline")
        alignment = WindowAlignment(window, overlap)
    if n <= window:
        z = noise
        for k in range(steps):
            clean = endpoint(net, z, k / steps, c, valid, known, pool)
            z = z.lerp(clean, 1 / (steps - k))
        return z

    if mode in ("history", "buffered", "cached"):
        # History commits every new frame immediately. Buffered sampling
        # reserves half the overlap as look-ahead. Both use model-generated
        # fine prefixes. Buffered sampling pools only the currently available program chunk.
        z = noise.clone()
        cache = None
        delay = overlap // 2 if mode != "history" else 0
        a, shared = 0, 0
        while True:
            end = min(a + window, n)
            s = slice(a, end)
            if mode == "cached":
                carry = overlap
                if alignment is not None and end < n:
                    carry = end - alignment.advance(addresses[a + shared : end])
                z[:, s], cache = continuation(
                    net,
                    c[:, s],
                    valid[:, s],
                    noise[:, s],
                    steps,
                    cache,
                    shared,
                    delay,
                    carry=carry,
                )
                shared = carry
            else:
                previous = z[:, a : a + overlap] if a and overlap else None
                z[:, s] = packet(
                    net,
                    c[:, s],
                    valid[:, s],
                    noise[:, s],
                    steps,
                    previous,
                    delay,
                    None if mode == "buffered" else pool,
                )
                shared = overlap
            if end == n:
                break
            a = end - shared
        return z

    # Blend endpoints before every ODE step. The noise and current state for
    # an overlap are shared; finished videos are never cross-faded.
    z = noise
    starts = window_starts(n, window, overlap)
    weight = torch.arange(window, device=c.device).float()
    weight = torch.minimum(weight + 1, window - weight).clamp(max=overlap + 1)[
        None, :, None
    ]
    denom = torch.zeros(1, n, 1, device=c.device)
    for a in starts:
        denom[:, a : a + window] += weight
    size = max(1, limit // (len(z) * window))
    for k in range(steps):
        out = torch.zeros_like(z)
        for i in range(0, len(starts), size):
            offsets = starts[i : i + size]
            if len(offsets) == 1:
                a = offsets[0]
                s = slice(a, a + window)
                out[:, s] += weight * endpoint(
                    net, z[:, s], k / steps, c[:, s], valid[:, s], known[:, s], pool
                )
            else:

                def pack(tensor, offsets=offsets):
                    return torch.cat([tensor[:, j : j + window] for j in offsets])

                clean = endpoint(
                    net,
                    pack(z),
                    k / steps,
                    pack(c),
                    pack(valid),
                    pack(known),
                    pool.repeat(len(offsets), 1),
                )
                for a, chunk in zip(offsets, clean.chunk(len(offsets)), strict=True):
                    out[:, a : a + window] += weight * chunk
        z = z.lerp(out / denom, 1 / (steps - k))
    return z


@dataclass
class Sampler:
    net: MotionFlow
    stats: dict
    rig: Rig
    fingers: FingerFilter | None = None
    reference: torch.nn.ModuleDict | None = None

    @classmethod
    def load(cls, path, device="cpu", *, hand_head=None):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        net = MotionFlow(Config(**weights["config"]))
        net.load_state_dict(weights["ema"])
        stats = {k: v.to(device) for k, v in weights["stats"].items()}
        rig = Rig(**weights["rig"])
        fingers = reference = None
        if hand_head is not None:
            from copy import deepcopy

            from .fingers import PARTS, install

            reference = (
                deepcopy(torch.nn.ModuleDict({k: getattr(net, k) for k in PARTS}))
                .to(device)
                .eval()
            )
            fingers = install(hand_head, path, net, rig)
        return cls(net.to(device).eval(), stats, rig, fingers, reference)

    def _memory(self, policy, window, seed, strength):
        if policy not in ("recent", "archive", "aligned"):
            raise ValueError("Expected recent, archive or aligned noise memory")
        if not strength:
            return None
        if policy in ("archive", "aligned"):
            return Archive(
                window, seed=seed, patch=self.net.cfg.patch, strength=strength
            )
        return Recurrence(window, patch=self.net.cfg.patch, strength=strength)

    def generate(
        self, curves, seed=42, *, recurrence=0.0, noise_memory="recent", **kwargs
    ):
        return self._predict(
            curves,
            seed,
            recurrence=recurrence,
            noise_memory=noise_memory,
            paired=False,
            **kwargs,
        )[0]

    def generate_pair(
        self, curves, seed=42, *, recurrence=0.0, noise_memory="recent", **kwargs
    ):
        """Return the adapted sample and the original contact solver input."""
        return self._predict(
            curves,
            seed,
            recurrence=recurrence,
            noise_memory=noise_memory,
            paired=True,
            **kwargs,
        )

    @torch.no_grad()
    def _predict(self, curves, seed, *, recurrence, paired, noise_memory, **kwargs):
        from .program import condition

        device = self.stats["cm"].device
        c = torch.as_tensor(condition(curves), device=device).unsqueeze(0)
        z = torch.randn(
            1,
            len(curves),
            STATE,
            device=device,
            generator=torch.Generator(device=device).manual_seed(seed),
        )
        c, basis = moving(c, self.net.cfg.moving_frames)
        c = standardize(c, self.stats)
        cache = self._memory(noise_memory, kwargs.get("window", 128), seed, recurrence)
        if cache is not None and noise_memory == "aligned":
            addresses = []
            z = cache.apply(c[0], z[0], addresses=addresses)[None]
            kwargs["addresses"] = addresses
        elif cache is not None:
            z = cache.apply(c[0], z[0])[None]
        net = self.net
        if paired and self.reference is not None:
            from .fingers import PairedReadout

            net = PairedReadout(self.net, self.reference)
            z = torch.cat((z, z[..., BODY_DIM:]), -1)
        pred = solve(
            net,
            c,
            torch.ones_like(c[..., 0], dtype=torch.bool),
            z,
            **kwargs,
        )

        def decode(state):
            rotations = change_state(
                state * self.stats["std"] + self.stats["mean"], basis, inverse=True
            )[0]
            return self.rig.decode(rotations.cpu().numpy(), curves[:, 3])

        q = decode(pred[..., :STATE])
        ref = q
        if paired and self.reference is not None:
            ref = decode(torch.cat((pred[..., :BODY_DIM], pred[..., STATE:]), -1))
        if self.fingers:
            q = self.fingers.apply(q)
        return q, ref

    def stream(
        self,
        chunks,
        seed=42,
        window=128,
        overlap=48,
        steps=8,
        noise=None,
        mode="cached",
        recurrence=0.0,
        noise_memory="recent",
    ):
        """Yield irrevocable rotation blocks from an iterator of [n,63] arrays.

        Memory is bounded by the window plus the caller's current chunk. The
        symmetric velocity operator needs one additional look-ahead frame.
        Supply [T,438] noise to compare with the batched buffered solver.
        With recurrence enabled, supply the independent draws before coupling.
        Values in (0,1] correlate only remote, similar control phrases.
        noise_memory="archive" couples distant returns through addresses
        computed from the controls and seed. In cached mode, "aligned" also
        adjusts the window stride at repeats. The default is "recent".
        With a finger readout the next block must supply an additional seven
        poses for the last frames of the current block, except at end of input.
        """
        blocks = self._stream(
            chunks, seed, window, overlap, steps, noise, mode, recurrence, noise_memory
        )
        yield from (self.fingers.stream(blocks) if self.fingers else blocks)

    def _stream(
        self,
        chunks,
        seed,
        window,
        overlap,
        steps,
        noise,
        mode,
        recurrence,
        noise_memory="recent",
    ):
        from .program import WIDTH, condition

        if steps < 1 or not 0 <= overlap < window or mode not in ("cached", "buffered"):
            raise ValueError("Invalid streaming schedule")
        device = self.stats["cm"].device
        generator = torch.Generator(device=device).manual_seed(seed)
        memory = self._memory(noise_memory, window, seed, recurrence)
        alignment = None
        if memory is not None and noise_memory == "aligned":
            if mode != "cached":
                raise ValueError("Aligned noise memory requires cached mode")
            alignment = WindowAlignment(window, overlap)
        shared = 0
        blocks = iter(chunks)
        delay = overlap // 2
        buf = np.empty((window + 2, WIDTH), np.float32)
        data = np.empty((0, WIDTH))
        prev = prior = cache = None
        count = index = total = 0
        end = False
        while True:
            while not end and count < window + 1:
                if not len(data):
                    try:
                        data = np.asarray(next(blocks))
                    except StopIteration:
                        end = True
                        break
                    if data.ndim != 2 or data.shape[1] != WIDTH:
                        raise ValueError("Expected batches of rendered program frames")
                    continue
                n = min(window + 1 - count, len(data))
                buf[1 + count : 1 + count + n] = data[:n]
                count += n
                data = data[n:]
            if count == 0:
                raise ValueError("Empty timeline")
            left = int(index == 0)
            length = min(count, window)
            first = 0 if not index else shared - delay
            last = length if end else length - delay
            obs = condition(buf[left : count + 1])[1 - left : 1 - left + length]
            with torch.no_grad():
                c = torch.as_tensor(obs, device=device).unsqueeze(0)
                c, basis = moving(c, self.net.cfg.moving_frames)
                c = standardize(c, self.stats)
                start = shared
                fresh = length - start
                if noise is not None:
                    z = torch.as_tensor(
                        noise[index + start : index + length], device=device
                    ).float()[None]
                    if z.shape != (1, fresh, STATE):
                        raise ValueError("Expected a noise value for each frame")
                else:
                    z = torch.randn(1, fresh, STATE, device=device, generator=generator)
                carry = overlap
                if alignment is not None and not end:
                    addresses = []
                    z = memory.apply(c[0, start:], z[0], addresses=addresses)[None]
                    carry = index + length - alignment.advance(addresses)
                elif memory is not None:
                    z = memory.apply(c[0, start:], z[0])[None]
                if prior is not None:
                    z = torch.cat([prior, z], 1)
                valid = torch.ones_like(c[..., 0], dtype=torch.bool)
                if mode == "cached":
                    out, cache = continuation(
                        self.net, c, valid, z, steps, cache, shared, delay, carry=carry
                    )
                else:
                    out = packet(self.net, c, valid, z, steps, prev, delay)
                local = change_state(
                    out * self.stats["std"] + self.stats["mean"], basis, inverse=True
                )
                pose = self.rig.decode(
                    local[0, first:last].cpu().numpy(), buf[1 + first : 1 + last, 3]
                )
                if carry:
                    if mode == "buffered":
                        prev = out[:, -carry:].clone()
                    prior = z[:, -carry:].clone()
            total += len(pose)
            yield pose
            if end:
                if total != index + length or (
                    noise is not None and len(noise) != total
                ):
                    raise ValueError("Incorrect frame count")
                return
            shared = carry
            advance = window - shared
            buf[: count + 1 - advance] = buf[advance : count + 1].copy()
            count -= advance
            index += advance
