"""Offline conditional flow for Vicon73. No checkpoint or dataset dependencies.

One batch has one physical length. Padding across different lengths is not
supported: bucket to equal lengths or sample each take separately.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

COARSE = 212
EFFECTORS = 4
STATE = 441
LOCKS = 74
STRIDE = 8
SLOTS = 8


@dataclass(frozen=True)
class Config:
    width: int = 384
    heads: int = 6
    layers: int = 12
    radius: int = 8
    core: int = 192
    plan_chunk: int = 256

    def __post_init__(self):
        if min(vars(self).values()) < 1 or self.width % (2 * self.heads):
            raise ValueError("Use positive sizes and an even head width")

    @property
    def halo(self):
        return self.layers * self.radius


def expand_locks(mask):
    """Translation as one group, followed by 73 groups of six."""
    return torch.cat(
        (
            mask[..., :1].expand(*mask.shape[:-1], 3),
            mask[..., 1:].repeat_interleave(6, dim=-1),
        ),
        dim=-1,
    )


def _pool(x):
    """Non-overlapping means and standard deviations. Never pad a partial bin."""

    def avg(a):
        return F.avg_pool1d(
            a.transpose(1, 2), STRIDE, STRIDE, ceil_mode=True, count_include_pad=False
        ).transpose(1, 2)

    mean = avg(x)
    std = (avg(x.square()) - mean.square()).clamp_min(1e-6).sqrt()
    return torch.cat([mean, std], dim=-1)


def _rotate(x):
    # Only differences enter dot products. Rebase every tile at zero.
    n, d = x.shape[-2:]
    u = torch.arange(n, device=x.device, dtype=torch.float32)
    omega = 10000.0 ** (
        -torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d
    )
    angles = u[:, None] * omega
    c, s = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    a, b = x.chunk(2, -1)
    return torch.cat((a * c - b * s, a * s + b * c), -1)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.heads = cfg.heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, global_cond, band):
        b, t, d = x.shape
        sa, ba, ga, sf, bf, gf = self.mod(global_cond).unsqueeze(1).chunk(6, -1)
        h = self.norm(x) * (1 + sa) + ba
        q, k, v = (
            self.qkv(h)
            .view(b, t, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        h = F.scaled_dot_product_attention(_rotate(q), _rotate(k), v, attn_mask=band)
        x = x + ga.tanh() * self.out(h.transpose(1, 2).reshape(b, t, d))
        return x + gf.tanh() * self.ff(self.norm(x) * (1 + sf) + bf)


class LongFlow(nn.Module):
    """Global input-only features, local vector field, synchronous ODE steps."""

    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.style_in = nn.Sequential(
            nn.Linear(2 * COARSE, d), nn.SiLU(), nn.Linear(d, d)
        )
        self.style_scores = nn.Linear(d, SLOTS)
        self.slot = nn.Parameter(torch.randn(SLOTS, d) * 0.02)
        self.style_norm = nn.LayerNorm(d)
        self.plan_in = nn.Linear(2 * (COARSE + 4 * EFFECTORS), d)
        self.past = nn.GRU(d, d // 2, 2, batch_first=True)
        self.future = nn.GRU(d, d // 2, 2, batch_first=True)
        self.plan_norm = nn.LayerNorm(d)
        self.rig = nn.Linear(73 * 3, d)
        self.time = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.cond = nn.Linear(COARSE + 4 * EFFECTORS + STATE + LOCKS, d)
        self.state = nn.Linear(STATE, d)
        self.style_attn = nn.MultiheadAttention(d, cfg.heads, batch_first=True)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.read = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, STATE))

    @property
    def device(self):
        return self.slot.device

    def style(self, reference):
        """Online softmax over all bins of an input or a reference, [B,8,D]."""
        if (
            reference.ndim != 3
            or reference.size(1) == 0
            or reference.size(-1) != COARSE
        ):
            raise ValueError("Expected a non-empty [batch, time, 212] reference")
        peak = total = value = None
        for part in reference.split(self.cfg.plan_chunk * STRIDE, dim=1):
            h = self.style_in(_pool(part.to(self.device)))
            scores = self.style_scores(h).transpose(1, 2).float()
            m = scores.amax(-1, keepdim=True)
            if peak is not None:
                m = torch.maximum(peak, m)
            w = (scores - m).exp()
            s = w.sum(-1, keepdim=True)
            y = w @ h.float()
            if peak is not None:
                scale = (peak - m).exp()
                s = s + total * scale
                y = y + value * scale
            peak, total, value = m, s, y
        return self.style_norm((value / total).to(h.dtype) + self.slot)

    def plan(self, controls):
        """Two directional scans, carrying both GRU layers across bin chunks."""
        parts = controls.split(self.cfg.plan_chunk * STRIDE, dim=1)

        def scan(layer, back):
            state = None
            outputs = []
            for part in reversed(parts) if back else parts:
                x = self.plan_in(_pool(part.to(self.device)))
                y, state = layer(x.flip(1) if back else x, state)
                outputs.append((y.flip(1) if back else y).to(controls.device))
            return torch.cat(outputs[::-1] if back else outputs, 1)

        return torch.cat([scan(self.past, False), scan(self.future, True)], -1)

    def _clock(self, t, rig, style):
        freq = 10000.0 ** (-torch.arange(64, device=self.device) / 64.0)
        phase = t.to(self.device).reshape(-1, 1) * 1000 * freq
        return (
            self.time(torch.cat([phase.cos(), phase.sin()], -1))
            + self.rig(rig.to(self.device).flatten(1))
            + style.mean(1)
        )

    def _tile(self, z, cond, plan, style, clock, offset):
        idx = torch.arange(z.size(1), device=plan.device) + offset
        h = self.cond(cond) + self.plan_norm(
            plan.index_select(1, idx // STRIDE).to(self.device)
        )
        x = self.state(z) + h + self.style_attn(h, style, style, need_weights=False)[0]
        pos = torch.arange(z.size(1), device=self.device)
        band = (pos[:, None] - pos[None, :]).abs() <= self.cfg.radius
        for layer in self.blocks:
            x = layer(x, clock, band)
        return self.read(x)

    def _inputs(self, coarse, rig, targets, known, keep, style):
        if coarse.ndim != 3 or coarse.shape[-1] != COARSE or not coarse.shape[1]:
            raise ValueError("Expected nonempty [batch, time, 212] controls")
        b, n, _ = coarse.shape
        if rig.shape != (b, 73, 3):
            raise ValueError("Expected offsets [batch,73,3]")
        if targets is None:
            targets = coarse.new_zeros(b, n, EFFECTORS, 4)
        if targets.shape != (b, n, EFFECTORS, 4):
            raise ValueError("Expected [B,T,4,4] contacts")
        mask = targets[..., 3:]
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Use binary contact flags")
        paths = torch.cat([torch.where(mask.bool(), targets[..., :3], 0.0), mask], -1)
        controls = torch.cat([coarse, paths.flatten(2)], -1)
        if (keep is None) != (known is None):
            raise ValueError("Supply both known motion and its mask")
        if keep is None:
            keep = coarse.new_zeros(b, n, LOCKS, dtype=torch.bool)
            known = coarse.new_zeros(b, n, STATE)
        if (
            keep.shape != (b, n, LOCKS)
            or keep.dtype != torch.bool
            or known.shape != (b, n, STATE)
        ):
            raise ValueError("Expected bool [B,T,74] mask and [B,T,441] motion")
        frozen = expand_locks(keep)
        visible = torch.where(frozen, known, 0.0)
        if style is None:
            style = self.style(coarse)
        if style.shape != (b, SLOTS, self.cfg.width):
            raise ValueError("Style shape mismatch")
        cond = torch.cat([controls, visible, keep.to(coarse.dtype)], -1)
        return cond, self.plan(controls), style.to(self.device), visible, frozen

    def _field(self, z, t, rig, prepared, core, reverse=False):
        cond, plan, style, _, frozen = prepared
        n = z.size(1)
        h = self.cfg.halo
        clock = self._clock(t, rig, style)
        starts = range(0, n, core)
        out = torch.empty_like(z)
        for a in reversed(starts) if reverse else starts:
            b = min(a + core, n)
            l = max(0, a - h)
            r = min(n, b + h)
            v = self._tile(
                z[:, l:r].to(self.device),
                cond[:, l:r].to(self.device),
                plan,
                style,
                clock,
                l,
            )
            out[:, a:b] = v[:, a - l : b - l].to(z.device)
        return out.masked_fill(frozen, 0.0)

    def flow_loss(
        self,
        goal,
        coarse,
        rig,
        *,
        targets=None,
        known=None,
        keep=None,
        style=None,
        noise=None,
        t=None,
        core=None,
        return_estimate=False,
    ):
        """Rectified conditional flow, mean per free scalar. Use GPU inputs in training."""
        prepared = self._inputs(coarse, rig, targets, known, keep, style)
        visible, frozen = prepared[-2:]
        if goal.shape != visible.shape:
            raise ValueError("Expected [B,T,441] clean motion")
        if noise is None:
            noise = torch.randn_like(goal)
        if t is None:
            t = torch.rand(len(goal), device=goal.device)
        u = t.reshape(-1, 1, 1)
        z = torch.where(frozen, visible, (1 - u) * noise + u * goal)
        v = self._field(z, t, rig, prepared, core or self.cfg.core)
        err = (v - (goal - noise)).masked_fill(frozen, 0.0)
        loss = err.square().sum() / (~frozen).sum().clamp_min(1)
        if return_estimate:
            return loss, z + (1 - u) * v
        return loss

    @torch.no_grad()
    def sample(
        self,
        coarse,
        rig,
        *,
        targets=None,
        known=None,
        keep=None,
        style=None,
        noise=None,
        steps=16,
        core=None,
        reverse=False,
    ):
        """Keep input and trajectory on CPU for bounded device working memory."""
        if steps < 1 or (core is not None and core < 1):
            raise ValueError("Positive steps and core required")
        prepared = self._inputs(coarse, rig, targets, known, keep, style)
        visible, frozen = prepared[-2:]
        if noise is None:
            noise = torch.randn_like(visible)
        if noise.shape != visible.shape:
            raise ValueError("Expected [B,T,441] noise")
        z = torch.where(frozen, visible, noise)
        for i in range(steps):
            t = z.new_full((len(z),), i / steps)
            v = self._field(z, t, rig, prepared, core or self.cfg.core, reverse)
            z = z + v / steps
        return z


def style_loss(a, b, labels, temperature=0.1):
    """Supervised contrast between style banks from different takes.

    The two batches must have matching style labels in matching rows.
    Repeated labels across the batch are positives, not false negatives.
    """
    if (
        a.shape != b.shape
        or a.ndim != 3
        or a.shape[1] != SLOTS
        or labels.shape != (a.shape[0],)
    ):
        raise ValueError("Use paired [B,8,D] banks and [B] style labels")
    return _contrast(a, b, labels, temperature)


def _contrast(a, b, labels, temperature):
    if temperature <= 0 or labels.unique().numel() < 2:
        raise ValueError("Use a positive temperature and at least two different styles")
    u, v = [F.normalize(x.flatten(1).float(), dim=-1) for x in (a, b)]
    pos = (labels[:, None] == labels[None, :]).to(a.device)
    target = pos.float() / pos.sum(1, keepdim=True)
    scores = u @ v.T / temperature
    return 0.5 * (F.cross_entropy(scores, target) + F.cross_entropy(scores.T, target))


class FineStyle(nn.Module):
    """Training-only judge of articulation, independent of the coarse root frame.

    Pretrain with paired same-style performances. Freeze for generator
    supervision. Never use this same judge as the only evaluation metric.
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(864, 128, 5, 2, 2),
            nn.SiLU(),
            nn.Conv1d(128, 128, 5, 2, 2),
            nn.SiLU(),
            nn.Conv1d(128, 128, 5, 2, 2),
            nn.SiLU(),
        )
        self.read = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128))

    def forward(self, state):
        if state.ndim != 3 or state.shape[-1] != STATE or state.size(1) < 1:
            raise ValueError("Expected nonempty [B,T,441] motion")
        r = state[..., 9:].float().reshape(*state.shape[:2], 72, 2, 3)
        # Normalize the two columns before supervision, as in the final decoder.
        x = F.normalize(r[..., 0, :], dim=-1, eps=1e-5)
        z = F.normalize(torch.linalg.cross(x, r[..., 1, :]), dim=-1, eps=1e-5)
        q = torch.cat([x, torch.linalg.cross(z, x)], -1).flatten(2)
        diff = q.diff(dim=1, prepend=q[:, :1])
        h = self.features(torch.cat((q, 10 * diff), -1).transpose(1, 2))
        stats = torch.cat((h.mean(-1), h.std(-1, correction=0)), -1)
        return F.normalize(self.read(stats).float(), dim=-1)

    def pair_loss(self, left, right, labels, temperature=0.1):
        if len(left) != len(right) or labels.shape != (len(left),):
            raise ValueError("Pair batches by style label")
        return _contrast(self(left), self(right), labels, temperature)

    def drift_loss(self, estimate, reference, t, window=120):
        """Match separated ends to a same-style fine reference and to one another."""
        if any(p.requires_grad for p in self.parameters()):
            raise ValueError("Freeze the pretrained judge before supervising the flow")
        if (
            window < 1
            or estimate.size(1) < 2 * window
            or len(reference) != len(estimate)
            or t.shape != (len(estimate),)
        ):
            raise ValueError(
                "Expected two disjoint windows, one reference and time per sample"
            )
        ok = t >= 0.5
        if not ok.any():
            return estimate.sum() * 0.0
        a = self(estimate[ok, :window])
        b = self(estimate[ok, -window:])
        with torch.no_grad():
            ref = self(reference[ok])
        return (1 - (a * ref + b * ref + a * b).sum(-1) / 3).mean()
