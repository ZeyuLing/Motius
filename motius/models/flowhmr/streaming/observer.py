"""Causal, heading-equivariant motion filtering at 30 Hz for a 22-joint body.

Inputs are world joint positions (metres, Y up) and world joint rotations.
The state is per stream. Passing None resets the horizontal origin and the
filter history. The filter never changes bone lengths or scales the body.
"""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

PARENTS = (0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
CONTACT = (7, 8, 10, 11)


def delay(x, n):
    d = min(x.shape[1], n)
    return torch.cat((x[:, :1].expand(-1, d, *x.shape[2:]), x[:, :-d]), 1)


def stencil():
    """Endpoint regressions of several time scales, including constant and linear motion."""
    rows = []
    for width, degree, lag in [
        (1, 0, 0),
        (3, 0, 1),
        (5, 1, 0.20),
        (8, 1, 0.55),
        (11, 2, 0.30),
        (11, 1, 1.6),
    ]:
        t = torch.arange(1 - width, 1, dtype=torch.float64) + lag
        poly = torch.stack([t**i for i in range(degree + 1)], 1)
        taps = torch.linalg.pinv(poly)[0]
        rows.append(F.pad(taps, (11 - width, 0)))
    return torch.stack(rows).float()


def tangent(r):
    return 0.5 * torch.stack(
        (
            r[..., 2, 1] - r[..., 1, 2],
            r[..., 0, 2] - r[..., 2, 0],
            r[..., 1, 0] - r[..., 0, 1],
        ),
        -1,
    )


def retract(d):
    # Cayley retraction with a finite derivative at zero.
    x, y, z = (0.5 * d).unbind(-1)
    a = x * x
    b = y * y
    c = z * z
    dxy = x * y
    dxz = x * z
    dyz = y * z
    M = torch.stack(
        (
            -(b + c),
            dxy - z,
            dxz + y,
            dxy + z,
            -(a + c),
            dyz - x,
            dxz - y,
            dyz + x,
            -(a + b),
        ),
        -1,
    )
    return torch.eye(3, dtype=d.dtype, device=d.device) + (M * (2 / (1 + a + b + c))[..., None]).unflatten(
        -1, (3, 3)
    )


class MotionState(NamedTuple):
    positions: torch.Tensor
    rotations: torch.Tensor
    hidden: torch.Tensor
    feet: torch.Tensor
    path: torch.Tensor


class MotionObserver(nn.Module):
    """Filter world rotations, perform FK, and integrate ground-relative motion."""

    def __init__(self, hidden=192):
        super().__init__()
        P = torch.tensor(PARENTS)
        A = torch.zeros(22, 22)
        for j in range(1, 22):
            k = j
            while k:
                A[j, k] = 1.0
                k = PARENTS[k]
        self.register_buffer("parents", P)
        self.register_buffer("chain", A)
        self.register_buffer("contact", torch.tensor(CONTACT))
        self.register_buffer("kernels", stencil())
        self.embed = nn.Sequential(
            nn.Linear(22 * 21 + 13, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(hidden, hidden),
        )
        self.gru = nn.GRU(hidden, hidden, 2, batch_first=True)
        self.readout = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 23 * 6 + 22 * 3 + 1 + 7),
        )
        nn.init.normal_(self.readout[-1].weight, std=0.002)
        nn.init.zeros_(self.readout[-1].bias)

    def prepare(self, x, q):
        pelvis = x[:, :, :1]
        rel = x - pelvis
        R = q[:, :, 0]
        up = R[:, :, 1, :]
        vp = (pelvis - delay(pelvis, 1)) * 30.0
        recent = (pelvis - delay(pelvis, 4)) * 7.5
        local = (R[:, :, None].mT @ q)[..., :2]
        basis = []
        for n in (1, 4):
            v = (rel - delay(rel, n)) @ R * (30.0 / n)
            w = tangent(q.mT @ delay(q, n)) * (8.0 / n)
            basis.extend([v.flatten(2), w.flatten(2)])
        heading = F.normalize(R[:, :, [0, 2], 0], dim=-1, eps=1e-5)
        # When the right axis is vertical, use the projected forward axis.
        front = R[:, :, [0, 2], 2]
        fallback = F.normalize(torch.stack([front[..., 1], -front[..., 0]], -1), dim=-1)
        heading = torch.where(R[:, :, 1, 0].abs()[..., None] > 0.995, fallback, heading)
        M = torch.stack([heading, torch.stack([-heading[..., 1], heading[..., 0]], -1)], -1)
        vel = (vp[..., ::2] @ M).squeeze(2)
        speed = (recent[..., ::2] @ M).squeeze(2)
        f = x.index_select(2, self.contact)
        foot_speed = (f - delay(f, 1)).norm(dim=-1) * 30.0
        feat = torch.cat(
            (
                local.flatten(2),
                (rel @ R).flatten(2) * 2,
                *basis,
                up,
                vel,
                speed,
                vp[..., 1],
                pelvis[..., 1],
                foot_speed,
            ),
            -1,
        ).clamp(-6, 6)
        return feat, M, vp[:, :, 0, ::2]

    def forward(self, positions, rotations, state=None):
        if positions.ndim != 4 or positions.shape[2:] != (22, 3) or positions.shape[1] == 0:
            raise ValueError("Expected nonempty [B,T,22,3] positions")
        if rotations.shape != positions.shape + (3,):
            raise ValueError("Expected [B,T,22,3,3] world rotations")
        n = positions.shape[1]
        if state is None:
            x = torch.cat((positions[:, :1].expand(-1, 10, -1, -1), positions), 1)
            q = torch.cat((rotations[:, :1].expand(-1, 10, -1, -1, -1), rotations), 1)
        else:
            x = torch.cat((state.positions, positions), 1)
            q = torch.cat((state.rotations, rotations), 1)
        feat, M, raw = self.prepare(x[:, -n - 4 :], q[:, -n - 4 :])
        M = M[:, -n:]
        h, hidden = self.gru(self.embed(feat[:, -n:]), None if state is None else state.hidden)
        y = self.readout(h).float()
        logits, innov, dy, fusion = y.split((138, 66, 1, 7), dim=-1)
        weight = logits.reshape(*y.shape[:2], 23, 6).softmax(-1)
        # A causal FIR bank in the current joint's tangent space. It has
        # no branch cut at +/-pi and does not require storing future frames.
        kernel = weight @ self.kernels
        qw = q.flatten(-2).unfold(1, 11, 1)
        filtered = (qw * kernel[:, :, :22, None, :]).sum(-1).unflatten(-1, (3, 3))
        d = tangent(rotations.mT @ filtered)
        correction = d + 0.095 * innov.reshape(*d.shape).tanh()
        world = rotations @ retract(correction)
        bone = positions - positions.index_select(2, self.parents)
        change = (world @ rotations.mT).index_select(2, self.parents)
        relative = self.chain @ (change @ bone.unsqueeze(-1)).squeeze(-1)
        height = (x[:, :, 0, 1].unfold(1, 11, 1) * kernel[:, :, 22]).sum(-1, keepdim=True) + 0.030 * dy.tanh()
        feet = relative.index_select(2, self.contact)[..., ::2]
        prior = feet[:, :1] if state is None else state.feet
        support = (torch.cat([prior, feet[:, :-1]], 1) - feet) * 30
        options = torch.cat([raw[:, -n:, None, :], support], 2)
        # Bound horizontal speed without biasing the heading.
        options = options * (7 / options.norm(dim=-1, keepdim=True).clamp_min(7))
        conf = fusion[..., :5].softmax(-1)
        delta = (fusion[..., 5:].tanh().unsqueeze(2) @ M.mT).squeeze(2) * 0.65
        v = (options * conf.unsqueeze(-1)).sum(2) + delta
        if state is None:
            path = F.pad(v[:, 1:].cumsum(1) / 30, (0, 0, 1, 0))
        else:
            path = state.path + v.cumsum(1) / 30
        root = torch.cat([path[:, :, :1], height, path[:, :, 1:]], -1)
        result = relative + root[:, :, None]
        new = MotionState(
            x[:, -10:].clone(),
            q[:, -10:].clone(),
            hidden,
            feet[:, -1:].clone(),
            path[:, -1:].clone(),
        )
        return result, world, new, conf, correction

    def to_local(self, world):
        local = world.index_select(2, self.parents[1:]).mT @ world[:, :, 1:]
        return torch.cat((world[:, :, :1], local), 2)

    def forward_kinematics(self, rot6d, rest, trans):
        """Place the 22 body joints using the shape observed at each frame.

        The root rotation is global. All other rotations are local. FlowHMR
        flattens the first two matrix columns in row-major order. The other
        joints, if supplied, are left out of the body solve.
        """
        if rot6d.ndim != 4 or rot6d.shape[2] < 22 or rot6d.shape[3] != 6:
            raise ValueError("Expected [B,T,J,6] rotations for at least 22 joints")
        b, t = rot6d.shape[:2]
        if rest.shape != (b, t, 22, 3) or trans.shape != (b, t, 3):
            raise ValueError("Expected aligned rest joints and body translations")
        a, c = rot6d[:, :, :22].unflatten(-1, (3, 2)).unbind(-1)
        a = F.normalize(a, dim=-1)
        c = F.normalize(c - (a * c).sum(-1, keepdim=True) * a, dim=-1)
        local = torch.stack((a, c, torch.linalg.cross(a, c)), -1)
        world = [local[:, :, 0]]
        for j, parent in enumerate(PARENTS[1:], 1):
            world.append(world[parent] @ local[:, :, j])
        world = torch.stack(world, 2)
        offsets = rest - rest.index_select(2, self.parents)
        bones = (world.index_select(2, self.parents) @ offsets.unsqueeze(-1)).squeeze(-1)
        return trans[:, :, None] + rest[:, :, :1] + self.chain @ bones, world

    def filter_body(self, rot6d, rest, trans, state=None):
        """Update a decoded body, preserving finger rotations and the current shape.

        The emitted stream starts with the pelvis at the horizontal origin.
        Give each track its own state, in the order that frames were received.
        """
        if state is not None and state.positions.shape[0] != len(rot6d):
            raise ValueError("Reset motion state before changing batch size")
        x, r = self.forward_kinematics(rot6d, rest, trans)
        p, w, state, support, _ = self.forward(x, r, state)
        local = self.to_local(w)[..., :2].flatten(-2)
        rotations = torch.cat([local, rot6d[:, :, 22:]], 2)
        return rotations, p[:, :, 0] - rest[:, :, 0], p, support, state
