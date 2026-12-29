"""Online limb refinement with a fixed history for each input stream."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .observer import PARENTS, delay, retract, tangent


class ReachObservation(NamedTuple):
    """A chunk of length T with a leading batch dimension B.

    Positions have shape (B,T,22,3) in metres. Each skeleton carries 22
    world rotations (B,T,22,3,3). All four poses and the camera must refer
    to the same frame. Each line contains a 3D direction and a direction
    recovered from image landmarks, both expressed in the world frame.
    """

    positions: Tensor
    rotations: Tensor
    proposal: Tensor
    fast: Tensor
    raw: Tensor
    lines: Tensor  # (B,T,10,6) in LINE_JOINTS order
    camera: Tensor  # (B,T,3,3), world to camera
    quality: Tensor  # (B,T,5)
    contact: Tensor  # (B,T,4)
    moving: Tensor  # (B,T,1)


class ReachOutput(NamedTuple):
    positions: Tensor
    rotations: Tensor
    correction: Tensor


LINE_JOINTS = (1, 2, 4, 5, 7, 8, 16, 17, 18, 19)
_SHAPES = ((22, 3), *((22, 3, 3),) * 4, (10, 6), (3, 3), (5,), (4,), (1,))


def _validate(obs: ReachObservation) -> None:
    shape = obs.positions.shape[:2]
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("Expected a non-empty batch and time axis")
    for key, value, trailing in zip(obs._fields, obs, _SHAPES):
        if value.shape != (*shape, *trailing):
            raise ValueError(
                f"Invalid {key} shape {tuple(value.shape)}, expected {(*shape, *trailing)}"
            )


def _diff(x, k=1):
    return x - delay(x, k)


def _vec(A, v):
    return (A @ v.unsqueeze(-1)).squeeze(-1)


def _mag(x):
    return x.square().sum(-1, keepdim=True).clamp_min(1.0e-14).sqrt()


def _features(obs: ReachObservation) -> Tensor:
    p, R, Q, W, U, line, C, conf, contact, moving = obs
    n, t = p.shape[:2]

    def twist(q, r):
        return tangent(q.mT @ r)

    # The second prior is sharper. Learn whether its lead agrees with
    # observed direction over a range of earlier, non-overlapping intervals.
    high = twist(R, W)
    raw = twist(R, U)
    bare = twist(R, Q)
    spin = twist(delay(R, 1), R)
    swing = twist(delay(R, 3), R) / 3
    slow = twist(delay(R, 7), R) / 7
    v = _diff(p)
    rel = p - p[:, :, :1]
    wrist = rel[:, :, 20:22] - rel[:, :, 16:18]

    def local(x):
        return _vec(R.mT, x)

    a = local(_diff(v))
    u = local(v)
    rpm = local(_diff(rel))
    m = local(_diff(rel, 5) / 5.0)
    tangent_field = R.mT @ R[:, :, PARENTS]
    up = R[..., 1, :]
    lprior = R[:, :, LINE_JOINTS]
    camera = R.mT @ C.mT[:, :, None]
    normal = F.normalize(line[..., :3], dim=-1)
    side = F.normalize(line[..., 3:], dim=-1)
    extra = torch.cat(
        [
            _vec(lprior.mT, normal),
            _vec(lprior.mT, side),
            _vec(lprior.mT, _diff(normal)) * 5,
            _vec(lprior.mT, _diff(side, 2)) * 3,
            _mag(line[..., :3]) * 3.0,
            _mag(line[..., 3:]) * 3.0,
        ],
        -1,
    )
    full = extra.new_zeros(n, t, 22, extra.shape[-1])
    full[:, :, LINE_JOINTS] = extra
    global_ = torch.cat(
        (
            conf,
            contact,
            moving,
            _mag(_diff(wrist) * 30.0).squeeze(-1),
            _mag(v[:, :, 0]) * 30.0,
        ),
        -1,
    )
    global_ = global_[:, :, None].expand(-1, -1, 22, -1)
    linear = torch.cat(
        [
            high * 45.0,
            raw * 17.0,
            bare * 65.0,
            spin * 18.0,
            swing * 18.0,
            slow * 18.0,
            _diff(spin) * 19.0,
            _diff(high) * 45.0,
            _diff(raw) * 13.0,
            u * 26.0,
            a * 48.0,
            rpm * 26.0,
            m * 26.0,
            _mag(u) * 26.0,
            _mag(a) * 48.0,
            _mag(_diff(a)) * 50.0,
            _mag(m) * 26.0,
            _mag(slow) * 19.0,
            _mag(raw) * 15.0,
            _mag(high) * 45.0,
            _mag(bare) * 65.0,
            up,
            tangent_field[..., :2].flatten(-2),
            camera[..., 2],
            full,
            global_,
        ],
        -1,
    )
    assert linear.shape[-1] == 86, linear.shape
    return linear.clamp(-5.0, 5.0)


class _Mix(nn.Module):
    def __init__(self, width, stride):
        super().__init__()
        self.s = stride
        self.time = nn.Linear(width * 3, width, bias=False)
        self.core = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width, bias=False),
        )

    def forward(self, x, adj):
        # Separately observe recent motion and the adjacent bones.
        h = self.time(torch.cat([x, delay(x, self.s), adj @ x], -1))
        return x + 0.62 * self.core(h)


class ReachRefiner(nn.Module):
    """Causal forward kinematics for online reaching.

    Carry the returned history into the next call for the same actor.
    Start with None on an identity change or a discontinuity. World
    translations and terminal orientations are preserved.
    """

    # Seven lags in the input, seven across the temporal layers and
    # one for smoothing the change in rotation.
    past = 16

    def __init__(self, width=80, free=0.012):
        super().__init__()
        self.config = {"width": width, "free": free}
        pa = torch.tensor(PARENTS)
        adj = torch.eye(22)
        chain = torch.zeros(22, 22)
        for j in range(1, 22):
            adj[j, pa[j]] = adj[pa[j], j] = 1.0
            child = j
            while child:
                chain[j, child] = 1.0
                child = PARENTS[child]
        # All end-effectors retain their fused global frame.
        mask = (adj.sum(1) > 2).float()
        mask[0] = 1.0
        self.register_buffer("adj", adj / adj.sum(1, keepdim=True))
        self.register_buffer("chain", chain)
        self.register_buffer("pa", pa)
        self.register_buffer("mask", mask[None, None, :, None])
        self.register_buffer(
            "part",
            F.one_hot(
                torch.tensor(
                    [
                        0,
                        1,
                        1,
                        2,
                        3,
                        3,
                        2,
                        4,
                        4,
                        2,
                        5,
                        5,
                        6,
                        7,
                        7,
                        8,
                        9,
                        9,
                        10,
                        10,
                        11,
                        11,
                    ]
                ),
                12,
            ).float(),
        )
        self.project = nn.Sequential(
            nn.Linear(98, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.blocks = nn.ModuleList([_Mix(width, k) for k in (1, 2, 4)])
        self.decoder = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 9)
        )
        nn.init.normal_(self.decoder[-1].weight, std=0.003)
        nn.init.zeros_(self.decoder[-1].bias)

    def _refine(self, features, x, R):
        # Inputs before the first frame replicate that frame at each layer.
        length = x.size(1)
        u = self.part.expand(*features.shape[:-1], -1)
        y = self.project(torch.cat([features, u], -1))
        for b in self.blocks:
            y = b(y, self.adj)
        logits = self.decoder(y)
        # A convex blend of the two rotation priors plus bounded tangent
        # corrections. The shift is isotropic while the free correction is
        # expressed in each joint's own coordinates.
        coeff = logits[..., 3:]
        high, raw, bare, speed, _, slow = features[..., :18].split(3, -1)
        lead = torch.sigmoid(coeff[..., 0:1] + 0.2)
        h = lead * high / 45.0 + self.config["free"] * torch.tanh(logits[..., :3])
        h = (
            h
            + 0.14 * torch.tanh(coeff[..., 1:2]) * raw / 17.0
            + 0.45 * torch.tanh(coeff[..., 2:3]) * bare / 65.0
        )
        h = (
            h
            + 0.52 * torch.tanh(coeff[..., 3:4]) * slow / 18.0
            + 0.42 * torch.tanh(coeff[..., 4:5]) * (speed - slow) / 18.0
        )
        # Damp high-frequency fluctuations of the update, not the motion.
        h = h - 0.52 * torch.sigmoid(coeff[..., 5:6]) * _diff(h)
        h = h[:, -length:] * self.mask
        h = h * (0.135 / _mag(h).clamp_min(0.135))
        new = R @ retract(h)
        bone = x - x.index_select(2, self.pa)
        v = (new @ R.mT).index_select(2, self.pa)
        p = (self.chain @ _vec(v, bone)) + x[:, :, :1]
        return ReachOutput(p, new, h)

    def local_rotations(self, q: Tensor) -> Tensor:
        """Convert refined world orientations to the 22 local frames."""
        return torch.cat(
            [q[:, :, :1], q.index_select(2, self.pa[1:]).mT @ q[:, :, 1:]], 2
        )

    def forward(
        self, obs: ReachObservation, history: ReachObservation | None = None
    ) -> tuple[ReachOutput, ReachObservation]:
        _validate(obs)
        if history is None:
            window = obs
        else:
            _validate(history)
            if history.positions.shape[0] != obs.positions.shape[0]:
                raise ValueError("Reset reach history when the batch size changes")
            if history.positions.shape[1] > self.past:
                raise ValueError("Reach history exceeds the fixed context length")
            window = ReachObservation(
                *(torch.cat((a, b), dim=1) for a, b in zip(history, obs))
            )
        result = self._refine(_features(window), obs.positions, obs.rotations)
        state = ReachObservation(*(v[:, -self.past :].clone() for v in window))
        return result, state
