"""Optional optimization of a sampled body, with sparse intent only.

A proximity term regularizes changes relative to the flow sample. The FK
point penalty is soft. Use intent.resolve(strict=True) on the output for
confirmed scene contacts, rejecting infeasible events.
"""

import torch

from .kinematics import FPS
from .objective import project6
from .weak_intent import avg, axes, norm


@torch.enable_grad()
def guide(objective, sample, raw, clock, valid, *, steps=32, contacts=None, flat=True):
    """Optimize in the sample's initial frame. Not a differentiable sampler.

    Requires trailing padding, 0 as the first key, and the last valid frame
    as the final key. Digits are unchanged. No unobserved fine target.
    """
    if (
        not isinstance(steps, int)
        or steps < 1
        or sample.shape != (*valid.shape, 441)
        or raw.shape != (*clock.shape, 21)
    ):
        raise ValueError("Incompatible shape or steps")
    seed = sample.detach().float().masked_fill(~valid[..., None], 0)
    b, n = valid.shape
    i = torch.arange(b, device=seed.device)[:, None]
    m = clock >= 0
    t = clock.clamp_min(0)
    x = raw.detach().float().masked_fill(~m[..., None], 0)
    if (
        not m.shape[1]
        or valid.dtype != torch.bool
        or clock.dtype != torch.long
        or not (
            (clock[:, 0] == 0).all()
            and (clock.max(1).values + 1 == valid.sum(1)).all()
            and ((~m[:, 1:]) | (m[:, :-1] & (clock.diff(dim=1) > 0))).all()
            and (~valid[:, 1:] | valid[:, :-1]).all()
        )
    ):
        raise ValueError("Intent must cover the valid sequence")
    dt = t.diff(dim=1, prepend=t[:, :1]).clamp_min(0) / FPS
    facing = axes(x[..., 3], 1)
    ref = x[..., 9:].unflatten(-1, (4, 3)) @ facing.transpose(-1, -2)
    init = project6(seed[..., 3:147].unflatten(-1, (24, 6)))
    start = torch.cat((init[..., 2], init[..., 0]), -1).flatten(-2)
    pose = torch.zeros_like(start, requires_grad=True)
    drift = torch.zeros_like(seed[..., :3], requires_grad=True)
    if contacts is not None:
        bb, f, j, xyz = contacts
        if not (
            len(bb)
            and xyz.shape == (len(bb), 3)
            and (bb >= 0).all()
            and (f >= 0).all()
            and (j >= 0).all()
            and (j < 24).all()
            and valid[bb, f].all()
        ):
            raise ValueError("Invalid event")
        xyz = xyz.detach()
    opt = torch.optim.Adam([pose, drift], lr=0.072, foreach=False)
    mask = m[..., None]
    edges = valid[:, 1:] & valid[:, :-1]
    pair = m[:, 1:] & m[:, :-1]
    stride = dt[:, 1:, None]
    # Near-stationary low ankle chords are weak support evidence only.
    walk = ref[:, :, 2:, :].clone()
    walk[..., 1] += x[..., 2, None]
    walk[..., [0, 2]] += (x[..., :2] * dt[..., None]).cumsum(1)[:, :, None]
    local_speed = norm(walk.diff(dim=1)) / stride.clamp_min(1 / FPS)
    support = (
        (walk[:, 1:, :, 1] < 0.135)
        & (walk[:, :-1, :, 1] < 0.135)
        & (local_speed < 0.45)
        & pair[..., None]
    )
    index = torch.searchsorted(
        clock.masked_fill(~m, n + 1),
        torch.arange(n, device=seed.device).expand(b, -1).contiguous(),
    )
    plant = (
        support[i, (index[:, 1:] - 1).clamp(0, max(0, t.size(1) - 2))]
        if t.size(1) > 1
        else torch.zeros((b, n - 1, 2), device=seed.device, dtype=torch.bool)
    )

    def state():
        s = seed[..., :3] + drift * seed.new_tensor([0.20, 0.09, 0.20])
        return torch.cat((s, start + pose, seed[..., 147:]), -1).masked_fill(
            ~valid[..., None], 0
        )

    for it in range(steps):
        opt.param_groups[0]["lr"] = 0.052 * (1 - it / steps) ** 0.75
        pred = state()
        body = objective.fk(pred[..., 3:147])
        hand = body.index_select(2, objective.fk.tips)[i, t]
        # Endpoint tubes and relative displacement preserve content and rhythm.
        err = hand - ref
        loss = avg((norm(err) - 0.045).relu().square(), mask)
        loss = loss + 0.55 * avg(norm(err.diff(dim=1)).square(), pair[..., None])
        loss = (
            loss
            + 0.011 * avg(pose.square(), valid[..., None])
            + 0.001 * avg(drift.square(), valid[..., None])
        )
        shift = pred[..., :2].cumsum(1) - pred[:, :1, :2]
        root = torch.stack((shift[..., 0] / FPS, pred[..., 2], shift[..., 1] / FPS), -1)
        world = body + root[:, :, None]
        loss = loss + 0.85 * avg(
            norm(world.diff(n=2, dim=1)).square(),
            (edges[:, 1:] & edges[:, :-1])[..., None],
        )
        loss = loss + 0.012 * avg(pose.diff(dim=1).square(), edges[..., None])
        if flat:
            y = world[..., 1]
            feet = world[:, :, [22, 18], :]
            loss = loss + 2.0 * avg((0.008 - y).relu().square().sum(-1), valid)
            loss = loss + 1.7 * avg(
                (feet[:, 1:, :, 1] - 0.082).square() * plant, edges[..., None]
            )
            loss = loss + 5.0 * avg(
                norm(feet.diff(dim=1)).square() * plant, edges[..., None]
            )
        if contacts is not None:
            loss = loss + 1.5 * (world[bb, f, j] - xyz).square().sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return state().detach()
