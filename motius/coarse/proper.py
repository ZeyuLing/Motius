"""Score the deployed stochastic two-step path on paired training windows.

Use two or three i.i.d. draws of one clip. With three draws a cyclic shift
visits every unordered pair once. With two draws it counts the pair twice,
which has the same average. Different draws share the condition, never noise.
The additional branch sees neither the supervised endpoint nor the prefix.
"""

from __future__ import annotations

import math

import torch

from .objective import masked, project6
from .space import change_state


def means(x, mask):
    count = mask.sum(-1).clamp_min(1)
    return (x * mask[:, None, :]).sum(-1) / count[:, None]


def paired_terms(pred, true, valid, full, fk):
    """Return [batch, 5] sample-to-target and sample-to-sample distances.

    Each clip has equal weight. Positions use metres, velocity uses metres
    per frame. A rotation distance is the Frobenius norm divided by sqrt(2).
    Additional joint rotations on body-only clips are ignored by the loss.
    """
    b, k, t, d = pred.shape
    if (
        k not in (2, 3)
        or t < 2
        or true.shape != (b, t, d)
        or valid.shape != (b, t)
        or full.shape != (b,)
    ):
        raise ValueError(
            "Two or three equally long samples and one target per window required"
        )
    if d != 438:
        raise ValueError("Expected a Vicon73 target")
    pose = torch.cat((true[:, None], pred), 1)
    R = project6(pose.unflatten(-1, (73, 6)))
    positions = fk(pose)

    def norm2(squared, eps=1e-4):
        return torch.sqrt(squared + eps**2) - eps

    def distance(delta_r, delta_p):
        dist2 = delta_p.square().sum(-1)
        mag = norm2(means(dist2.mean(-1), valid))
        joint = means(norm2(dist2).mean(-1), valid)
        speed = means(
            norm2(delta_p.diff(dim=2).square().sum(-1), 1.0e-5).mean(-1),
            valid[:, 1:] & valid[:, :-1],
        )
        angle = norm2(delta_r.square().sum((-1, -2)) * 0.5, 3.0e-4)
        body = means(angle[..., :24].mean(-1), valid)
        hands = means(angle[..., 24:].mean(-1), valid) * full[:, None]
        return torch.stack((mag, joint, speed, body, hands), -1).mean(1)

    def ref(x):
        return x[:, 1:] - x[:, :1]

    def pairs(x):
        x = x[:, 1:]
        return x - x.roll(1, 1)

    return distance(ref(R), ref(positions)), distance(pairs(R), pairs(positions))


def score(samples, truth, valid, full, fk, *, repulsion=1.0):
    """Unbiased energy estimator when repulsion is one. Zero is a control."""
    if not 0 <= repulsion <= 1:
        raise ValueError("Repulsion must be between zero and one")
    err, spread = paired_terms(samples, truth, valid, full, fk)

    def reduce(z):
        # Restrict the hand average to clips that contain that label.
        ok = valid.any(1)
        x = masked(z[:, 0], ok) * 0.5 + masked(z[:, 1], ok) * 0.5
        v = masked(z[:, 2], (valid[:, 1:] & valid[:, :-1]).any(1))
        r = masked(z[:, 3], ok)
        h = masked(z[:, 4], full & ok)
        return x + 3.0 * v + 0.12 * r + 0.04 * h

    match = reduce(err)
    pair = reduce(spread)
    energy = match - (0.5 * repulsion) * pair
    return energy, torch.stack((energy, match, pair)).detach()


def tolerance(pred, truth, raw, valid, fk):
    """Penalize each draw only outside the observed reconstruction error.

    The projector is fixed FK. For paired recordings, both curves and the
    recording use the moving yaw frame, so lengths have units of metres.
    Motion not captured by a lossy program can still have a nonzero residual.
    """
    if (
        pred.ndim != 4
        or truth.shape != pred.shape[:1] + pred.shape[2:]
        or valid.shape != truth.shape[:2]
        or raw.shape != (*valid.shape, 83)
    ):
        raise ValueError("Expected aligned draws, reference, mask and observations")
    obs = raw[..., 17:29].unflatten(-1, (4, 3))
    actual = fk(torch.cat((truth[:, None], pred), 1)).index_select(-2, fk.tips)
    diff = actual - obs[:, None]

    def error(x, keep):
        d = (x.square().sum(-1) + 1.0e-8).sqrt()
        # The tolerance is a measured number and never an input to the flow.
        loss = (d[:, 1:] - d[:, :1].detach()).clamp_min(0.0)
        return means(loss.mean(-1), keep).mean(1)

    position = error(diff, valid)
    velocity = error(diff.diff(dim=2), valid[:, 1:] & valid[:, :-1])
    return masked(position, valid.any(1)) + 0.5 * masked(
        velocity, (valid[:, 1:] & valid[:, :-1]).any(1)
    )


def precise_controls(raw, augmented, moving_frames, stats):
    """Use the clean 41 controls, preserving the paired optional drop mask."""
    from .flow import standardize
    from .space import moving

    c = standardize(moving(raw, moving_frames)[0], stats)
    return torch.cat((c[..., :41], augmented[..., 41:]), -1)


def ensemble(
    net,
    inputs,
    stats,
    fk,
    count,
    *,
    draws=3,
    repulsion=1.0,
    noise=None,
    controls=None,
    tether=0.0,
):
    """Additional training score for the ordinary crops at the end of a batch."""
    _, _, c, valid, _, target, full, frames = inputs
    if count <= 0 or count > len(c) or draws not in (2, 3):
        raise ValueError("Check ensemble size")
    obs = c[-count:]
    if controls is not None:
        if len(controls) < count or controls.shape[1:] != c.shape[1:]:
            raise ValueError("Batch size or observed channels do not match")
        raw_c = controls[-count:]
        obs = precise_controls(raw_c, obs, frames is not None, stats)
    if not math.isfinite(tether) or tether < 0 or (tether and controls is None):
        raise ValueError("Expected nonnegative coefficient with clean observations")
    obs = obs.repeat_interleave(draws, 0)
    mask = valid[-count:].repeat_interleave(draws, 0)
    known = torch.zeros_like(mask)
    clean = target[-count:]
    if noise is None:
        noise = torch.randn(
            count * draws, *clean.shape[1:], device=c.device, dtype=clean.dtype
        )
    elif noise.shape != (count * draws, *clean.shape[1:]):
        raise ValueError("Noise batch or window mismatch")
    t = target.new_zeros(count * draws)
    # The prefix and training diffusion state are deliberately unused.
    # Regress only through the final call to bound activation memory.
    raw = getattr(net, "module", net)
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=c.is_cuda),
    ):
        first = raw(noise, t, obs, mask, known)
        state = torch.lerp(noise, first, 0.5)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=c.is_cuda):
        second = net(state, t + 0.5, obs, mask, known)

    def physical(x):
        return x * stats["std"] + stats["mean"]

    def lift(x):
        return (
            None
            if frames is None
            else tuple(u[-count:].repeat_interleave(x, 0) for u in frames)
        )

    y = change_state(physical(clean), lift(1), inverse=True)
    pred = change_state(physical(second), lift(draws), inverse=True)
    samples = pred.unflatten(0, (count, draws))
    energy, log = score(
        samples, y, valid[-count:], full[-count:], fk, repulsion=repulsion
    )
    if controls is not None:
        gap = tolerance(samples, y, raw_c, valid[-count:], fk)
        energy = energy + tether * gap
        log = torch.cat([log, gap.detach()[None]])
    return energy, log
