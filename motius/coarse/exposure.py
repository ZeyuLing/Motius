"""Paired body supervision at sampled states without changing the generator inputs."""

from __future__ import annotations

import torch

from .flow import BODY_DIM


@torch.no_grad()
def expose(net, inputs, n, steps, strength=1.0):
    """Use the student's own discretisation errors on the final n ordinary crops.

    The previous-window training subset occupies the head of the batch.
    Unknown clean rotations never enter a proposal. Their contribution is
    removed from the training interpolant before simulating the path.
    Keep the usual target, time and loss and hold conditioning fixed.
    """
    if n == 0 or strength == 0:
        return inputs
    z, time, c, mask, clean, y, *_ = inputs
    if not 0 < n <= len(z) or steps < 1 or not 0 <= strength <= 1:
        raise ValueError("Check replay batch, step count, and path weight")
    t, a, known, valid = time[-n:], c[-n:], clean[-n:], mask[-n:]
    from_z, truth = z[-n:], y[-n:]
    scale = t[:, None, None]
    initial = (from_z - scale * truth) / (1 - scale).clamp_min(0.0001)
    state = torch.where(known[..., None], from_z, initial)
    at = state
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
        for i in range(steps):
            proposal = net(state, torch.full_like(t, i / steps), a, valid, known)
            after = state.lerp(proposal, 1.0 / (steps - i))
            after = torch.where(known[..., None], from_z, after)
            p = (scale * steps - i).clamp(0.0, 1.0)
            at = torch.where(p > 0.0, state.lerp(after, p), at)
            state = after
    # Fade the correction at late times to keep fine, unobserved variables
    # stochastic and avoid approaching the 1/(1-t) singularity.
    ramp = ((0.90 - scale) * 5).clamp(0.0, 1.0) * strength
    active = (valid & ~known)[..., None] & (scale > 0.0) & (ramp > 0.0)
    body = from_z[..., :BODY_DIM]
    mixed = torch.where(active, body.lerp(at[..., :BODY_DIM], ramp), body)
    tail = torch.cat((mixed, from_z[..., BODY_DIM:]), -1)
    return (torch.cat((z[:-n], tail)), *inputs[1:])
