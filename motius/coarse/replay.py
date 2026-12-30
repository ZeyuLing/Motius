"""Training on generated histories, in the same coordinates as streaming inference."""

from __future__ import annotations

import torch

from .objective import training_inputs


@torch.no_grad()
def trajectory(net, noise, c, valid, t, steps):
    """Evaluate the current network on a fixed Euler grid and sample its path at t.

    Each prediction only sees one window of controls. A sampled time inside
    a step uses the velocity at its left endpoint, exactly as in sampling.
    No gradient or mixed precision weight cache crosses into the student loss.
    """
    if steps < 1:
        raise ValueError("Need at least one flow step")
    z = at = noise
    hidden = torch.zeros_like(valid)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=noise.is_cuda):
        for i in range(steps):
            tau = i / steps
            clean = net(z, torch.full_like(t, tau), c, valid, hidden)
            z_next = z.lerp(clean, 1 / (steps - i))
            fraction = (t * steps - i).clamp(0.0, 1.0)[:, None, None]
            at = torch.where(fraction > 0, z.lerp(z_next, fraction), at)
            z = z_next
    return at, z


def combine(left, right):
    """Concatenate training tuples, including optional moving bases."""
    if left is None:
        return None
    if isinstance(left, tuple):
        return tuple(combine(a, b) for a, b in zip(left, right, strict=True))
    return torch.cat((left, right), dim=0)


@torch.no_grad()
def prior_window(net, inputs, width, overlap, steps, *, cached=None, noise=None):
    """Select the next window in the same recording, falling back to a first window.

    Returns the ordinary training tuple, the *loss* exclusion and the generated
    predecessor. Model-visible known frames are different in cached mode.
    """
    z, t, c, valid, known, y, full, frames = inputs
    advance = width - overlap
    if not 2 <= overlap < width or width + advance != valid.shape[1]:
        raise ValueError("Need consecutive overlapping windows")
    if noise is None:
        noise = torch.randn_like(z[:, :width])
    partial, complete = trajectory(net, noise, c[:, :width], valid[:, :width], t, steps)
    n = len(t)
    if cached is None:
        cached = torch.rand_like(t) < 0.5
    # A short recording must always have a supervised suffix.
    use = valid[:, width]
    start = torch.where(use, advance, 0)
    time = torch.arange(width, device=t.device)
    indices = start[:, None] + time
    row = torch.arange(n, device=t.device)[:, None]

    def current(x):
        return x[row, indices]

    if frames is not None:
        frames = tuple(current(x) for x in frames)
    # Clean history is held fixed throughout denoising. For a rolling cache
    # only the committed half stays fixed. Feed that region at its true
    # noise level without the known token used for a clean prefix.
    count = torch.where(cached, overlap - overlap // 2, overlap)
    carry = use[:, None] & (time < count[:, None])
    mark = current(known) & ~use[:, None]
    clean_known = mark | (carry & ~cached[:, None])
    visible = torch.where(cached[:, None, None], partial, complete)[:, -overlap:]
    proposal = current(z)
    head = torch.where(carry[:, :overlap, None], visible, proposal[:, :overlap])
    state = torch.cat((head, proposal[:, overlap:]), dim=1)
    prepared = (
        state,
        t,
        current(c),
        current(valid),
        clean_known,
        current(y),
        full,
        frames,
    )
    return prepared, carry, complete[:, -overlap:]


def streaming_inputs(net, bank, stats, opts, *, return_controls=False):
    """Preserve the batch budget. Roll only the requested subset without gradients."""
    m, w, o = opts.stream_batch, opts.frames, opts.stream_overlap

    def draw(n, size, history):
        batch = bank.sample(n, size, views=not opts.one_view)
        prepared = training_inputs(
            batch,
            stats,
            opts.detail,
            history,
            opts.jitter,
            opts.moving_frames,
            opts.gravity_dropout,
            opts.prefix_noise,
        )

        return prepared, batch[0]

    # A disabled clean prefix avoids injecting a GT observation into the
    # synthetic previous window or the uncommitted tail of a cached window.
    first, carry, prior = prior_window(
        net, draw(m, 2 * w - o, 0.0)[0], w, o, opts.roll_steps
    )
    if m < opts.batch:
        ordinary, controls = draw(opts.batch - m, w, opts.history)
        prepared = combine(first, ordinary)
    else:
        if return_controls:
            raise ValueError("Clean observations require ordinary paired windows")
        prepared = first
    if return_controls:
        return prepared, (carry, prior), controls
    return prepared, (carry, prior)


def history_loss_inputs(pred, prepared, history):
    """Use the actual prior residual in differences that cross the boundary.

    Do not backpropagate into the old window. Clean prefixes from the ordinary
    part of the batch retain their zero residual. All other gradients are
    unchanged, including those within the live portion of the new window.
    """
    carry, prior = history
    m, o = prior.shape[:2]
    z, t, c, valid, known, y, full, frames = prepared
    ignored = torch.cat((known[:m] | carry, known[m:]))
    head = torch.where(carry[:, :o, None], prior, pred[:m, :o])
    changed = torch.cat((head, pred[:m, o:]), dim=1)
    pred = torch.cat((changed, pred[m:]), dim=0)
    return (
        pred,
        (z, t, c, valid, ignored, y, full, frames),
        torch.cat((known[:m] & ~carry, known[m:])),
    )
