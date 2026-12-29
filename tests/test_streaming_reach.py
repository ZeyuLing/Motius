import pytest
import torch

from motius.models.flowhmr.streaming.observer import retract
from motius.models.flowhmr.streaming.reach import ReachObservation, ReachRefiner


def observations(batch=2, frames=37):
    def sample(*shape):
        return torch.randn(batch, frames, *shape)

    rotations = retract(0.18 * sample(22, 3))
    return ReachObservation(
        positions=0.36 * sample(22, 3),
        rotations=rotations,
        proposal=rotations @ retract(0.007 * sample(22, 3)),
        fast=rotations @ retract(0.016 * sample(22, 3)),
        raw=rotations @ retract(0.031 * sample(22, 3)),
        lines=0.6 * sample(10, 6),
        camera=retract(0.4 * sample(3)),
        quality=sample(5),
        contact=sample(4),
        moving=sample(1),
    )


def part(obs, start, stop):
    return ReachObservation(*(q[:, start:stop] for q in obs))


@torch.no_grad()
@pytest.mark.parametrize("stride", [1, 7, 23])
def test_clock_and_history(stride):
    torch.manual_seed(45)
    data = observations()
    model = ReachRefiner(width=24).eval()
    expected, full = model(data)
    state = None
    outputs = []
    for i in range(0, 37, stride):
        current = part(data, i, i + stride)
        output, state = model(current, state)
        outputs.append(output)
        assert state.positions.shape[1] == min(i + stride, model.past)
    for whole, *chunks in zip(expected, *outputs):
        torch.testing.assert_close(torch.cat(chunks, dim=1), whole, rtol=0, atol=5e-6)
    for reference, actual in zip(full, state):
        assert torch.equal(reference, actual)
    # A stream owns its history even when the capture buffer is recycled.
    snapshot = full.positions.clone()
    data.positions.zero_()
    assert torch.equal(full.positions, snapshot)


def test_no_lookahead_and_kinematics():
    torch.manual_seed(41)
    data = observations()
    model = ReachRefiner(width=24)
    prefix = ReachObservation(
        *(torch.cat((v[:, :19], v[:, 19:].flip(1)), 1) for v in data)
    )
    result, _ = model(data)
    perturbed, _ = model(prefix)
    for a, b in zip(result, perturbed):
        torch.testing.assert_close(a[:, :19], b[:, :19], atol=1e-6, rtol=0)
    assert torch.equal(data.positions[:, :, 0], result.positions[:, :, 0])
    assert torch.equal(data.rotations[:, :, 20:22], result.rotations[:, :, 20:22])
    before = data.positions - data.positions.index_select(2, model.pa)
    after = result.positions - result.positions.index_select(2, model.pa)
    torch.testing.assert_close(
        before.norm(dim=-1), after.norm(dim=-1), rtol=0, atol=3e-6
    )
    local = model.local_rotations(result.rotations)
    parent = result.rotations.index_select(2, model.pa[1:])
    torch.testing.assert_close(
        parent @ local[:, :, 1:], result.rotations[:, :, 1:], atol=2e-6, rtol=0
    )
    result.positions.square().mean().backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )


def test_history_rejects_changed_batch_and_invalid_axes():
    model = ReachRefiner()
    obs = observations()
    first, state = model(part(obs, 0, 2))
    with pytest.raises(ValueError, match="batch"):
        model(observations(batch=1), state)
    with pytest.raises(ValueError, match="context"):
        model(obs, obs)
    with pytest.raises(ValueError, match="quality"):
        model(obs._replace(quality=obs.quality[:, :, :4]))
    with pytest.raises(ValueError, match="non-empty"):
        model(part(obs, 0, 0))
    reset, _ = model(part(obs, 0, 2))
    assert torch.equal(first.rotations, reset.rotations)
