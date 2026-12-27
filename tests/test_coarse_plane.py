"""Floor loss on original charts and on inverted authoring coordinates."""

import copy

import numpy as np
import pytest
import torch
from test_coarse_flow import sample

from motius.coarse.adapt import level_for_sampling
from motius.coarse.kinematics import heading, vec
from motius.coarse.objective import Positions
from motius.coarse.plane import floor_targets, penetration
from motius.coarse.program import condition, positions
from motius.coarse.weak import DraftBank, collect, consistency


def test_inverted_chart_recovers_the_original_world_height():
    _m, p = sample()
    r = p.execute()
    r[:, 1] = 0.22
    r[:, 16] = r[:, 19] = 0.87
    r[:, 3] = np.linspace(-2.9, 5.1, len(r))
    r[:, 6] = np.linspace(-np.pi, 2 * np.pi, len(r))
    r[:, 8] = np.linspace(0.4, 1.3, len(r))
    staged, inverse = level_for_sampling(r)
    assert abs(staged[:, 1] - r[:, 1]).max() > 0.1
    plane = floor_targets(r, staged, inverse)
    x = condition(staged)[:, 17:29].reshape(-1, 4, 3)
    np.testing.assert_allclose(
        plane[:, :1] + (x * plane[:, None, 1:]).sum(-1),
        positions(r)[:, :, 1],
        atol=1e-6,
    )
    # Local points need not be present in the authored tracks.
    v = np.random.default_rng(91).normal(size=(len(r), 10, 3))
    y = vec((inverse @ heading(staged[:, 3]))[:, None], v)[..., 1] + r[:, 1, None]
    np.testing.assert_allclose(
        plane[:, :1] + (v * plane[:, None, 1:]).sum(-1), y, atol=1e-6
    )
    np.testing.assert_allclose(
        floor_targets(r, r, None),
        np.column_stack((r[:, 1], np.tile([0, 1, 0], (len(r), 1)))),
    )


def test_penalty_has_no_attractive_force_padding_or_sideways_push():
    x = torch.tensor(
        [[[[1.0, -0.3, 0], [0, 0, 0]], [[0, -1.0, 1], [0, 0, 0]]]], requires_grad=True
    )
    target = torch.tensor([0.1, 0, 1.0, 0]).expand(1, 2, -1)
    mask = torch.tensor([[True, False]])
    v = penetration(x, target, mask)
    assert 0.28 < v < 0.31 and torch.isfinite(v)
    v.backward()
    assert torch.count_nonzero(x.grad) == 1 and x.grad[0, 0, 0, 1] < 0
    assert penetration(x, target, ~mask & mask) == 0


def test_draft_floor_loss_never_enters_flow(tmp_path):
    model, p = sample()
    fk = Positions(model.rig.body)
    name = tmp_path / "orig.npz"
    collect([("one", p)], name)
    other = tmp_path / "two.npz"
    with np.load(name) as f:
        items = dict(f)
    z = items["ground"]
    assert z.shape == (20, 4)
    z[:, 0] = 0.1
    np.savez(other, **items)
    d = DraftBank(name, "cpu", other, 0.5)
    feat, g = d.batch(6, 26, ground=True)
    assert feat.shape == (6, 26, 87) and g.sum() == 120
    assert (feat[3:, :, 83] == 0.1).all()
    assert (feat[:3, :, 83] > 0.1).all()
    assert d.batch(6, 26)[0].shape[-1] == 83
    teacher = copy.deepcopy(model.net).eval().requires_grad_(False)
    torch.manual_seed(81)
    loss0, parts0 = consistency(model.net, teacher, d, model.stats, fk, 6, 26)
    torch.manual_seed(81)
    loss, parts = consistency(
        model.net, teacher, d, model.stats, fk, 6, 26, ground=0.23
    )
    assert parts[-1] > 0 and torch.isfinite(loss)
    torch.testing.assert_close(parts[1:-1], parts0[1:])
    torch.testing.assert_close(loss, loss0 + 0.23 * parts[-1])
    loss.backward()
    assert torch.isfinite(model.net.body.weight.grad).all()
    assert all(v.grad is None for v in teacher.parameters())
    items.pop("ground")
    np.savez(other, **items)
    old = DraftBank(other, "cpu")
    assert old.batch(1, 30)[0].shape[-1] == 83
    with pytest.raises(ValueError, match="Rebuild"):
        old.batch(1, 30, ground=True)
    z[0, 1:] = 0
    np.savez(other, **items, ground=z)
    with pytest.raises(ValueError, match="ground target"):
        DraftBank(other, "cpu")
