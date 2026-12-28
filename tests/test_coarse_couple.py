"""Keep a program's top half fixed under an independent leg edit."""

import copy

import numpy as np
import pytest
import torch
from test_coarse_flow import sample

from motius.coarse.couple import UpperPairs, share, upper_cost
from motius.coarse.objective import Positions
from motius.coarse.weak import DraftBank, collect, consistency


@pytest.fixture
def data(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        m, p = sample(21)
        a = tmp_path / "a.npz"
        b = tmp_path / "b.npz"
        collect([("x", p), ("y", p)], a)
        with np.load(a) as f:
            v = dict(f)
        c = v["observations"]
        c[:, 0] += 0.04
        c[:, 2] += 1
        c[:, [30, 33]] += 1
        c[:, [24, 27]] -= 0.04
        c[:, [49, 52]] += 0.015
        np.savez(b, **v)
        yield m, DraftBank(a, "cpu", b), a, b
    finally:
        torch.set_num_threads(previous)


def test_paired_timeline_and_padding(data):
    _, bank, _, _ = data
    pair = UpperPairs(bank)
    for n in [12, 27, 40]:
        x, u = pair.sample(16, n, ground=True)
        assert x.shape == (16, n, 87) and u.shape == (16, n)
        assert torch.equal(u[:8], u[8:])
        torch.testing.assert_close(x[:8, :, 0] + 0.04, x[8:, :, 0])
        torch.testing.assert_close(x[:8, :, 5:23], x[8:, :, 5:23])
        assert torch.equal(x[:8, :, -4:], x[8:, :, -4:])
    with pytest.raises(ValueError):
        pair.sample(3, 18)
    z, t = share(torch.randn(6, 10, 438), torch.rand(6))
    assert torch.equal(z[:3], z[3:]) and torch.equal(t[:3], t[3:])


def test_validate_names_lengths_and_local_tracks(data):
    _, bank, a, b = data
    for x in [None, DraftBank(a, "cpu"), DraftBank(a, "cpu", b, 0.25)]:
        with pytest.raises(ValueError):
            UpperPairs(x)
    for key in [17, 22, 8, 30, 41, 53]:
        x = DraftBank(a, "cpu", b)
        x.other.x[3, key] += 0.02
        with pytest.raises(ValueError):
            UpperPairs(x)
    x = DraftBank(a, "cpu", b)
    x.other.sizes[0] += 1
    with pytest.raises(ValueError):
        UpperPairs(x)
    bank.other.keys = bank.other.keys[::-1]
    with pytest.raises(ValueError):
        UpperPairs(bank)


def test_only_active_upper_joints_are_penalized():
    v = torch.ones(4, 11, dtype=torch.bool)
    v[:, 8:] = False
    x = torch.zeros(4, 11, 24, 3)
    r = torch.zeros(4, 11, 24, 3, 3)
    x[0, :, 16:] = 2
    r[0, :, 16:] = 0.25
    x[0, 8:, :] = 10
    r[0, 8:, :] = 3
    assert abs(upper_cost(x, r, v)) < 1e-8
    x[0, 5, 12] = 0.02
    x.requires_grad_(True)
    loss = upper_cost(x, r, v)
    assert loss > 0
    loss.backward()
    assert x.grad[:, :, 16:].abs().max() == 0
    assert x.grad[:, 8:].abs().max() == 0
    assert torch.equal(x.grad[:2], -x.grad[2:])


def test_coupled_rollout_updates_only_live_flow(data):
    m, bank, *_ = data
    teacher = copy.deepcopy(m.net).eval().requires_grad_(False)
    m.net.train()
    fk = Positions(m.rig.body)
    args = (m.net, teacher, bank, m.stats, fk, 6, 24)
    opts = {"pairs": UpperPairs(bank), "ground": 0.1, "roll_steps": 2}
    torch.manual_seed(321)
    ref, logs = consistency(*args, **opts)
    torch.manual_seed(321)
    value, terms = consistency(*args, **opts, upper_weight=0.3)
    assert terms.shape == (7,) and torch.isfinite(terms).all() and terms[-1] > 0
    torch.testing.assert_close(terms[1:], logs[1:])
    torch.testing.assert_close(value, ref + 0.3 * terms[-1])
    value.backward()
    assert torch.isfinite(m.net.body.weight.grad).all()
    assert m.net.body.weight.grad.abs().sum() > 0
    assert not any(w.grad is not None for w in teacher.parameters())
    with pytest.raises(ValueError):
        consistency(*args, alignment=object(), **opts)
