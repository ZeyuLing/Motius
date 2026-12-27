"""No rig tags or learned style embeddings enter the empirical motion envelope."""

import copy

import numpy as np
import pytest
import torch
from test_coarse_flow import sample

from motius.coarse.angular import Envelope, dynamics
from motius.coarse.kinematics import axis_angle, quat_matrix
from motius.coarse.objective import Positions
from motius.coarse.weak import DraftBank, collect, consistency


@pytest.fixture(autouse=True)
def one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


class Static:
    def __init__(self, valid=True):
        self.valid = valid

    def sample(self, b, n):
        c = torch.rand(b, n, 83)
        y = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 0.0]).repeat(b, n, 73)
        return c, y, torch.full((b, n), self.valid), None, None


def test_local_chords_do_not_penalize_common_turns():
    m, _p = sample()
    fk = Positions(m.rig.body)
    q = quat_matrix(np.random.default_rng(800).normal(size=(24, 4)))
    h = axis_angle(1, np.linspace(-4.0, 7.0, 24))
    x = torch.tensor(h[:, None] @ q)[None]
    assert dynamics(x, fk.parents).max() < 1.0e-4
    e = Envelope(fk.parents).fit(Static(), steps=2, batch=7, frames=22)
    c = torch.randn(1, 24, 83)
    mask = torch.ones(1, 24, dtype=torch.bool)
    assert e.cost(x, c, mask) == 0
    x = x.clone()
    x[0, 22, 11] = x.new_tensor(axis_angle(2, 0.99)) @ x[0, 22, 11]
    x.requires_grad_()
    loss = e.cost(x, c, mask)
    assert loss > 0
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad.norm() > 0
    mask[:, 22:] = False
    assert e.cost(x, c, mask) == 0


def test_calibration_is_monotone_and_does_not_consume_sampler_rng():
    m, _ = sample()
    e = Envelope(Positions(m.rig.body).parents)
    before = torch.get_rng_state()
    e.fit(Static(), steps=4, batch=3, frames=21)
    assert torch.equal(before, torch.get_rng_state())
    assert e.table.shape == (23, 16, 2)
    assert (e.table.diff(dim=1) >= 0).all()
    assert (e.table == 0.002).all()
    with pytest.raises(ValueError):
        e.fit(Static(False), steps=1, batch=1, frames=8)
    with pytest.raises(ValueError):
        e.fit(Static(), quantile=1.0)


def test_envelope_on_unpaired_predictions(tmp_path):
    m, p = sample(21)
    fk = Positions(m.rig.body)
    e = Envelope(fk.parents).fit(Static(), steps=1, batch=5, frames=24)
    collect([("a", p), ("b", p)], tmp_path / "bank.npz")
    bank = DraftBank(tmp_path / "bank.npz", "cpu")
    teacher = copy.deepcopy(m.net).eval().requires_grad_(False)
    value, parts = consistency(
        m.net, teacher, bank, m.stats, fk, 4, 24, envelope=e, angular=1.0
    )
    assert torch.isfinite(parts).all() and parts.shape == (6,) and parts[-1] > 0
    value.backward()
    assert all(w.grad is None for w in teacher.parameters())
    assert torch.isfinite(m.net.body.weight.grad).all()
    assert m.net.body.weight.grad.abs().sum() > 0
