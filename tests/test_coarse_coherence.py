"""The motion prior is estimated only from paired training windows."""

import copy

import pytest
import torch
from test_coarse_flow import sample

from motius.coarse.coherence import FREE, Coherence
from motius.coarse.objective import Positions
from motius.coarse.weak import DraftBank, collect, consistency


class Bank:
    def __init__(self, n=20):
        self.n = n

    def sample(self, b, t):
        return (
            torch.zeros(b, t, 83),
            torch.randn(b, t, 438),
            torch.arange(t)[None].expand(b, -1) < self.n,
            None,
            None,
        )


@pytest.fixture
def model():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        m, p = sample(21)
        fk = Positions(m.rig.body)
        yield m, p, fk
    finally:
        torch.set_num_threads(previous)


def test_prior_determinism(model):
    _, _, fk = model
    c = Coherence(fk)
    state = torch.random.get_rng_state()
    a = c.fit(Bank(), steps=3, batch=4, frames=26).table.clone()
    assert torch.equal(torch.random.get_rng_state(), state)
    torch.testing.assert_close(c.fit(Bank(), steps=3, batch=4, frames=26).table, a)
    assert a.shape == (len(FREE), 8) and torch.isfinite(a).all()
    for val in (None, a.t(), a.double(), a * float("nan")):
        with pytest.raises(ValueError):
            c.restore(val)
    torch.testing.assert_close(Coherence(fk).restore(a).table, a)
    with pytest.raises(ValueError):
        c.fit(Bank(3), steps=1, batch=1, frames=12)
    with pytest.raises(ValueError):
        c.fit(Bank(), frames=3)


def test_prediction_preserves_fast_control(model):
    _, _, fk = model
    c = Coherence(fk)
    valid = torch.ones(1, 25, dtype=torch.bool)
    x = torch.zeros(1, 25, 24, 3)
    y = torch.zeros(1, 25, 83)
    with pytest.raises(ValueError):
        c.cost(x, y, valid)
    c.table = torch.zeros(len(FREE), 8)
    idx = FREE.index(14)
    c.table[idx, 4] = 0.55
    y[:, ::2, 17] = 0.2
    x[:, :, 14, 0] = 0.55 * y[:, :, 17]
    assert c.cost(x, y, valid) < 1.0e-8
    x[:, :, 15] = 2 * torch.randn(1, 25, 3)
    assert c.cost(x, y, valid) < 1.0e-8
    x[:, 12, 14, 1] = 0.03
    x.requires_grad_()
    loss = c.cost(x, y, valid)
    assert loss > 1.0e-5
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad[..., 14, :].abs().sum() > 0
    assert x.grad[..., 15, :].abs().sum() == 0
    y[:, 12, 41] = 1
    assert c.cost(x, y, valid) < 1.0e-8
    y[:, 12, 41] = 0
    valid[:, 12] = False
    assert c.cost(x, y, valid) < 1.0e-8
    assert c.cost(x[:, :3], y[:, :3], valid[:, :3]) == 0


def test_consistency_uses_real_calibration(tmp_path, model):
    m, p, fk = model
    obj = Coherence(fk).fit(Bank(), steps=2, batch=4, frames=22)
    collect([("a", p)], tmp_path / "draft.npz")
    drafts = DraftBank(tmp_path / "draft.npz", "cpu")
    ref = copy.deepcopy(m.net).eval().requires_grad_(False)
    # The synthetic motion includes all optional axes. Text keyframes do not.
    assert torch.count_nonzero(drafts.x[:, 41:]) > 0
    drafts.x[:, 41:] = 0
    loss, logs = consistency(
        m.net,
        ref,
        drafts,
        m.stats,
        fk,
        3,
        22,
        ground=0.5,
        coherence=obj,
        coherence_weight=1.0,
    )
    assert logs.shape == (7,) and torch.isfinite(logs).all() and logs[-1] > 0
    loss.backward()
    assert torch.isfinite(m.net.body.weight.grad).all()
    assert m.net.body.weight.grad.abs().sum() > 0
    assert all(w.grad is None for w in ref.parameters())
