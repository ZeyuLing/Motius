"""Simulated body paths and paired native drafts share the original input space."""

import copy

import pytest
import torch
from motius.coarse.exposure import expose
from motius.coarse.flow import BODY_DIM, STATE
from motius.coarse.objective import Positions
from motius.coarse.weak import DraftBank, collect, consistency
from motius.coarse.windows import WindowPairs, align, common_noise, partner, shared_pose
from test_coarse_flow import sample


@pytest.fixture(autouse=True)
def bounded_cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("length", [2, 24, 128, 208])
def test_replay_keeps_labels_prefix_tail_and_hidden_fingers(length):
    model, _ = sample(20)
    b = 16
    t = torch.linspace(0, 1, b)
    t[-2] = 0.899
    pad = torch.arange(b)[:, None] % max(1, length // 2)
    known = torch.arange(length)[None, :] < pad
    mask = torch.arange(length)[None, :] < length - pad
    c = torch.randn(b, length, 83)
    y = torch.randn(b, length, STATE)
    noise = torch.randn_like(y)
    z = torch.where(known[..., None], y, torch.lerp(noise, y, t[:, None, None]))
    inputs = (z, t, c, mask, known, y, torch.ones(b, dtype=torch.bool), None)
    state = torch.get_rng_state()
    assert expose(model.net, inputs, 0, 3) is inputs
    z2, *rest = expose(model.net, inputs, b - 1, 3)
    assert all(a is v for a, v in zip(rest, inputs[1:], strict=True))
    assert torch.equal(state, torch.get_rng_state()) and torch.isfinite(z2).all()
    assert torch.equal(z2[known | ~mask], z[known | ~mask])
    assert torch.equal(z2[0], z[0])
    assert torch.equal(z2[..., BODY_DIM:], z[..., BODY_DIM:])
    assert torch.equal(z2[t >= 0.9], z[t >= 0.9])
    assert not torch.equal(z[t < 0.9], z2[t < 0.9])
    alt = torch.where(known[..., None], y, 2 * torch.randn_like(y))
    z3 = torch.where(known[..., None], y, torch.lerp(noise, alt, t[:, None, None]))
    altz = expose(model.net, (z3, t, c, mask, known, alt, inputs[6], None), b, 3)[0]
    target = mask & ~known & (t[:, None] < 0.7)
    torch.testing.assert_close(
        z2[target][:, :BODY_DIM], altz[target][:, :BODY_DIM], atol=4e-6, rtol=4e-6
    )
    for m, k, w in [(b + 1, 1, 1), (-1, 1, 1), (2, 0, 1), (3, 1, 1.5)]:
        with pytest.raises(ValueError):
            expose(model.net, inputs, m, k, w)


def test_partner_preserves_discrete_uniform_measure():
    for n in [1, 2, 3, 79, 80, 81, 82, 98, 120, 162, 244, 511, 829, 1600]:
        x = torch.arange(n)
        y = partner(x, torch.tensor(n - 1), 80)
        assert torch.equal(torch.sort(y)[0], x)
        assert torch.equal(partner(y, torch.tensor(n - 1), 80), x)
        assert (x - y).abs().max() <= 80


@pytest.mark.parametrize("window", [16, 36, 96])
def test_same_noise_only_on_shared_frames(tmp_path, window):
    _, p = sample(50)
    _, s = sample(15)
    path = tmp_path / "train.npz"
    collect([("long", p), ("short", s)], path)
    bank = DraftBank(path, "cpu")
    w = WindowPairs(bank, window, 8)
    x, v, (idx, m) = w.draw(256, window, ground=True)
    assert x.shape == (256, window, 87)
    left, right = x.chunk(2)
    assert torch.equal(align(left, idx)[m], right[m])
    assert torch.all(v[128:][m])
    assert torch.equal(m.any(1), m.sum(1) >= 8)
    assert bool(m.any()) == (window < 50)
    z = torch.randn(256, window, 9)
    t = torch.rand(256)
    zz, tt = common_noise(z, t, (idx, m))
    assert torch.equal(align(zz[:128], idx)[m], zz[128:][m])
    assert torch.equal(zz[128:][~m], z[128:][~m])
    assert torch.equal(tt[:128][m.any(1)], tt[128:][m.any(1)])
    assert torch.equal(tt[128:][~m.any(1)], t[128:][~m.any(1)])
    assert (
        shared_pose(
            x[..., :72].unflatten(-1, (24, 3)), zz.unflatten(-1, (1, 3, 3)), (idx, m)
        )
        == 0
    )
    with pytest.raises(ValueError):
        w.draw(3, window, ground=False)
    with pytest.raises(ValueError):
        w.draw(2, window + 1, ground=False)
    with pytest.raises(ValueError):
        WindowPairs(bank, window, window)
    with pytest.raises(ValueError):
        WindowPairs(DraftBank(path, "cpu", path), window, 8)


def test_rotation_overlap_loss_backpropagates_only_through_the_student(tmp_path):
    model, program = sample(58)
    f = tmp_path / "train.npz"
    collect([("x", program)], f)
    bank = DraftBank(f, "cpu")
    pair = WindowPairs(bank, 32, 12)
    teacher = copy.deepcopy(model.net).eval().requires_grad_(False)
    fk = Positions(model.rig.body)
    args = (model.net, teacher, bank, model.stats, fk, 8, 32)
    kw = {"pairs": pair, "roll_steps": 3, "ground": 0.1}
    torch.manual_seed(442)
    ref, _ = consistency(*args, **kw)
    torch.manual_seed(442)
    loss, items = consistency(*args, **kw, upper_weight=0.65)
    assert items[-1] > 0 and items.isfinite().all()
    torch.testing.assert_close(loss, ref + 0.65 * items[-1])
    loss.backward()
    assert all(
        a.grad is not None and a.grad.isfinite().all() for a in model.net.parameters()
    )
    assert not any(w.grad is not None for w in teacher.parameters())
    for flag in ("alignment", "activity"):
        with pytest.raises(ValueError):
            consistency(*args, **kw, **{flag: object()})
