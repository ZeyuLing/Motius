"""Properties of unaligned, caption-matched supervision on free rotations."""

import copy
from types import SimpleNamespace

import pytest
import torch
from test_coarse_flow import sample

from motius.coarse.articulation import References, amplitude
from motius.coarse.objective import Positions, project6
from motius.coarse.weak import DraftBank, collect, consistency


@pytest.fixture()
def data(tmp_path):
    m, p = sample(21)
    a = tmp_path / "drafts.npz"
    collect([(k, p) for k in "abcd"], a)
    recorded = SimpleNamespace(
        x=torch.randn(84, 2, 227),
        keys=list("bcda"),
        sharded=False,
        table=torch.tensor(
            [[0, 17, 0, 0], [17, 18, 0, 1], [35, 20, 0, 1], [55, 29, 0, 0]]
        ),
    )
    return m, DraftBank(a, "cpu", a), recorded


def test_activity_left_right_basis_padding_reversal():
    x = project6(torch.randn(4, 25, 5, 6))
    active = torch.ones(4, 25, dtype=torch.bool)
    active[:, 19:] = False
    p, v = amplitude(x, active)
    assert p.shape == (4, 3, 5) and v.all()
    x[:, 19:] *= 30
    left = project6(torch.randn(4, 1, 5, 6))
    right = project6(torch.randn(4, 1, 5, 6))
    q, _ = amplitude(left @ x.flip(1) @ right, active.flip(1))
    torch.testing.assert_close(p, q)
    _, u = amplitude(x[:, :13], active[:, :13])
    assert u[:, :2].all() and not u[:, 2].any()


def test_sampling_preserves_rng_and_domain(data):
    _, d, r = data
    same = References(r, d)
    shuffled = References(r, d, shuffle=True)
    key_to_start = {k: int(v[0]) for k, v in zip(r.keys, r.table, strict=True)}
    assert [int(n) for n in same.mapping[0][1][:, 0]] == [
        key_to_start[k] for k in d.keys
    ]
    assert shuffled.mapping[0][1][:, 0].tolist() == [0, 55, 35, 17]
    for n in (15, 21, 32):
        torch.manual_seed(14)
        x, mask = d.batch(14, n, ground=True)
        state = torch.get_rng_state()
        for z in (same, shuffled):
            torch.manual_seed(14)
            c, v, ref, a = z.sample(14, n, ground=True)
            assert torch.equal(c, x) and torch.equal(mask, v)
            assert torch.equal(state, torch.get_rng_state())
            assert not ref.requires_grad and a.all() and torch.isfinite(ref).all()
    r.keys[0] = "e"
    with pytest.raises(ValueError):
        References(r, d)
    r.sharded = True
    assert len(References(r, d).mapping[0][0]) == 3
    with pytest.raises(ValueError):
        References(r, d, shuffle=True)


def test_only_free_observed_rotations_receive_gradients(data):
    _, d, r = data
    z = References(r, d)
    c, v, p, m = z.sample(6, 25)
    c[..., 53:] = 0.0
    c[:, 0, 53:59] = 1.0
    c[:, -1, 59:65] = 1.0
    p.requires_grad_()
    y = project6(torch.randn(6, 25, 24, 6)).requires_grad_()
    loss = z.cost(y, c, v, p, m)
    loss.backward()
    assert loss > 0 and p.grad is None and torch.isfinite(y.grad).all()
    assert y.grad[:, 21:].abs().max() == 0
    assert (y.grad.abs().sum((0, 1, 3, 4)) > 0).nonzero().flatten().tolist() == [
        11,
        15,
        18,
        22,
    ]
    c[:, 1, 53:] = 1.0
    assert z.cost(y, c, v, p, m) == 0.0


def test_weak_loss_keeps_the_reference_frozen(data):
    m, d, r = data
    z = References(r, d)
    teacher = copy.deepcopy(m.net).eval().requires_grad_(False)
    m.net.train()
    args = (m.net, teacher, d, m.stats, Positions(m.rig.body), 6, 24)
    d.x[..., 53:] = 0
    d.other.x[..., 53:] = 0
    kw = {"ground": 0.08, "roll_steps": 2}
    torch.manual_seed(20)
    base, stats = consistency(*args, **kw)
    torch.manual_seed(20)
    value, terms = consistency(*args, **kw, activity=z, activity_weight=0.04)
    torch.testing.assert_close(terms[1:-1], stats[1:])
    assert terms[-1] > 0 and torch.isfinite(terms).all()
    torch.testing.assert_close(value, base + 0.04 * terms[-1])
    value.backward()
    grad = m.net.body.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert not any(t.grad is not None for t in teacher.parameters())
    with pytest.raises(ValueError):
        consistency(*args, activity=z, alignment=object())


def test_paired_edits_keep_rng_crop_and_reference(data):
    from motius.coarse.couple import UpperPairs

    _, d, r = data
    d.other.x[..., 23:26] += 0.1
    pairs = UpperPairs(d)
    z = References(r, d)
    for ground in (True, False):
        for batch, steps in ((2, 14), (4, 27), (10, 17)):
            torch.manual_seed(38)
            base, mask = pairs.sample(batch, steps, ground=ground)
            state = torch.get_rng_state()
            torch.manual_seed(38)
            x, v, ref, m = z.sample(batch, steps, ground=ground, pairs=pairs)
            assert torch.equal(x, base) and torch.equal(v, mask)
            assert torch.equal(state, torch.get_rng_state())
            mid = batch // 2
            assert torch.equal(ref[:mid], ref[mid:]) and torch.equal(m[:mid], m[mid:])
    with pytest.raises(ValueError):
        z.sample(5, 20, pairs=pairs)
    with pytest.raises(ValueError):
        z.sample(8, 20, pairs=UpperPairs(copy.deepcopy(d)))


def test_paired_rotation_loss_ignores_only_the_edited_foot(data):
    from motius.coarse.couple import UpperPairs

    _, d, r = data
    d.x[..., 53:] = d.other.x[..., 53:] = 0.0
    d.x[..., 23:26] += 0.1
    pairs = UpperPairs(d)
    z = References(r, d)
    c, valid, ref, ok = z.sample(8, 23, pairs=pairs)
    world = project6(torch.randn(8, 23, 24, 6)).requires_grad_()
    loss = z.cost(world, c, valid, ref, ok, paired=True)
    loss.backward()
    grad = world.grad.abs().sum((1, 3, 4))
    assert (grad[:4, 22] == 0).all() and (grad[4:, 22] > 0).all()
    assert (grad[:, [7, 15, 11, 18]] > 0).all()
    assert torch.isfinite(loss)


def test_rotation_and_edit_supervision_are_additive(data):
    from motius.coarse.couple import UpperPairs

    m, d, r = data
    z = References(r, d)
    d.x[..., 53:] = d.other.x[..., 53:] = 0.0
    d.x[..., 23:26] += 0.11
    kw = {"pairs": UpperPairs(d), "upper_weight": 0.65, "ground": 0.03, "roll_steps": 2}
    teacher = copy.deepcopy(m.net).eval().requires_grad_(False)
    args = (m.net, teacher, d, m.stats, Positions(m.rig.body), 6, 24)
    torch.manual_seed(42)
    base, before = consistency(*args, **kw)
    torch.manual_seed(42)
    value, after = consistency(*args, **kw, activity=z, activity_weight=0.02)
    torch.testing.assert_close(before[1:], after[1:-1])
    torch.testing.assert_close(value, base + 0.02 * after[-1])
    assert after[-1] > 0 and torch.isfinite(after).all()
    value.backward()
    assert torch.isfinite(m.net.body.weight.grad).all()
    assert all(p.grad is None for p in teacher.parameters())
