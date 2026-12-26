"""Properties of the paired flow, text sampler, and rolling state."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_coarse_motion import synthetic

from motius.coarse.author import AuthorConfig, TrackFlow, draw, loss
from motius.coarse.distribution import shift
from motius.coarse.flow import BODY_DIM, STATE, Config, MotionFlow, context, standardize
from motius.coarse.objective import Positions, losses, training_inputs
from motius.coarse.policy import choose, distribution, policy_mass
from motius.coarse.prepare import partition
from motius.coarse.program import CONDITION, condition
from motius.coarse.sample import Sampler, solve
from motius.coarse.space import change_state, moving
from motius.coarse.weak import DraftBank, collect, consistency


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def sample(n=20):
    torch.manual_seed(686)
    rig, _local, _root, prog = synthetic(n)
    stats = {
        "cm": torch.zeros(CONDITION),
        "cs": torch.ones(CONDITION),
        "mean": torch.zeros(STATE),
        "std": torch.ones(STATE),
    }
    net = MotionFlow(Config(width=64, depth=2, head=32, moving_frames=True))
    m = Sampler(net, stats, rig)
    return m, prog


def test_separate_body_branch_and_padding():
    m, p = sample(12)
    c = torch.tensor(condition(p.execute()))[None]
    t = torch.tensor([0.2])
    z = torch.randn(1, 12, STATE)
    valid = torch.arange(12)[None] < 9
    known = torch.zeros_like(valid)
    out = m.net(z, t, c, valid, known)
    y = z.clone()
    y[..., BODY_DIM:] = torch.randn_like(y[..., BODY_DIM:])
    out2 = m.net(y, t, c, valid, known)
    torch.testing.assert_close(
        out[..., :BODY_DIM], out2[..., :BODY_DIM], rtol=0, atol=0
    )
    assert (out[..., BODY_DIM:] - out2[..., BODY_DIM:]).abs().max() > 0.001
    y = z.clone()
    y[:, 9:] += 12
    c[:, 9:] += 15
    out3 = m.net(y, t, c, valid, known)
    torch.testing.assert_close(out[:, :9], out3[:, :9], rtol=0, atol=0)
    with pytest.raises(ValueError):
        m.net(z[:, :9], t, c[:, :9], valid[:, :9], known[:, :9])


def test_moving_frame_and_detail_flags():
    m, p = sample()
    c = torch.tensor(condition(p.execute()))[None]
    c[..., 41:] = 0
    x, b = moving(c)
    y = torch.randn(1, 20, STATE)
    torch.testing.assert_close(change_state(change_state(y, b), b, True), y)
    s = standardize(x, {**m.stats, "cm": torch.ones(83)})
    assert torch.all(s[..., 41:] == 0)
    assert context(s, torch.ones(1, 20, dtype=torch.bool)).shape == (1, 166)


@pytest.mark.parametrize("full", [True, False])
def test_losses_mask_missing_hand_supervision(full):
    m, p = sample()
    c = torch.tensor(condition(p.execute()))[None]
    y = torch.randn(1, 20, STATE)
    batch = (
        c,
        y,
        torch.ones(1, 20, dtype=torch.bool),
        torch.tensor([full]),
        torch.tensor([0]),
    )
    inputs = training_inputs(
        batch, m.stats, history=0.95, moving_frames=True, prefix_noise=0.1
    )
    pred = m.net(*inputs[:5])
    pred.retain_grad()
    total, reported = losses(
        pred, inputs, m.stats, Positions(m.rig.body), spin=0.4, acceleration=1.2
    )
    assert reported.shape == (6,) and torch.isfinite(total)
    total.backward()
    assert pred.grad[..., :BODY_DIM].abs().sum() > 0
    assert bool(pred.grad[..., BODY_DIM:].abs().sum() > 0) == full


def test_vectorized_windows_share_noise():
    m, p = sample(73)
    c = torch.from_numpy(condition(p.execute()))[None].repeat(2, 1, 1)
    valid = torch.ones(2, 73, dtype=torch.bool)
    z = torch.randn(2, 73, STATE)
    kw = {"steps": 3, "window": 18, "overlap": 7}
    a = solve(m.net, c, valid, z, limit=90, **kw)
    b = solve(m.net, c, valid, z, limit=1, **kw)
    torch.testing.assert_close(a, b, atol=2.0e-6, rtol=1.0e-5)
    with pytest.raises(ValueError):
        solve(m.net, c, valid, z, window=9, overlap=9)


@pytest.mark.parametrize("mode", ["buffered", "cached"])
@pytest.mark.parametrize(
    "n,window,overlap",
    [(1, 16, 4), (13, 13, 7), (19, 14, 5), (56, 17, 0), (64, 21, 13)],
)
def test_packet_equivalence(mode, n, window, overlap):
    m, p = sample(n)
    c = p.execute()
    kwargs = {"mode": mode, "window": window, "overlap": overlap, "steps": 2}
    z = torch.randn(n, STATE, generator=torch.Generator().manual_seed(42))
    offline = m.generate(c, **kwargs)
    chunks = (c[i : i + 7] for i in range(0, n, 7))
    packets = np.concatenate(list(m.stream(chunks, noise=z, **kwargs)))
    assert packets.shape == (n, 73, 3, 3)
    np.testing.assert_allclose(packets, offline, rtol=1e-6, atol=1.0e-6)


def test_stream_does_not_consume_future():
    m, p = sample(39)
    c = p.execute()

    def stream():
        yield c[:17]
        raise AssertionError("Requested uncommitted future")

    block = next(m.stream(stream(), window=16, overlap=6, steps=2))
    assert block.shape[0] == 13
    assert torch.is_grad_enabled()


def test_unpaired_geometry_training(tmp_path):
    m, p = sample(21)
    collect([("a", p), ("b", p)], tmp_path / "bank.npz")
    bank = DraftBank(tmp_path / "bank.npz", "cpu")
    teacher = MotionFlow(m.net.cfg).eval().requires_grad_(False)
    teacher.load_state_dict(m.net.state_dict())
    value, parts = consistency(
        m.net, teacher, bank, m.stats, Positions(m.rig.body), 4, 24
    )
    assert torch.isfinite(parts).all() and parts.shape == (5,)
    value.backward()
    assert all(w.grad is None for w in teacher.parameters())
    assert m.net.body.weight.grad.abs().sum() > 0


def test_caption_flow_sampler():
    torch.manual_seed(5)
    net = TrackFlow(AuthorConfig(text=16, width=64, depth=2, head=32))
    text = torch.randn(5, 16)
    y = torch.randn(5, 64, 29)
    stats = {
        "ym": torch.zeros(29),
        "ys": torch.ones(29),
        "xm": torch.zeros(16),
        "xs": torch.ones(16),
    }
    total, log = loss(net, stats, text, y, 0.1, 0.15)
    total.backward()
    assert torch.isfinite(log).all()
    z = torch.randn_like(y)
    out = draw(net, stats, text, z, steps=3)
    assert torch.isfinite(out).all() and out.shape == y.shape
    uncond = draw(net, stats, text, z, steps=3, guidance=0.0)
    other = draw(net, stats, text.roll(1, 0), z, steps=3, guidance=0.0)
    torch.testing.assert_close(uncond, other)


def test_policy_mass_and_split_safety(tmp_path):
    ids = np.array([[1, 2], [2, 0], [1, 0]])
    scores = np.array([[1.0, 0.9], [0.7, 0.6], [0.9, 0.85]])
    rows = [{"key": str(i), "asset": str(i)} for i in range(3)]
    path = tmp_path / "rank.npz"
    np.savez(
        path,
        keys=["0", "1", "2"],
        brief_index=ids,
        both_index=ids,
        brief_score=scores,
        both_score=scores,
    )
    prob = policy_mass(rows, path, 2)
    np.testing.assert_allclose(prob, distribution(ids, scores, 3, top=2))
    assert np.isclose(prob.sum(), 1.0)
    np.testing.assert_array_equal(
        choose(scores, np.random.default_rng(3), 2, 0), np.zeros(3)
    )
    rows[0]["asset"] = rows[1]["asset"]
    with pytest.raises(ValueError, match="Self-retrieval"):
        policy_mass(rows, path, 2)


def test_grouping_and_protected_splits():
    def entry(asset, key, signature):
        return {
            "key": key,
            "signature": signature,
            "asset": asset,
            "full": False,
            "skip": "",
            "size": 18,
            "caption": True,
        }

    groups = [
        {
            "source_split": "train",
            "dataset": "a",
            "clips": [entry("x", "a", "s"), entry("y", "b", "d"), entry("h", "m", "t")],
        },
        {
            "source_split": "test",
            "dataset": "a",
            "clips": [entry("x", "c", "e"), entry("g", "p", "d")],
        },
    ]
    partition(groups)
    assert [c["split"] for c in groups[0]["clips"]] == ["test", "skip", "train"]
    assert all(c["split"] == "test" for c in groups[1]["clips"])
    x = np.arange(18).reshape(6, 3).astype(np.float32)
    acc, w, _, _ = shift(x, x, [0, 1, 0, 1, 0, 1])
    assert acc == 0.5 and w == 0


@pytest.mark.parametrize("side, offset, turn", [(0, 0.0, 0.0), (1, 0.04, 17.0)])
def test_socket_probe(side, offset, turn):
    from motius.coarse.kinematics import BODY73
    from motius.coarse.socket_eval import probe, summary

    rig, local, root, _ = synthetic()

    class Replay:
        def generate(self, curves, **_kwargs):
            return local.copy()

    sampler = Replay()
    sampler.rig = rig
    item = probe(
        sampler, local[:, BODY73], root, rig.body, side, displacement=offset, turn=turn
    )
    stats = summary([item])
    assert stats["within_mm"] == stats["feasible"] == stats["clips"] == 1
    assert stats["contacts"] == round(len(root) * 0.33)
    assert stats["final"]["peak_deg"]["max"] < 0.001
    if turn:
        assert stats["raw"]["peak_deg"]["max"] > 16
        assert stats["raw"]["peak_mm"]["max"] > 35


def test_paired_probes_are_grouped_and_check_schema():
    from motius.coarse.compare import compare, prediction

    a = np.random.default_rng(612).standard_normal((240, 6))
    groups = np.repeat(np.arange(len(a) // 6), 6)
    np.testing.assert_allclose(prediction(a, a, groups).mean(), 0.5)
    d = compare(a, a + 6.0, groups, a, ["phase_" + str(k) for k in range(6)])
    assert d["groups"] == 40 and d["linear"]["mean"] > 0.95
    assert d["nonlinear"]["low"] > 0.85 and d["phase_w1"] > 4.0
    with pytest.raises(ValueError):
        prediction(a, a, np.zeros(len(a)))
