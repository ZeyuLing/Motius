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


def test_source_frequency_tempering():
    from motius.coarse.bank import domain_weights

    n = torch.tensor([1.0, 2.0, 1.0, 4.0, 8.0])
    ids = torch.tensor([0, 0, 0, 1, 1])
    for balance in (0.0, 0.25, 0.55, 1.0):
        p = domain_weights(n, ids, 3, balance)
        assert float(p[:3].sum() / p[3:].sum()) == pytest.approx(
            (4 / 12) ** (1 - balance), abs=1e-6
        )
        assert float(p[1]) == pytest.approx(2 * float(p[0]))
        assert float(p[4]) == pytest.approx(2 * float(p[3]))
        assert float(p.sum()) == pytest.approx(1)
    for b in (-1.0, 1.1):
        with pytest.raises(ValueError):
            domain_weights(n, ids, 2, b)


def test_mixed_authors_keep_allocation_and_padding(tmp_path):
    paths = []
    for i, length in enumerate([9, 11]):
        p = tmp_path / f"draft{i}.npz"
        np.savez(
            p,
            sizes=[length],
            keys=[str(i)],
            observations=np.full((length, CONDITION), i + 1, np.float32),
        )
        paths.append(p)
    bank = DraftBank(paths[0], "cpu", paths[1], 0.25)
    x, mask = bank.batch(12, 16)
    assert x.shape == (12, 16, CONDITION)
    assert x[:9].eq(1).all() and x[9:].eq(2).all()
    assert mask.sum(-1).tolist() == [9] * 9 + [11] * 3
    with pytest.raises(ValueError):
        bank.batch(1, 16)
    with pytest.raises(ValueError):
        DraftBank(paths[0], "cpu", paths[1], -0.5)


def test_coupled_author_uses_the_same_sampling_path():
    torch.manual_seed(73)
    model = TrackFlow(AuthorConfig(text=20, width=64, depth=2, head=32)).eval()
    text = torch.randn(4, 20)
    noise = torch.randn(4, 64, 29)
    anchor = torch.randn_like(noise)
    stats = {
        "xm": torch.zeros(20),
        "xs": torch.ones(20),
        "ym": torch.zeros(29),
        "ys": torch.ones(29),
    }
    regular = draw(model, stats, text, noise, steps=6)
    torch.testing.assert_close(
        regular,
        draw(model, stats, text, noise, steps=6, start=0, anchor=anchor),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        draw(model, stats, text, noise, steps=6, start=6, anchor=anchor),
        anchor,
        atol=0,
        rtol=0,
    )
    halfway = draw(model, stats, text, noise, steps=6, start=3, anchor=anchor)
    assert torch.isfinite(halfway).all() and not torch.allclose(regular, halfway)
    with pytest.raises(ValueError):
        draw(model, stats, text, noise, start=3)
    with pytest.raises(ValueError):
        draw(model, stats, text, noise, steps=5, start=6, anchor=anchor)


def test_coupled_rollout_cli_does_not_confuse_time_with_solver_step(tmp_path):
    from dataclasses import asdict

    from motius.coarse.rollout import draw as sample_to_disk

    cfg = AuthorConfig(text=12, width=64, depth=1, head=32)
    stats = {
        "xm": torch.zeros(12),
        "xs": torch.ones(12),
        "ym": torch.zeros(29),
        "ys": torch.ones(29),
    }
    model = TrackFlow(cfg).eval()
    ckpt = tmp_path / "model.pt"
    torch.save({"config": asdict(cfg), "stats": stats, "ema": model.state_dict()}, ckpt)
    keys = ["a", "b"]
    text = tmp_path / "text.npz"
    anchor = tmp_path / "pair.npz"
    np.savez(
        text,
        keys=keys,
        source="trial",
        index=[[0, 1], [1, 0]],
        feature=np.ones((2, 12), np.float32),
    )
    value = np.ones((2, 64, 29), np.float32)
    np.savez(anchor, keys=keys, captions="trial", sketches=value)
    output = tmp_path / "draw.npz"
    sample_to_disk(text, ckpt, output, batch=1, steps=4, device="cpu")
    with np.load(output) as result:
        assert not np.array_equal(result["sketches"], value)
    sample_to_disk(text, ckpt, output, steps=4, start=4, anchor=anchor, device="cpu")
    with np.load(output) as result:
        np.testing.assert_array_equal(result["sketches"], value)
    np.savez(anchor, keys=keys[::-1], captions="trial", sketches=value)
    with pytest.raises(ValueError):
        sample_to_disk(
            text, ckpt, output, steps=4, start=2, anchor=anchor, device="cpu"
        )
