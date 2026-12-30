"""Regression checks for direct scoring of two-call flow samples."""

from __future__ import annotations

import itertools
import json
import sys

import numpy as np
import pytest
import torch
from motius.coarse import train
from motius.coarse.flow import Config, MotionFlow
from motius.coarse.kinematics import BODY, BODY73, PARENT, Rig
from motius.coarse.objective import Positions, project6, training_inputs
from motius.coarse.proper import (
    ensemble,
    paired_terms,
    precise_controls,
    score,
    tolerance,
)
from motius.coarse.sample import solve
from motius.coarse.space import change_state


def skeleton():
    names = [f"J{i}" for i in range(73)]
    parents = np.arange(-1, 72)
    for i, j in enumerate(BODY73):
        names[j] = BODY[i]
        parents[j] = -1 if i == 0 else BODY73[PARENT[i]]
    return Rig(
        names,
        parents,
        np.random.default_rng(499).normal(0, 0.1, (73, 3)).astype(np.float32),
    )


def data(draws=3):
    torch.manual_seed(471)
    true = torch.randn(3, 10, 438)
    pred = torch.randn(3, draws, 10, 438)
    valid = torch.arange(10) < torch.tensor([[10], [7], [1]])
    full = torch.tensor([True, False, True])
    return pred, true, valid, full, Positions(skeleton().body)


@pytest.mark.parametrize("draws", [2, 3])
def test_order_and_explicit_pairs(draws):
    p, y, v, f, fk = data(draws)
    e, stats = score(p, y, v, f, fk)
    torch.testing.assert_close(e, stats[1] - 0.5 * stats[2])
    assert stats[2] > 0
    torch.testing.assert_close(score(p, y, v, f, fk, repulsion=0)[0], stats[1])
    for order in itertools.permutations(range(draws)):
        torch.testing.assert_close(score(p[:, order], y, v, f, fk)[0], e)

    def explicit(x, y):
        d = (fk(x) - fk(y)).numpy()
        a = (project6(x.reshape(10, 73, 6)) - project6(y.reshape(10, 73, 6))).numpy()
        angles = np.sqrt(0.5 * (a * a).sum((-1, -2)) + 9.0e-8) - 3.0e-4
        return np.array(
            [
                np.sqrt(np.square(d).sum(-1).mean() + 1.0e-8) - 1.0e-4,
                (np.sqrt(np.square(d).sum(-1) + 1.0e-8) - 1.0e-4).mean(),
                (
                    np.sqrt(np.square(np.diff(d, axis=0)).sum(-1) + 1.0e-10) - 1.0e-5
                ).mean(),
                angles[:, :24].mean(),
                angles[:, 24:].mean(),
            ]
        )

    err, spread = paired_terms(p, y, v, f, fk)
    np.testing.assert_allclose(
        spread[0],
        np.mean([explicit(x, z) for x, z in itertools.combinations(p[0], 2)], 0),
        rtol=2.0e-6,
    )
    np.testing.assert_allclose(
        err[0], np.mean([explicit(x, y[0]) for x in p[0]], 0), rtol=2.0e-6
    )


def test_masked_fields():
    p, y, v, f, fk = data()
    loss, _ = score(p.requires_grad_(), y, v, f, fk)
    loss.backward()
    g = p.grad
    assert torch.isfinite(g).all() and g[0, ..., 144:].abs().sum() > 0
    assert g[1, ..., 144:].abs().sum() == 0 and g[1, :, 7:].abs().sum() == 0
    u = p.detach().clone()
    u[1, ..., 144:] = 42
    u[1, :, 7:] = -13
    y[1, ..., 144:] = 0.5
    y[1, 7:] = 32
    torch.testing.assert_close(score(u, y, v, f, fk)[0], loss)
    assert abs(score(y[:, None].expand_as(p), y, v, f, fk)[0]) < 2.0e-8
    assert score(p, y, torch.zeros_like(v), f, fk)[0] == 0


def stats():
    return {
        "cm": torch.zeros(83),
        "cs": torch.ones(83),
        "mean": torch.ones(438) * 0.2,
        "std": torch.ones(438) * 0.75,
    }


def batch(b, t):
    return (
        torch.randn(b, t, 83),
        torch.randn(b, t, 438),
        torch.ones(b, t, dtype=torch.bool),
        torch.arange(b) % 2 == 0,
        None,
    )


@pytest.mark.parametrize("moving", [False, True])
def test_deployed_path_without_truth_or_prefix(moving):
    torch.manual_seed(598)
    s = stats()
    net = MotionFlow(Config(width=32, head=16, depth=2, moving_frames=moving))
    fk = Positions(skeleton().body)
    inputs = training_inputs(batch(5, 12), s, moving_frames=moving)
    z, t, c, v, k, y, f, frames = inputs
    noise = torch.randn(9, 12, 438)
    mode = []

    def observe(m, args):
        mode.append((torch.is_grad_enabled(), *[x.detach().clone() for x in args]))

    with net.register_forward_pre_hook(observe):
        loss, terms = ensemble(net, inputs, s, fk, 3, noise=noise)
        altered = (z + 1, t - 0.3, c, v, ~k, y * 1.7, f, frames)
        ensemble(net, altered, s, fk, 3, noise=noise)
    assert [x[0] for x in mode] == [False, True, False, True]
    for e, d in zip(mode[:2], mode[2:], strict=True):
        assert not e[-1].any()
        for a, b in zip(e[1:], d[1:], strict=True):
            torch.testing.assert_close(a, b)
    with torch.no_grad():

        def tile(x, n):
            return x[-3:].repeat_interleave(n, 0)

        def unscale(x, n):
            return change_state(
                x * s["std"] + s["mean"],
                None if frames is None else tuple(tile(a, n) for a in frames),
                inverse=True,
            )

        samples = solve(
            net, tile(c, 3), tile(v, 3), noise, steps=2, window=12, overlap=4
        )
        check = score(
            unscale(samples, 3).unflatten(0, (3, 3)),
            unscale(y[-3:], 1),
            v[-3:],
            f[-3:],
            fk,
        )
    torch.testing.assert_close(terms, check[1], atol=1.0e-6, rtol=1.0e-5)
    loss.backward()
    for layer in (net.body, net.extra[-1]):
        assert (
            torch.isfinite(layer.weight.grad).all()
            and layer.weight.grad.abs().sum() > 0
        )
    for count in (0, 6):
        with pytest.raises(ValueError):
            ensemble(net, inputs, s, fk, count)
    with pytest.raises(ValueError):
        ensemble(net, inputs, s, fk, 2, noise=noise)


@pytest.mark.parametrize(
    "args",
    [
        ["--proper", "1"],
        ["--precise"],
        ["--tether", "1"],
        ["--ensemble", "1", "--proper", "1", "--precise", "--tether", "-1"],
        ["--ensemble", "1", "--proper", "1", "--precise", "--tether", "inf"],
        ["--ensemble", "1"],
        ["--repulsion", "0"],
        ["--proper", "1", "--ensemble", "4", "--stream-batch", "1"],
        ["--proper", "inf", "--ensemble", "1"],
        ["--proper", "1", "--ensemble", "1", "--repulsion", "1.3"],
    ],
)
def test_validate_batch(monkeypatch, tmp_path, args):
    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "na", str(tmp_path), "--batch", "4", "--device", "cpu", *args],
    )
    with pytest.raises(ValueError, match="ensemble"):
        train.cli()


def test_end_to_end_cpu_and_resume(monkeypatch, tmp_path):
    class Toy:
        def __init__(self, *args, **kwargs):
            pass

        def moments(self, moving):
            return stats()

        def sample(self, b, t, views=True):
            return batch(b, t)

    rig = skeleton()
    manifest = {"rig": rig.as_dict(), "summary": {}}
    source = tmp_path / "manifest.json"
    source.write_text(json.dumps(manifest))
    monkeypatch.setattr(train, "FrameBank", Toy)
    monkeypatch.setattr(train, "validate", lambda *a, **k: manifest)

    def execute(path, *extra, repulsion=1):
        command = [
            "train",
            str(source),
            str(path),
            "--batch",
            "4",
            "--device",
            "cpu",
            "--steps",
            "4",
            "--warmup",
            "1",
            "--save-every",
            "2",
            "--log-every",
            "1",
            "--moving-frames",
            "--width",
            "32",
            "--depth",
            "2",
            "--head",
            "16",
            "--frames",
            "16",
            "--ensemble",
            "2",
            "--proper",
            ".75",
            "--repulsion",
            str(repulsion),
            *extra,
        ]
        monkeypatch.setattr(sys, "argv", command)
        train.cli()

    folder = tmp_path / "run"
    execute(folder, "--stop-at", "2")
    ckpt = folder / "resume.pt"
    old = torch.load(ckpt, weights_only=True, map_location="cpu")
    assert old["inputs_sha"]["ensemble"] == [2, 0.75, 1.0, 3]
    assert old["step"] == 2
    with pytest.raises(ValueError):
        execute(folder, "--resume", str(ckpt), repulsion=0.0)
    execute(folder, "--resume", str(ckpt))
    records = [json.loads(s) for s in (folder / "train.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == list(range(1, 5))
    for r in records:
        assert np.isfinite(r["grad"]) and r["spread"] > 0
        assert r["distribution"] == pytest.approx(r["quality"] - 0.5 * r["spread"])
    execute(tmp_path / "separate")
    ref = torch.load(
        tmp_path / "separate" / "ema.pt", weights_only=True, map_location="cpu"
    )["ema"]
    restored = torch.load(folder / "ema.pt", weights_only=True, map_location="cpu")[
        "ema"
    ]
    for k, w in restored.items():
        torch.testing.assert_close(w, ref[k], rtol=0, atol=0)


@pytest.mark.parametrize("move", [True, False])
def test_clean_without_noise_or_detail_leak(move):
    torch.manual_seed(772)
    s = stats()
    bank = batch(6, 32)
    net = MotionFlow(Config(width=32, head=16, depth=2, moving_frames=move))
    fk = Positions(skeleton().body)
    q = training_inputs(
        bank, s, detail=0.0, moving_frames=move, augmentation=0.1, gravity_dropout=0.2
    )
    target = training_inputs(bank, s, detail=0.0, moving_frames=move)
    c = precise_controls(bank[0], q[2], move, s)
    assert not torch.equal(q[2], c)
    torch.testing.assert_close(c, target[2], rtol=0.0, atol=0.0)
    assert not c[..., 41:].any()
    seen = []

    def capture(m, args):
        seen.append(args[2].detach())

    with net.register_forward_pre_hook(capture):
        loss, stats0 = ensemble(net, q, s, fk, 3, controls=bank[0], tether=1.0)
    assert len(seen) == 2
    for observed in seen:
        torch.testing.assert_close(
            observed, c[-3:].repeat_interleave(3, 0), atol=0.0, rtol=0.0
        )
    assert stats0.shape == (4,) and not stats0.requires_grad and stats0[-1] > 0.0
    torch.testing.assert_close(loss, stats0[0] + stats0[-1])
    loss.backward()
    assert net.body.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        ensemble(net, q, s, fk, 3, tether=1.0)
    for t in (float("nan"), -1.0, float("inf")):
        with pytest.raises(ValueError):
            ensemble(net, q, s, fk, 3, controls=bank[0], tether=t)
    with pytest.raises(ValueError):
        tolerance(
            torch.zeros(2, 1, 4, 438),
            torch.zeros(2, 3, 438),
            torch.zeros(2, 4, 83),
            torch.ones(2, 4, dtype=torch.bool),
            fk,
        )
    with pytest.raises(ValueError):
        ensemble(net, q, s, fk, 3, controls=bank[0][-2:])


def test_no_penalty_inside_per_frame_tolerance():
    torch.manual_seed(885)
    pred, y, valid, _full, fk = data()
    goal = pred[:, 0].clone()
    raw = torch.zeros((*y.shape[:2], 83))
    raw[..., 17:29] = fk(goal).index_select(-2, fk.tips).flatten(-2)
    for case in [goal, y]:
        assert (
            float(tolerance(case[:, None].expand_as(pred), y, raw, valid, fk)) < 1.0e-6
        )
    pred.requires_grad_()
    term = tolerance(pred, goal, raw, valid, fk)
    assert term > 0 and not tolerance(pred, goal, raw, valid & False, fk)
    term.backward()
    assert torch.isfinite(pred.grad).all() and not pred.grad[1, :, 7:].any()
    assert not pred.grad[..., 144:].any() and pred.grad[..., 0:144].abs().sum() > 0
    changed = raw.clone()
    changed[1, 7:] = 34.0
    torch.testing.assert_close(tolerance(pred, goal, changed, valid, fk), term)


@pytest.mark.parametrize("stream", [True, False])
def test_annotated_ensemble_resume(monkeypatch, tmp_path, stream):
    class Toy:
        def __init__(self, *args, **kwargs):
            pass

        def moments(self, moving):
            return stats()

        def sample(self, b, t, views=True):
            return batch(b, t)

    rig = skeleton()
    manifest = {"rig": rig.as_dict(), "summary": {}}
    source = tmp_path / "manifest.json"
    source.write_text(json.dumps(manifest))
    monkeypatch.setattr(train, "FrameBank", Toy)
    monkeypatch.setattr(train, "validate", lambda *a, **k: manifest)
    from dataclasses import asdict

    config = Config(width=32, depth=2, head=16, moving_frames=True)
    init = tmp_path / "init.pt"
    torch.save(
        {
            "config": asdict(config),
            "ema": MotionFlow(config).state_dict(),
            "stats": stats(),
        },
        init,
    )

    def execute(path, *extra, repulsion=0.55, tether=0.9):
        command = [
            "train",
            str(source),
            str(path),
            "--batch",
            "4",
            "--device",
            "cpu",
            "--steps",
            "4",
            "--warmup",
            "1",
            "--save-every",
            "2",
            "--log-every",
            "1",
            "--moving-frames",
            "--width",
            "32",
            "--depth",
            "2",
            "--head",
            "16",
            "--frames",
            "16",
            "--ensemble",
            "2",
            "--proper",
            ".75",
            "--repulsion",
            str(repulsion),
            "--precise",
            "--tether",
            str(tether),
            *extra,
        ]
        if stream:
            command += [
                "--stream-batch",
                "1",
                "--roll-steps",
                "3",
                "--stream-overlap",
                "6",
                "--expose",
                "2",
            ]
        if stream and "--resume" not in command:
            command += ["--init", str(init)]
        monkeypatch.setattr(sys, "argv", command)
        train.cli()

    folder = tmp_path / "run"
    execute(folder, "--stop-at", "2")
    ckpt = folder / "resume.pt"
    old = torch.load(ckpt, weights_only=True, map_location="cpu")
    assert old["inputs_sha"]["ensemble"] == [2, 0.75, 0.55, 3]
    assert old["inputs_sha"]["precise"] == [1, 0.9]
    assert old["step"] == 2
    with pytest.raises(ValueError):
        execute(folder, "--resume", str(ckpt), tether=0.0)
    execute(folder, "--resume", str(ckpt))
    records = [json.loads(s) for s in (folder / "train.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == list(range(1, 5))
    for r in records:
        assert np.isfinite(r["grad"]) and r["spread"] > 0
        assert r["distribution"] == pytest.approx(r["quality"] - 0.275 * r["spread"])
        assert r["excess"] > 0.0
    execute(tmp_path / "separate")
    ref = torch.load(
        tmp_path / "separate" / "ema.pt", weights_only=True, map_location="cpu"
    )["ema"]
    restored = torch.load(folder / "ema.pt", weights_only=True, map_location="cpu")[
        "ema"
    ]
    for k, w in restored.items():
        torch.testing.assert_close(w, ref[k], rtol=0, atol=0)
