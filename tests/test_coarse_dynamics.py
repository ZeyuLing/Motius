"""Timing estimates act only on the authored program's free clock."""

import json

import numpy as np
import pytest
from test_coarse_motion import synthetic
from test_coarse_tempo import _plant, shot

from motius.coarse.api import compile_program, execution
from motius.coarse.dynamics import (
    FIELDS,
    MotionClock,
    descriptor,
    fit_proxy,
    motion_stats,
)
from motius.coarse.kinematics import BODY73, heading, to_global
from motius.coarse.native import Recipe, build, digest, request
from motius.coarse.program import Program, condition
from motius.coarse.tempo import instants
from motius.coarse.timing import TimingPrior, features


def estimator(seconds=1.0):
    return MotionClock(
        "training-1",
        lambda caption: np.array([seconds * 30, 1, 1, 1, 10, 10, 40, 1, 1, 1]),
        np.zeros((26, 9)),
    )


def test_measurements_and_proxy():
    rig, local, root, p = synthetic(57)
    world = to_global(local, rig.parents)[:, BODY73]
    xyz = rig.positions(local, root)[:, BODY73]
    t = motion_stats(world, xyz)
    assert tuple(t.shape) == (len(FIELDS),) and t[0] == 57
    a = heading(0.73)
    np.testing.assert_allclose(motion_stats(a @ world, xyz @ a.T + 1), t, atol=1e-4)
    c = p.execute()
    d = descriptor(c)
    assert d.shape == (26,) and d[-1] == 1
    mat = fit_proxy([(c, t)])
    np.testing.assert_allclose(d @ mat, np.log(np.maximum(0.001, t[1:])), atol=1e-6)
    with pytest.raises(ValueError):
        fit_proxy([(c[:-1], t)])
    with pytest.raises(ValueError):
        motion_stats(world[:2], xyz[:2])


def test_bank_and_inference_have_the_same_clock(tmp_path):
    rig = synthetic()[0]
    caption = "plant the hand"
    r = Recipe("calibration", clock=estimator(), palms="plant")
    s = _plant()
    p, at = r.compile(json.dumps(s), caption=caption, rig=rig)
    origin = compile_program(s, palms="plant")
    assert at is None and p.frames < origin.frames
    assert len(p.bindings) == len(origin.bindings) == 1
    a = p.bindings[0]
    b = origin.bindings[0]
    assert a["end"] - a["start"] >= 2
    for name in ("orientation", "track"):
        assert a[name][0][1:] == b[name][0][1:]
    for name in origin.tracks:
        x, y = (np.array(t.tracks[name]) for t in (p, origin))
        np.testing.assert_array_equal(x[:, 1:], y[:, 1:])
        np.testing.assert_array_equal(
            np.searchsorted(instants(p), x[:, 0]),
            np.searchsorted(instants(origin), y[:, 0]),
        )
    record = {
        "key": "a",
        "asset": "1",
        "caption": caption,
        "split": "train",
        "writer": r.writer,
        "response": json.dumps(s),
        "request_sha": digest(request(caption)),
        "response_sha": digest(json.dumps(s)),
    }
    build([record], tmp_path / "example", rig, r)
    with np.load(tmp_path / "example/train.npz") as z:
        np.testing.assert_array_equal(
            condition(execution(p, rig, **r.options)[1]), z["observations"]
        )


def test_identity_and_scene_protection():
    r = Recipe("sample", clock=estimator(0.9))
    src = shot()
    p0, _ = r.compile(json.dumps(src), caption="walk")
    assert p0.frames < src["frames"]
    src["events"] = [19, 23]
    p1, _ = r.compile(json.dumps(src), caption="walk")
    assert p1.to_dict() == Program.author(src).to_dict()
    src.pop("events")
    src["bindings"] = [
        {"joint": "Lfoot", "start": 4, "end": 11, "track": [[4, 0.2, 0.073, 0.0]]}
    ]
    p2, _ = r.compile(json.dumps(src), caption="walk")
    assert p2.to_dict() == Program.author(src).to_dict()
    with pytest.raises(ValueError):
        r.clock.schedule(p2, "walk", lambda p: p.execute())
    with pytest.raises(ValueError):
        estimator().schedule(p0, "", lambda p: p.execute())
    with pytest.raises(ValueError):
        MotionClock("a", lambda x: 0, np.zeros(26))
    assert (
        r.clock.identity()
        != MotionClock("sample", lambda x: 0, np.ones((26, 9))).identity()
    )


def test_deployment_prior(tmp_path):
    rng = np.random.default_rng(1)
    y = np.abs(rng.normal(size=(55, 10)))
    y[:, 0] += 45
    y[:, 4] = 0.0
    labels = ["move left", "轻轻一跃"] * 27 + ["step"]
    x = rng.normal(size=(55, 9))
    i = np.arange(55)
    a = TimingPrior.fit(y, [(labels, x, i)])
    b = TimingPrior.fit(y, [(labels[:3], x[:3], i[:3]), (labels[3:], x[3:], i[3:])])
    np.testing.assert_allclose(a.predict(labels, x), b.predict(labels, x), atol=1e-3)
    a.save(tmp_path / "prior.npz")
    c = TimingPrior.load(tmp_path / "prior.npz")
    assert a.fingerprint() == c.fingerprint()
    p = c.predict(labels, x)
    np.testing.assert_array_equal(p, a.predict(labels, x))
    assert (p > 0).all() and np.allclose(p[:, 4], 0.001)
    assert features(labels, x).shape == (55, 20)
    with pytest.raises(ValueError):
        TimingPrior.fit(y, [(labels, x, np.zeros(55, dtype=int))])
    with pytest.raises(ValueError):
        TimingPrior.fit(y, [(labels, x, i + 1)])
    with pytest.raises(ValueError):
        features([""], x[:1])


def test_integer_phase_distribution_and_explicit_gaps():
    from motius.coarse.rhythm import geometry, paced
    from motius.coarse.tempo import apply_clock, integer_clock

    p = Program.author(shot())
    t = instants(p)
    raw = geometry(p.execute(), t)
    gaps = np.ones(len(t) - 1, dtype=int)
    gaps[2] = 3
    for n in (11, 15, 18, 28, 43, 64, 130):
        z = paced(t, n, raw, gaps)
        assert z[0] == 0 and z[-1] == n - 1 and np.all(np.diff(z) >= gaps)
        assert np.max(abs(z - integer_clock(t, n, gaps))) <= 2
        q = apply_clock(p, t, z)
        np.testing.assert_array_equal(instants(q), z)
        for k in p.tracks:
            np.testing.assert_array_equal(
                np.array(p.tracks[k])[:, 1:], np.array(q.tracks[k])[:, 1:]
            )
    with pytest.raises(ValueError):
        apply_clock(p, t, t.astype(float))
    with pytest.raises(ValueError):
        apply_clock(p, t, t[::-1])
    with pytest.raises(ValueError):
        apply_clock(p, t[:-1], t[:-1])
    with pytest.raises(ValueError):
        paced(t, 30, np.full_like(raw, np.nan), gaps)
    with pytest.raises(ValueError):
        paced(t, len(t), raw, gaps)
    for n in (3, 8, 128, 3601):
        np.testing.assert_array_equal(
            paced(np.array([0, 17]), n, raw[:2], [1]), [0, n - 1]
        )


def test_dynamic_limit_is_evaluated_in_world_coordinates():
    from motius.coarse.rhythm import feasible
    from motius.coarse.tempo import apply_clock, rates

    p = Program.author(shot())
    t = instants(p)
    instant = apply_clock(p, t, np.arange(len(t)))
    render = lambda q: q.execute()
    limit = np.array([1.7, 5.0, 3.0, 3.0])
    assert (rates(instant) / limit).max() > 1.1
    ratio, q, c = feasible(p, p, t, instant, render, limit)
    assert ratio <= 1.0 and ratio == pytest.approx((rates(q) / limit).max())
    assert q.frames < 2 * p.frames
    np.testing.assert_array_equal(c, q.execute())
    very_small = limit * 0.001
    r, w, v = feasible(p, p, t, instant, render, very_small)
    assert r > 1 and np.isfinite(v).all() and w.frames == instant.frames


def test_integral_choice_has_lowest_cost_in_phase_band():
    from itertools import product

    from motius.coarse.rhythm import paced
    from motius.coarse.tempo import integer_clock

    ticks = np.array([0, 4, 10, 15, 19, 29])
    raw = np.column_stack([ticks, np.sin(ticks * 0.2)]) * 0.01
    gap = np.array([1, 2, 2, 2, 1])

    def score(z):
        frac = ticks * (z[-1] / ticks[-1])
        a = np.diff(z)
        b = np.diff(frac)
        m = np.diff(raw, axis=0)
        m = m / (np.sqrt(np.mean((m / b[:, None]) ** 2) * raw.shape[1]) + 0.01)
        h = m / b[:, None]
        v = m / a[:, None]
        local = 0.25 * np.sum(
            np.clip(np.linalg.norm(h, axis=1), 0.2, 2.3) ** 2 * (b / a - 1) ** 2
        )
        diff = np.diff(v, axis=0)
        change = np.diff(v - h, axis=0)
        return (
            local
            + 0.06 * ((frac - z) ** 2).sum()
            + (
                ((0.65 * change**2 + 0.35 * diff**2).sum(1))
                * np.minimum(1.0, 4 / (a[:-1] + a[1:]))
            ).sum()
        )

    for n in [11, 15, 31]:
        base = integer_clock(ticks, n, gap)
        chosen = paced(ticks, n, raw, gap)
        trials = np.array(list(product(range(-2, 3), repeat=len(ticks) - 2)))
        trial = base + np.pad(trials, ((0, 0), (1, 1)))
        best = min(score(x) for x in trial if np.all(np.diff(x) >= gap))
        assert score(chosen) == pytest.approx(best)


def test_prior_binding_and_command(tmp_path, monkeypatch):
    import sys

    from motius.coarse import language, native

    y = np.array(
        [[33, 2, 1, 1, 2, 2, 5, 1, 1, 0.1], [34, 2, 1, 1, 2, 2, 5, 1, 1, 0.1]], float
    )

    def embed(captions):
        return np.array([[float(len(v)) / 10, 0.35] for v in captions])

    captions = ["walk", "run"]
    model = TimingPrior.fit(y, [(captions, embed(captions), [0, 1])])
    proxy = np.zeros((26, 9))
    clock = model.clock("revision-a", embed, proxy)
    assert model.fingerprint() in clock.identity()["source"]
    np.testing.assert_allclose(
        clock.lookup("run"), model.predict(captions, embed(captions))[1]
    )
    assert clock.identity() != model.clock("revision-b", embed, proxy).identity()
    with pytest.raises(ValueError):
        model.clock("", embed, proxy)
    with pytest.raises(ValueError):
        model.clock("name", None, proxy)
    model.save(tmp_path / "prior.npz")
    np.save(tmp_path / "proxy.npy", proxy, allow_pickle=False)
    rig, *_ = synthetic(40)
    (tmp_path / "rig.json").write_text(json.dumps(rig.as_dict()))
    prompt = request("run")
    response = json.dumps(shot())
    inp = tmp_path / "replies.jsonl"
    inp.write_text(
        json.dumps(
            {
                "key": "id",
                "asset": "a",
                "split": "train",
                "writer": "v",
                "caption": "run",
                "response": response,
                "request_sha": digest(prompt),
                "response_sha": digest(response),
            }
        )
        + "\n"
    )

    class Local:
        def __init__(self, path, device):
            assert path == tmp_path and device == "cpu"

        def embed(self, x):
            return embed(x)

    monkeypatch.setattr(language, "Encoder", Local)
    out = tmp_path / "results"
    opts = [
        "native",
        "build",
        str(inp),
        str(out),
        "--rig",
        str(tmp_path / "rig.json"),
        "--writer",
        "v",
        "--free-clock",
        str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", opts)
    with pytest.raises(SystemExit):
        native.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [*opts, "--text-encoder", str(tmp_path), "--encoder-id", "revision-a"],
    )
    native.main()
    ref, _ = Recipe("v", clock=clock).compile(response, caption="run", rig=rig)
    _, view, _ = execution(ref, rig, **Recipe("v").options)
    with np.load(out / "train.npz") as z:
        np.testing.assert_array_equal(z["observations"], condition(view))
