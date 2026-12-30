"""Versioned reach keys from a clip, raw draft, batch or checkpoint."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from motius.coarse import anatomy, api, capture
from motius.coarse.adapt import constraints
from motius.coarse.kinematics import BODY, BODY73, PARENT, heading, norm, to_global
from motius.coarse.program import condition, observed, positions
from test_coarse_motion import synthetic


def sample(n=47):
    rig, q, root, _ = synthetic(n)
    q = q.astype(float)
    t = np.arange(n)
    u = t / max(1, n - 1)
    q[:, 0] = heading(2 * np.pi * u) @ q[:, 0]
    root = root.astype(float)
    root[:, 1] += 0.10 * np.sin(t * 0.3)
    root[n // 2, 0] += 0.27
    x = observed(to_global(q, rig.parents)[:, BODY73], root, rig.body)
    return rig, q, root, x


@pytest.mark.parametrize("length", [1, 2, 3, 47, 135])
def test_close_loop_in_world_space(length):
    rig, _, _, x = sample(length)
    t = length // 2
    d = capture.fit(x, rig, beats=[(t, "peak")], position=0.02, angle=3.0)
    saved = json.loads(json.dumps(d, allow_nan=False))
    assert [t, "peak"] in [r[:2] for r in saved["rows"]]
    p = api.compile_program(saved, rig=rig)
    assert p.frames == length and t in p.events
    y = p.execute().astype(float)
    x = x.astype(float)
    assert np.max(norm(positions(y) - positions(x))) <= 0.02
    assert np.max(norm(y[:, :3] - x[:, :3])) <= 0.02
    assert np.max(abs(y[:, 3:9] - x[:, 3:9])) <= np.deg2rad(3.0)


def test_replay_over_neutral_shoulder_without_clipping():
    rig, _, _, x = sample()
    x[:, 9:12] = [0.7, 0.75, 0.15]
    d = capture.fit(x, rig, position=0.005, angle=2.0)
    assert d["limit"] is False
    p = api.compile_program(d, rig=rig)
    assert np.max(capture._ratio(x, p.execute().astype(float), 0.005, 2.0)) <= 1.0
    constrained = anatomy.program(d, rig, limit=True)
    assert (
        np.max(capture._ratio(x, constrained.execute().astype(float), 0.005, 2.0)) > 1.0
    )
    with pytest.raises(ValueError):
        anatomy.program(dict(d, limit=1), rig)


def test_sparse_support_from_recording_preserves_edges():
    rig, _, _, x = sample()
    s = np.zeros((len(x), 4), bool)
    s[8:14, 3] = True
    x[8:14, 18:21] = [0.1112, 0.07, 0.03587]
    d = capture.fit(x, rig, beats=[(9, "heel")], support=s)
    p = anatomy.program(d, rig)
    y = p.execute().astype(float)
    assert {0, 8, 9, 13, len(x) - 1} <= set(p.events)
    np.testing.assert_array_equal(constraints(p)[0], s)
    np.testing.assert_allclose(positions(x)[s], positions(y)[s], atol=1.0e-6)
    assert capture._ratio(x, y, 0.018, 4.0).max() <= 1.0


def test_body_only_inversion_keeps_direction_words():
    rig, q, r, x = sample()
    keys = [4, 21]
    a = api.invert(
        r,
        q,
        rig.names,
        rig.parents,
        rig.offsets,
        as_reach=True,
        events=keys,
        detail=True,
    )
    b = api.invert(
        r, q[:, BODY73], BODY, PARENT, rig.body, as_reach=True, events=keys, detail=True
    )
    assert a == b and a["format"] == "reach-v1"
    p = api.compile_program(a, rig=rig)
    assert p.events == [v[0] for v in p.arcs["pose"]] and set(keys) <= set(p.events)
    assert capture._ratio(x, p.execute().astype(float), 0.018, 4.0).max() <= 1.0001
    with pytest.raises(ValueError):
        api.invert(
            r, q, rig.names, rig.parents, rig.offsets, as_reach=True, as_rows=True
        )


@pytest.mark.parametrize(
    "kw",
    [
        {"position": True},
        {"angle": 0},
        {"position": np.nan},
        {"beats": [(4, "a"), (4, "b")]},
        {"beats": [(False, "a")]},
        {"beats": [(1, "")]},
        {"beats": [(47, "a")]},
    ],
)
def test_bad_fit(kw):
    rig, _, _, x = sample()
    with pytest.raises(ValueError):
        capture.fit(x, rig, **kw)


def test_program_to_training_and_inference(tmp_path, monkeypatch):
    from motius.coarse import sample as fm
    from motius.coarse import weak
    from motius.coarse.__main__ import cli

    rig, q, r, _x = sample()
    src = tmp_path / "motion.npz"
    np.savez(
        src, root=r, local=q, offsets=rig.offsets, names=rig.names, parents=rig.parents
    )
    rigfile = tmp_path / "rig.json"
    rigfile.write_text(json.dumps(rig.as_dict()))
    table = tmp_path / "capture.json"
    compiled = tmp_path / "plain.json"
    batch = tmp_path / "drafts.json"
    rendered = tmp_path / "drafts.npz"
    result = tmp_path / "take.npz"

    def run(*args, fn=cli):
        monkeypatch.setattr(sys, "argv", ["motius.coarse", *map(str, args)])
        fn()

    run("invert", src, table, "--reach-rows", "--detail", "--events", 7, 24)
    run("compile", table, compiled, "--rig", rigfile)
    p = api.load_program(compiled)
    assert p.arcs and {7, 24} <= set(p.events)
    batch.write_text(
        json.dumps(
            {
                "clip": json.loads(table.read_text()),
                "prior": json.loads(compiled.read_text()),
            }
        )
    )
    run(batch, rendered, "--rig", rigfile, "--literal-wrists", fn=weak.cli)
    seen = []

    def generate(c, **options):
        seen.append(condition(c))
        return q.copy()

    monkeypatch.setattr(
        fm.Sampler,
        "load",
        staticmethod(lambda *a, **kw: SimpleNamespace(rig=rig, generate=generate)),
    )
    run(
        "refine",
        table,
        result,
        "--checkpoint",
        "unused",
        "--authored",
        "--literal-wrists",
    )
    assert len(seen) == 1
    with np.load(rendered) as f:
        assert list(f["keys"]) == ["clip", "prior"]
        np.testing.assert_array_equal(f["observations"], np.concatenate(seen * 2))
    with np.load(result) as f:
        assert f["root"].shape == r.shape
