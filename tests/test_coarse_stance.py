"""Timing, geometric feasibility and exact locks during stance calibration."""

import json

import numpy as np
import pytest
from test_coarse_motion import synthetic

from motius.coarse.adapt import excess
from motius.coarse.api import execution
from motius.coarse.native import Recipe
from motius.coarse.program import Program
from motius.coarse.stance import StanceMap, _smooth


def upright(n=81):
    v = np.zeros((n, 63), np.float64)
    v[:, 1] = 0.83 + 0.025 * np.sin(np.linspace(0, 6, n))
    v[:, 9:15] = [0.2, 0.02, 0.09, -0.2, 0.02, 0.09]
    v[:, 15:21] = [0.12, 0.07, 0.03, -0.12, 0.07, 0.03]
    return v


def scene(n=81):
    return Program(n, np.arange(n), upright(n))


def test_fit_and_roundtrip(tmp_path):
    rig = synthetic()[0]
    a = upright()
    b = a.copy()
    b[:, 1] += 0.04
    model = StanceMap.fit([a], [b], rig)
    f = tmp_path / "stance.json"
    f.write_text(json.dumps(model.identity()))
    assert StanceMap.load(f) == model
    assert np.max(abs(model.apply(a, rig)[:, 1] - b[:, 1])) < 0.0001
    recipe = Recipe("writer", notation="keyframes", stance=model)
    assert recipe.identity(rig)["stance"] == model.identity()
    p = scene()
    c, _, _ = execution(p, rig, **recipe.options)
    np.testing.assert_allclose(c, model.apply(p.execute(), rig), atol=1e-6)
    plain = Recipe("writer", notation="keyframes")
    assert "stance" not in plain.identity(rig)
    np.testing.assert_allclose(execution(p, rig, **plain.options)[0], p.execute())
    with pytest.raises(ValueError):
        execution(p, rig, stance=model)
    with pytest.raises(ValueError):
        execution(p, None, **recipe.options)


def test_exact_boundaries_and_optional_channels():
    rig = synthetic()[0]
    model = StanceMap((0.0, 0.2), (0.0, 0.04))
    c = upright(161)
    original = c.copy()
    p = np.zeros(len(c), bool)
    p[78:88] = True
    c[8:12, 1] = 0.4
    c[20:28, 6] = np.pi
    c[40:57, [16, 19]] = 0.42
    c[100:106, 23] = 0.15
    c[118:125, 17] = -1.1
    c[133:138, 1] = 0.99
    c[150, 15] = 1.3
    copy = c.copy()
    out = model.apply(c, rig, pinned=p)
    np.testing.assert_array_equal(c, copy)
    identical = (c != original).any(1) | p
    np.testing.assert_array_equal(c[identical], out[identical])
    np.testing.assert_array_equal(np.delete(c, 1, axis=1), np.delete(out, 1, axis=1))
    assert np.all(out[:, 1] >= c[:, 1]) and np.max(out[:, 1] - c[:, 1]) > 0.03
    assert np.max(excess(out, rig).clip(0) - excess(c, rig).clip(0)) < 2.0e-6
    assert np.isfinite(out).all()


def test_bindings_freeze_whole_hip():
    from motius.coarse.interaction import bind_socket

    rig = synthetic()[0]
    q = StanceMap((0.0, 0.2), (0.0, 0.02))
    p = scene()
    b = bind_socket(
        p,
        "Rhand",
        26,
        51,
        [[26, -0.22, 0.85, 0.08], [51, -0.18, 0.84, 0.08]],
        [0.0, 0.0, 0.0],
    )
    c = execution(b, rig, authored=True)[0]
    d = execution(b, rig, authored=True, stance=q)[0]
    np.testing.assert_array_equal(c[26:52], d[26:52])
    assert (d[:10, 1] - c[:10, 1]).mean() > 0.01


@pytest.mark.parametrize("n", [1, 2, 3, 13, 128, 1600])
def test_banded_kkt(n):
    rng = np.random.default_rng(n + 327)
    a = rng.uniform(0.02, 0.09, n)
    bound = rng.uniform(0.015, 0.09, n)
    bound[::11] = 0
    x = _smooth(a, bound, 28.0)
    assert np.all((x <= bound) & (x >= 0))
    d = np.diff(x, n=2)
    grad = x - a
    if len(d):
        grad[:-2] += 28 * d
        grad[1:-1] -= 56 * d
        grad[2:] += 28 * d
    assert abs(x - np.clip(x - grad, 0.0, bound)).max() < 1e-6


def test_malformed():
    rig = synthetic()[0]
    for x, y in [
        ([0, 0], [0, 1]),
        ([0, 1], [0.2, 0.1]),
        ([0.1, 0.2], [0, np.nan]),
        ([0, 1, 2], [0, 1]),
    ]:
        with pytest.raises(ValueError):
            StanceMap(x, y)
    model = StanceMap((0.0, 0.2), (0.0, 0.04))
    with pytest.raises(ValueError):
        StanceMap.fit([], [], rig)
    with pytest.raises(ValueError):
        model.apply(upright(), rig, pinned=np.ones(8, bool))
    with pytest.raises(ValueError):
        model.apply(upright().astype(int), rig)
    with pytest.raises(ValueError):
        model.apply(np.full((3, 21), np.nan), rig)


def test_angular_compensation_roundtrip(tmp_path):
    from motius.coarse.stance import _room

    rig = synthetic()[0]
    a = upright(240)
    c = a.copy()
    c[:, 1] += 0.035
    model = StanceMap.fit(iter([a]), iter([c]), rig, stabilize=True)
    f = tmp_path / "leg.json"
    f.write_text(json.dumps(model.identity()))
    assert StanceMap.load(f) == model and model.version == 2
    b = model.apply(a, rig)
    assert abs(np.mean(b[:, 1] - c[:, 1])) < 0.002
    assert np.min(_room(b, rig)[0]) >= 0.00079
    np.testing.assert_array_equal(
        StanceMap(model.draft, model.draft, 2).apply(a, rig), a
    )
    obj = model.identity()
    for bad in (0, True, "2", 3, 2.0):
        obj["version"] = bad
        f.write_text(json.dumps(obj))
        with pytest.raises(ValueError):
            StanceMap.load(f)


def test_acceleration_and_exact_locks():
    from motius.coarse.stance import _room

    rig = synthetic()[0]
    rng = np.random.default_rng(421)
    a = upright(643)
    a[:, 1] += rng.normal(0, 0.008, len(a))
    a[78:88, 24] = 1.0
    p = np.zeros(len(a), bool)
    p[137:154] = True
    a[220:270, 1] = 0.47
    a[310:330, [16, 19]] = 0.45
    a[421:456, 17] = 1.5
    original = a.copy()
    b = StanceMap((0.0, 0.2), (0.0, 0.077), 1).apply(a, rig, pinned=p)
    c = StanceMap((0.0, 0.2), (0.0, 0.077), 2).apply(a, rig, pinned=p)
    np.testing.assert_array_equal(a, original)
    np.testing.assert_array_equal(np.delete(a, 1, axis=1), np.delete(c, 1, axis=1))
    for lo, hi in [(78, 88), (137, 154), (220, 270), (310, 330), (421, 456)]:
        np.testing.assert_array_equal(a[lo:hi], c[lo:hi])
    assert np.all(c[:, 1] >= a[:, 1])
    assert np.max(excess(c, rig).clip(0) - excess(a, rig).clip(0)) < 2.0e-6

    def curvature(v):
        delta = _room(v, rig)[-1]
        theta = np.arccos(np.clip((delta**2).sum(-1) / (0.42**2 * 2) - 1, -1, 1))
        return abs(np.diff(theta, n=2, axis=0)).mean()

    assert curvature(c) < 0.6 * curvature(b)


def test_feasible_fallback():
    from motius.coarse.stance import _active_set, _band, _product

    rng = np.random.default_rng(986)
    for n in (8, 18, 83):
        a = _band(n, 1.4e4)
        target = rng.normal(0.06, 0.012, size=n)
        bound = rng.uniform(0, 0.12, size=n)
        bound[2::11] = 0
        x = _active_set(a, target, bound, target)
        assert np.all((x <= bound) & (x >= 0))
        grad = _product(a, x) - target
        np.testing.assert_allclose(x, np.clip(x - grad, 0.0, bound), rtol=0, atol=1e-7)
