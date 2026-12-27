"""Continuity, analytic gradient and non-interference of free-limb corrections."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
from test_coarse_motion import synthetic
from test_coarse_recover import example

from motius.coarse import balance as fit
from motius.coarse.kinematics import BODY73, EXTRA73, TIPS, norm, to_global
from motius.coarse.project import Result, project


@pytest.mark.parametrize("j", range(4))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reach_and_locked_world_frames(j, dtype):
    rig, res = example(j)
    res.local = res.local.astype(dtype)
    old = res.local.copy()
    root = res.root.copy()
    pins = res.support[:, j] | res.required[:, j]
    before = rig.positions(old, root)
    e = res.residual.copy()
    fit.balance(res, rig)
    p = rig.positions(res.local, root)
    np.testing.assert_array_equal(root, res.root)
    np.testing.assert_array_equal(old[pins], res.local[pins])
    np.testing.assert_array_equal(old[:, EXTRA73], res.local[:, EXTRA73])
    np.testing.assert_allclose(
        res.residual, norm(p[:, BODY73[TIPS]] - res.goals), atol=2e-6
    )
    assert res.residual[:, j].max() < 0.65 * e[:, j].max()
    assert np.min(p[..., 1]) >= 0.0
    a, b = (to_global(x[:, BODY73].astype(float)) for x in (old, res.local))
    fixed = [0, 4, 7, *TIPS]
    np.testing.assert_allclose(b[:, fixed], a[:, fixed], atol=1.0e-6)
    assert norm(p[:, 7] - before[:, 7]).max() <= 0.060001
    # The independent fallback leaves the other arm intact.
    if j < 2:
        np.testing.assert_allclose(
            p[:, BODY73[TIPS[1 - j]]], before[:, BODY73[TIPS[1 - j]]], atol=3e-6
        )
    np.testing.assert_allclose(np.linalg.det(res.local), 1.0, atol=3.0e-6)


def test_pinned_opposite_arm_allows_a_unilateral_solution():
    rig, out = example(0)
    old = out.local.copy()
    out.required[:, 1] = True
    error = out.residual[:, 0].max()
    fit.balance(out, rig)
    assert out.residual[:, 0].max() < 0.8 * error
    keep = np.ones(73, dtype=bool)
    keep[BODY73[13:16]] = False
    np.testing.assert_array_equal(old[:, keep], out.local[:, keep])


@pytest.mark.parametrize(
    ("j", "lower"), [(None, False), (None, True), (0, False), (3, False)]
)
def test_full_objective_has_analytic_directional_derivative(monkeypatch, j, lower):
    rig, res = example(j or 0)
    js = [0, 1] if j is None else [j]
    if lower:
        h = rig.positions(res.local, res.root)[:, BODY73[TIPS[:2]], 1].min()
        res.root[:, 1] -= h - 0.015
        res.goals[..., 1] -= h - 0.015
    free = ~(res.required[:, js] | res.support[:, js]).any(1)
    calls = []

    def check(fn, v, jac, **_):
        assert jac
        rng = np.random.default_rng(7)
        x = rng.normal(0, 0.02, size=v.shape)
        for _ in range(3):
            d = rng.normal(size=x.shape)
            d /= np.linalg.norm(d)
            eps = 1.0e-6
            diff = (fn(x + eps * d)[0] - fn(x - eps * d)[0]) / (2 * eps)
            np.testing.assert_allclose(diff, fn(x)[1] @ d, rtol=2e-6, atol=2e-7)
        calls.append(True)
        # A numerical failure must never propagate into the playback state.
        return SimpleNamespace(x=np.full_like(v, np.nan))

    monkeypatch.setattr(fit, "minimize", check)
    assert not list(
        fit._solve(res.local, res.root, rig, res.goals[:, js], free, j, 0.36)
    )
    assert calls == [True]


def test_order_statistics_and_pins_across_multiple_windows():
    rig, v = example(2)

    def tiled(a):
        # Put one of the degraded swings directly across frame 192.
        return np.roll(np.concatenate([a] * 6), 30, axis=0)

    r = Result(
        *(
            tiled(a)
            for a in (v.root, v.local, v.goals, v.required, v.support, v.residual)
        )
    )
    before = r.local.copy()
    old = r.residual.copy()
    fixed = (r.required | r.support).any(1)
    fit.balance(r, rig)
    np.testing.assert_array_equal(r.local[fixed], before[fixed])
    assert r.residual[:, 2].mean() < old[:, 2].mean()
    assert r.residual[191:193, 2].max() < old[191:193, 2].max()
    assert (
        np.percentile(fit._speed(r.local), 99)
        <= np.percentile(fit._speed(before), 99) + 1e-7
    )
    assert np.max(fit._speed(r.local)) <= np.max(fit._speed(before)) + 1e-7


def test_disabled_on_edit_or_extra_controls(monkeypatch):
    rig, local, root, program = synthetic(32)
    base = program.execute()[:, :21]
    calls = []
    monkeypatch.setattr(fit, "balance", lambda *args: calls.append(True))
    project(local, base, rig, program)
    assert calls == [True]
    exact = project(local, np.pad(base, ((0, 0), (0, 42))), rig, program)
    short = project(local, base, rig, program)
    np.testing.assert_array_equal(short.local, exact.local)
    with pytest.raises(ValueError, match="executable"):
        project(local, base[:, :20], rig)
    calls.clear()
    for kw in (
        {"frozen_upper": True},
        {"frozen_digits": True},
        {"guard": False},
        {"continuity": False},
        {"soft": 0},
    ):
        project(local, base, rig, program, **kw)
    from motius.coarse.program import observed

    rich = observed(to_global(local[:, BODY73]), root, rig.body)
    project(local, rich, rig, program)
    assert not calls


def test_explicit_pole_and_prop_take_priority(monkeypatch):
    from dataclasses import replace

    from motius.coarse.project import bind_object

    rig, local, _root, p = synthetic(34)
    curves = p.execute()[:, :21]
    calls = []
    monkeypatch.setattr(fit, "balance", lambda *args: calls.append(True))
    pole = replace(
        p, tracks={"Lpole": [[0, 0.44, 0.21, -0.18], [33, 0.51, 0.17, -0.11]]}
    )
    project(local, curves, rig, pole)
    rigid = bind_object(p, "Lhand", 9, 15, [[9, 0.34, 1.12, 0.27]], [0, 0, 0])
    project(local, curves, rig, rigid)
    assert not calls


def test_partial_and_very_short_windows_have_no_duplicate_interiors():
    rng = np.random.default_rng(12)
    for n in (7, 192, 193, 195, 239, 257, 384, 385, 4060):
        spans = list(fit._windows(rng.uniform(size=n)))
        assert all(0 < end - start <= fit._BLOCK for start, end in spans)
        assert spans[0][0] == 0 and spans[-1][1] == n
        assert all(u == v for (_, u), (v, _) in itertools.pairwise(spans))
        if n > fit._BLOCK:
            assert min(b - a for a, b in spans) >= fit._BLOCK // 4


def test_reject_a_cross_boundary_speed_outlier():
    from motius.coarse.kinematics import axis_angle

    _, v = example(3)
    old = np.tile(v.local, (6, 1, 1, 1))
    limits = fit._thresholds(old)
    cut = old[186:220]
    new = cut.copy()
    assert fit._safe(cut, new, limits)
    new[6:, 39] = axis_angle(1, 0.62) @ new[6:, 39]
    assert not fit._safe(cut, new, limits)
