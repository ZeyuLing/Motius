"""Reach preflight is optional. Protected contacts always win."""

from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest
from test_coarse_motion import synthetic

from motius.coarse import api, envelope
from motius.coarse.adapt import constraints, level_for_sampling
from motius.coarse.ground import Ground
from motius.coarse.kinematics import norm
from motius.coarse.program import Program, condition, positions


def take(x=0.46):
    rig, local, _, _ = synthetic(31)
    root = np.zeros((3, 21), dtype=np.float32)
    root[:, 1] = 0.86
    root[:, 9:15] = [0.33, 0.15, 0.1, -0.33, 0.15, 0.1]
    root[:, 15:21] = [0.09, 0.07, 0.1, -0.09, 0.07, 0.1]
    root[1, 0] = x
    bindings = [
        {"joint": "Lfoot", "start": 8, "end": 22, "track": [[8, 0.09, 0.07, 0.1]]}
    ]
    return rig, local, Program(31, [0, 15, 30], root, bindings, [0, 15, 30])


def test_authoring_and_sampling_share_fit():
    rig, rot, p = take()
    src = p.execute()
    before = api.execution(p, rig, authored=True)[0]
    mask = constraints(p)[0]
    fit = api.preflight(p, rig)
    assert (
        fit.peak >= fit.minimum - 1.0e-6
        and fit.minimum > 0.07
        and 0 < fit.rms < fit.peak
    )
    assert fit.anchor_error < 1.0e-6 and fit.changed_frames >= 8
    with pytest.raises(ValueError, match="lower bound"):
        api.execution(p, rig, reach_budget=fit.peak - 0.02)
    direct, cond, _inv = api.execution(p, rig, reach_budget=fit.peak)
    np.testing.assert_array_equal(direct, fit.curves)
    np.testing.assert_array_equal(cond, level_for_sampling(direct)[0])
    np.testing.assert_array_equal(direct[:, 3:9], before[:, 3:9])
    np.testing.assert_allclose(
        positions(direct)[mask], positions(src)[mask], atol=1.0e-6
    )
    np.testing.assert_array_equal(p.execute(), src)
    np.testing.assert_array_equal(api.execution(p, rig, authored=True)[0], before)
    assert not condition(cond)[:, 41:].any()
    observed = []

    def sampler(x):
        observed.append(x)
        return rot.copy()

    engine = SimpleNamespace(generate=sampler, rig=rig)
    with pytest.raises(ValueError, match="exceeds"):
        api.refine(engine, p, reach_budget=0.001)
    assert not observed
    animation = api.refine(engine, p, reach_budget=fit.peak, strict=False)
    assert len(observed) == 1
    np.testing.assert_array_equal(observed[0], cond)
    np.testing.assert_array_equal(animation.curves, direct)
    np.testing.assert_array_equal(animation.final.required, mask)


@pytest.mark.parametrize("x", [None, -1.0, np.nan, np.inf, False, True, "1", [1.0]])
def test_invalid_fit_budget(x):
    rig, _, p = take()
    with pytest.raises(ValueError):
        api.preflight(p, rig).within(x)


def test_unbound_and_below_platform():
    rig, _, p = take(0.0)
    p = replace(p, bindings=[])
    plain = api.execution(p, rig, authored=True)[0]
    plan = api.preflight(p, rig)
    assert plan.peak == plan.minimum == plan.free_excess == 0.0
    np.testing.assert_array_equal(plain, plan.within(0))
    a = p.values.copy()
    a[0, 1] -= 1.0
    a[0, [16, 19]] -= 1.0
    take2 = replace(p, values=a)
    platform = Ground([(17, 30)])
    candidate = api.preflight(take2, rig, floor=platform)
    assert candidate.curves[0, 16] < -0.80
    assert api.preflight(take2, rig).curves[0, 16] > 0.054
    np.testing.assert_array_equal(
        candidate.curves, api.execution(take2, rig, reach_budget=0.0, floor=platform)[0]
    )


def test_too_far_and_unsupported_controls():
    rig, _, p = take()
    other = {"joint": "Rfoot", "start": 14, "end": 22, "track": [[14, -2.0, 0.07, 0.1]]}
    with pytest.raises(ValueError, match="at 14"):
        api.preflight(replace(p, bindings=p.bindings + [other]), rig)
    with pytest.raises(ValueError, match="world"):
        api.preflight(replace(p, bindings=[dict(other, space="actor")]), rig)
    with pytest.raises(ValueError, match="rig"):
        api.preflight(p, None)
    full = np.pad(p.values, ((0, 0), (0, 42)))
    full[:, 21] = 1.0
    with pytest.raises(ValueError, match="endpoint"):
        api.preflight(replace(p, values=full), rig)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_coupled_projection(k):
    t = np.arange(k) * 2 * np.pi / k
    points = np.stack((np.cos(t), np.sin(t), np.full(k, 3.0)), axis=1)
    radius = np.full(k, np.sqrt(2))
    for perm in permutations(range(k)):
        v = points[list(perm)]
        d = envelope._closest(v, radius)
        assert d is not None and np.all(norm(v - d) <= radius + 1.0e-7)
        if k > 1:
            np.testing.assert_allclose(d, [0, 0, 2], atol=1.0e-7)
        else:
            np.testing.assert_allclose(norm(d), np.sqrt(10) - np.sqrt(2))


def test_singleton_empty_and_tangent():
    r = np.ones(2)
    assert envelope._closest(np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]), r) is None
    target = np.array([[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    np.testing.assert_allclose(envelope._closest(target, r), [3.0, 0.0, 0.0])
    np.testing.assert_allclose(
        envelope._closest(target[:1].repeat(2, 0), r), [1.0, 0.0, 0.0]
    )
    p, _, _ = envelope._project_all(target[None], r, np.ones((1, 2), bool))
    np.testing.assert_allclose(p, [[3.0, 0.0, 0.0]], atol=1.0e-7)


def test_fitted_free_effector_never_changes_time_or_root():
    rig, _, p = take(0.0)
    x = p.values.copy()
    x[1, 9] = 1.6
    one = replace(p, values=x)
    c = api.preflight(one, rig).within(0.0)
    assert c.shape == (31, 63)
    base = api.execution(one, rig, authored=True)[0]
    np.testing.assert_array_equal(c[:, :9], base[:, :9])
    assert c[15, 9] < 1.1
    assert p.events == one.events


from motius.coarse.kinematics import BODY73, EXTRA73, TIPS
from motius.coarse.project import Result
from motius.coarse.repair import clear_free


def below(t=32, low=12):
    rig, q, r, _ = synthetic(t)
    q = q.astype(float)
    r = r.astype(float)
    a = rig.positions(q, r)
    r[:, 1] += 0.016 - a[:, :, 1].min(1)
    r[low, 1] -= 0.043
    fixed = np.zeros((t, 4), bool)
    fixed[[1, 8], 0] = True
    supports = np.zeros_like(fixed)
    supports[[5, 10], 2] = True
    y = rig.positions(q, r)
    goals = y[:, BODY73[TIPS]]
    pose = Result(r, q, goals, fixed, supports, np.zeros_like(fixed, float))
    return rig, pose


@pytest.mark.parametrize("smooth", [False, True])
def test_free_lift_only_between_contacts(smooth):
    rig, x = below()
    org = rig.positions(x.local, x.root)
    y = clear_free(x, rig, 0.045, smooth=smooth, strict=True)
    assert y is not x
    assert np.isclose(np.max(y.root[:, 1] - x.root[:, 1]), 0.02725, atol=1.0e-7)
    mask = x.required | x.support
    np.testing.assert_array_equal(y.root[mask.any(1)], x.root[mask.any(1)])
    np.testing.assert_array_equal(y.root[:, [0, 2]], x.root[:, [0, 2]])
    np.testing.assert_array_equal(y.local[:, EXTRA73], x.local[:, EXTRA73])
    np.testing.assert_array_equal(y.local[:, BODY73[:8]], x.local[:, BODY73[:8]])
    if not smooth:
        np.testing.assert_array_equal(x.local, y.local)
    actual = rig.positions(y.local, y.root)
    assert actual[:, :, 1].min() >= -0.000002
    np.testing.assert_allclose(
        actual[:, BODY73[TIPS]][mask], org[:, BODY73[TIPS]][mask], atol=1.0e-8
    )
    np.testing.assert_allclose(
        y.residual, norm(actual[:, BODY73[TIPS]] - x.goals), atol=1.0e-7
    )
    assert clear_free(y, rig, 0.045, strict=True) is y


@pytest.mark.parametrize("bad", [True, np.nan, np.inf, -0.01, "0.1"])
def test_clearance_checks_budget(bad):
    rig, x = below()
    with pytest.raises(ValueError):
        clear_free(x, rig, bad)


@pytest.mark.parametrize("low,limit", [(8, 0.05), (10, 0.05), (12, 0.01)])
def test_locked_or_excessive_crossing_must_fail(low, limit):
    rig, x = below(low=low)
    assert clear_free(x, rig, limit) is x
    with pytest.raises(ValueError, match="travel budget"):
        clear_free(x, rig, limit, strict=True)
    mask = Ground([(0, low - 1)]).active(len(x.root))
    assert clear_free(x, rig, limit, active=mask, strict=True) is x


def test_partly_visible_surface():
    rig, x = below()
    mask = Ground([(0, 14)]).active(len(x.root))
    assert clear_free(x, rig, 0.05, active=np.zeros_like(mask), strict=True) is x
    y = clear_free(x, rig, 0.05, active=mask, strict=True)
    np.testing.assert_array_equal(x.local, y.local)
    np.testing.assert_array_equal(x.root[~mask], y.root[~mask])
    assert y.root[12, 1] > x.root[12, 1]
    with pytest.raises(ValueError):
        clear_free(x, rig, 0.05, active=mask[1:])


def test_preflight_and_final_floor_use_separate_budgets():
    rig, q, p = take(0.30)
    seen = []
    sampler = SimpleNamespace(rig=rig, generate=lambda x: seen.append(x) or q.copy())
    with pytest.raises(ValueError):
        api.refine(sampler, p, reach_budget=0.1, free_clearance=-0.01)
    assert not seen
    a = api.refine(sampler, p, reach_budget=0.1, free_clearance=0.04, strict=False)
    assert len(seen) == 1
    np.testing.assert_array_equal(a.curves, api.preflight(p, rig).curves)


@pytest.mark.parametrize("tiny", [1.24e-7, 9.0e-7])
def test_float32_contact_roundoff_keeps_free_intervals_eligible(tiny):
    rig, x = below()
    x = replace(x, grip_penetration=tiny, local=x.local.astype(np.float32))
    after = clear_free(x, rig, 0.045, strict=True)
    assert after is not x and after.grip_penetration == tiny
    assert rig.positions(after.local, after.root)[..., 1].min() >= -1.0e-6


@pytest.mark.parametrize("vals", [{"grip_penetration": 0.0001}, {"surface_hits": 1}])
def test_keep_contact_failures_visible(vals):
    rig, x = below()
    x = replace(x, **vals)
    assert clear_free(x, rig, 0.045) is x
    with pytest.raises(ValueError, match="travel budget"):
        clear_free(x, rig, 0.045, strict=True)
