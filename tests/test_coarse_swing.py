"""Protection of world-space beats, sub-beats, contacts and clock diagnostics."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_coarse_motion import synthetic

from motius.coarse import api, bounds, swing
from motius.coarse.adapt import level_for_sampling
from motius.coarse.ground import Ground
from motius.coarse.kinematics import FPS, norm
from motius.coarse.program import Program, condition, positions
from motius.coarse.project import planted


def run(n=61):
    rig, local, _, _ = synthetic(n)
    y = np.zeros((n, 21), dtype=np.float32)
    y[:, 1] = 0.86
    y[:, 9:15] = [0.33, 0.08, 0.24, -0.26, 0.09, 0.16]
    y[:, 15:21] = [0.09, 0.07, 0.1, -0.09, 0.07, 0.1]
    t = np.arange(n)
    y[:, 11] += 0.1 * np.sin(t * 0.36)
    y[:, 12] += 0.04 * np.sin(t * 0.4)
    y[:, 9] += 0.017 * (-1.0) ** t
    y[:, 14] += 0.025 * (-1.0) ** t
    events = sorted({0, n - 1, *range(4, n, 9)})
    return rig, local, Program(n, t, y, events=events)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_divided_difference_on_irregular_keys(order):
    rng = np.random.default_rng(8755 + order)
    for n in [9, 58, 129]:
        times = np.unique(np.r_[0, n - 1, rng.integers(n, size=n // 2)])
        p = rng.standard_normal((n, 3))
        exact = bounds._measure(p, times, np.zeros(n), order)
        full = bounds._measure(p, np.arange(n), np.zeros(n), order)
        assert 0 <= exact.minimum <= exact.value
        assert full.value == pytest.approx(full.minimum, abs=1.0e-7)
        assert full.value == pytest.approx(
            norm(np.diff(p, n=order, axis=0)).max() * FPS**order
        )
        for size in [0.0002, 0.55]:
            tol = rng.uniform(0.0, size, len(p))
            loose = bounds._measure(p, times, tol, order)
            assert 0 <= loose.minimum <= exact.minimum + 1.0e-7
            # Perturb the free knots and fill the unobserved gaps independently.
            x = rng.uniform(-2.0, 2.0, p.shape)
            d = rng.standard_normal(p.shape)
            scale = rng.uniform(0.0, 1.0, len(p)) * tol / norm(d)
            x[times] = (p + d * scale[:, None])[times]
            assert (
                norm(np.diff(x, n=order, axis=0)).max() * FPS**order
                >= loose.minimum - 1.0e-6
            )
        shift = bounds._measure(
            p + np.array([100.0, 0.0, -500.0]), times, np.zeros(n), order
        )
        assert shift.minimum == pytest.approx(exact.minimum, abs=1.0e-7)


def test_anchors_force_a_speed_and_jerk():
    rig, _, p = run(12)
    p.events = [0, 3, 4, 5, 6, 11]
    p.values[:, 9] = 0.11
    p.values[5, 9] = 1.11
    p.values[:, 10:12] = 0.01
    c = p.execute()
    stats = bounds.limits(p, c)["Lhand"]
    assert stats.speed.minimum == pytest.approx(30.0)
    assert stats.jerk.minimum == pytest.approx(3.0 * FPS**3)
    assert stats.jerk.witness == (3, 4, 5, 6)
    assert stats.speed.value == pytest.approx(stats.speed.minimum)
    relaxed = bounds.limits(p, c, tolerance=0.05)["Lhand"]
    assert relaxed.speed.minimum == pytest.approx(0.9 * FPS)
    assert relaxed.jerk.minimum == pytest.approx(2.6 * FPS**3)
    assert bounds.limits(p, c, tolerance=None)["Lhand"].jerk.minimum == 0.0
    z = swing.smooth(p, c, rig, 0.08)
    np.testing.assert_array_equal(c[p.events], z[p.events])


def test_smooth_preserves_anchors_and_bursts():
    rig, model, p = run(95)
    p.bindings = [
        {"joint": "Lfoot", "start": 12, "end": 44, "track": [[12, 0.09, 0.07, 0.1]]}
    ]
    x = p.execute()
    before = x.copy()
    y = swing.smooth(p, x, rig, 0.08)
    assert y is not x
    np.testing.assert_array_equal(x, before)
    np.testing.assert_array_equal(y[p.events], x[p.events])
    np.testing.assert_array_equal(x[:, :9], y[:, :9])
    np.testing.assert_array_equal(x[:, 15:], y[:, 15:])
    a, b = (positions(q.astype(float)) for q in [x, y])
    assert norm(a - b).max() <= 0.080001
    assert np.linalg.norm(np.diff(b, n=3, axis=0)) < 0.97 * np.linalg.norm(
        np.diff(a, n=3, axis=0)
    )
    assert np.all(swing.shock(b) <= swing.shock(a) + 1.1e-7)
    np.testing.assert_array_equal(planted(a)[1], planted(b)[1])
    for q, r in zip(swing.envelope(a).T, swing.envelope(b).T):
        t = swing.beats(q)
        np.testing.assert_array_equal(t, swing.beats(r))
        np.testing.assert_allclose(r[t], q[t], rtol=0.06, atol=1.0e-6)
    m = api.preflight(p, rig, swing_budget=0.08)
    world, sampled, _ = api.execution(p, rig, reach_budget=0.5, swing_budget=0.08)
    np.testing.assert_array_equal(world, m.curves)
    np.testing.assert_array_equal(sampled, level_for_sampling(world)[0])
    assert not condition(sampled)[:, 41:].any()
    trace = []

    def sampler(c):
        trace.append(c.copy())
        return model.copy()

    service = SimpleNamespace(generate=sampler, rig=rig)
    out = api.refine(service, p, reach_budget=0.5, swing_budget=0.08, strict=False)
    np.testing.assert_array_equal(trace[0], sampled)
    np.testing.assert_array_equal(out.curves, world)
    np.testing.assert_array_equal(
        api.execution(p, rig)[0], api.execution(p, rig, swing_budget=0.0)[0]
    )


def test_sparse_and_independent_poses_are_protected():
    rig, _, p = run()
    t = [0, 8, 21, 27, 42, 60]
    sparse = replace(p, values=p.values[t], times=t, events=[])
    src = sparse.execute()
    np.testing.assert_array_equal(swing.smooth(sparse, src, rig, 0.08)[t], src[t])
    track = [[0, 0.32, 0.16, 0.03], [30, 0.15, 0.17, 0.06], [42, 0.11, 0.28, 0.17]]
    custom = replace(p, tracks={"Lhand": track})
    x = custom.execute()
    y = swing.smooth(custom, x, rig, 0.05)
    np.testing.assert_array_equal(y[[0, 30, 42]], x[[0, 30, 42]])


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8])
def test_short_clips_have_finite_limits(n):
    rig, _, p = run()
    p = Program(n, np.arange(n), p.values[:n])
    x = p.execute()
    z = swing.smooth(p, x, rig, 0.08)
    np.testing.assert_array_equal(x[[0, -1]], z[[0, -1]])
    for rec in bounds.limits(p, z).values():
        for q in (rec.speed, rec.acceleration, rec.jerk):
            assert np.isfinite(q.value) and q.value >= q.minimum >= 0.0


def test_explicit_airborne_interval():
    rig, _, p = run()
    p.values[12:, 15:21] = [0.2, -0.07, -0.01, -0.3, -0.1, 0.3]
    x = p.execute()
    surface = Ground([(0, 11)])
    y = swing.smooth(p, x, rig, 0.08, floor=surface)
    np.testing.assert_array_equal(x[12:, 15:21], y[12:, 15:21])
    assert bounds.limits(p, y, floor=surface)["Lfoot"].speed.value > 0.0


@pytest.mark.parametrize(
    "value", [True, -0.2, np.nan, np.inf, "0.01", [], complex(1, 1)]
)
def test_reject_invalid_limits(value):
    rig, _, p = run()
    c = p.execute()
    with pytest.raises(ValueError):
        swing.smooth(p, c, rig, value)
    with pytest.raises(ValueError):
        bounds.limits(p, c, tolerance=value)


def test_invalid_or_augmented_inputs_do_not_get_rewritten():
    rig, _, p = run()
    c = p.execute()
    with pytest.raises(ValueError):
        bounds.limits(p, c[:, :21])
    with pytest.raises(ValueError):
        swing.smooth(p, c, None, 0.05)
    with pytest.raises(ValueError):
        swing.smooth(p, c, rig, 0.05, floor=None)
    bad = c.copy()
    bad[0, 1] = np.inf
    with pytest.raises(ValueError):
        bounds.limits(p, bad)
    c[:, 22] = 0.04
    with pytest.raises(ValueError):
        swing.smooth(p, c, rig, 0.08)
    with pytest.raises(ValueError):
        swing.smooth(
            replace(
                p,
                bindings=[
                    {
                        "joint": "Lhand",
                        "start": 2,
                        "end": 6,
                        "track": [[2, 0.2, 0.5, 0.34]],
                        "radius": 0.13,
                    }
                ],
            ),
            p.execute(),
            rig,
            0.08,
        )
