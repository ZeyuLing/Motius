"""Free swing restoration must never overwrite an attachment or a support."""

import numpy as np
import pytest
from test_coarse_motion import synthetic

from motius.coarse.continuity import orthogonalize
from motius.coarse.kinematics import (
    BASES,
    BODY73,
    TIPS,
    axis_angle,
    norm,
    to_global,
    to_local,
)
from motius.coarse.project import Result
from motius.coarse.recover import _arc, _rates, rescue


def test_banded_motion_fit_has_exact_pins_and_clearance():
    rng = np.random.default_rng(44)
    for n in (5, 11, 96):
        x = rng.normal(size=(n, 3)) * 0.03
        v = np.ones(n, bool)
        v[::4] = False
        m = np.ones(n) * 0.15
        y = rng.normal(size=(n, 3)) * 0.08
        delta = _arc(x, y, v, m, 0.83, 5.0, -np.ones(n) * 10)
        np.testing.assert_array_equal(delta[~v], 0.0)
        d1 = np.diff(np.eye(n), n=2, axis=0)
        d2 = np.diff(np.eye(n), n=3, axis=0)
        h = np.eye(n) + 5 * d1.T @ d1 + 3 * d2.T @ d2
        b = 0.83 * (y - x) - 3 * d2.T @ (d2 @ x)
        expected = np.linalg.solve(h[np.ix_(v, v)], b[v])
        np.testing.assert_allclose(delta[v], expected, atol=1.0e-9)
        constrained = _arc(x, y, v, m, 0.83, 5.0, -np.ones(n) * 0.002)
        assert constrained[:, 1].min() >= -0.00200001
        np.testing.assert_array_equal(constrained[~v], 0.0)
        np.testing.assert_allclose(constrained[:, ::2], delta[:, ::2], atol=1.0e-9)


def example(j, strength=0.39):
    n = 65
    rig, local, root, _p = synthetic(n)
    root = root.astype(float)
    root[:, 1] += 1.0
    true = to_global(orthogonalize(local), rig.parents)
    actual = true.copy()
    phase = np.sin(np.linspace(0, np.pi, n)) ** 4
    # Remove part of a swing, plus a brief high-frequency error on that limb.
    index = BODY73[BASES[j] : BASES[j] + 2]
    angle = strength * phase * (1.0 + 0.13 * np.cos(np.arange(n) * 1.3))
    actual[:, index] = axis_angle(0, angle)[:, None] @ true[:, index]
    ref = to_local(true, rig.parents)
    x = to_local(actual, rig.parents)
    goal = rig.positions(ref, root)[:, BODY73[TIPS]]
    mask = np.zeros((n, 4), bool)
    mask[:11, j] = True
    support = np.zeros_like(mask)
    support[-9:, j] = True
    err = norm(rig.positions(x, root)[:, BODY73[TIPS]] - goal)
    return rig, Result(root, x, goal, mask, support, err)


@pytest.mark.parametrize("j", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_free_excursion_improves_while_preserving_dynamics_and_contacts(j, dtype):
    rig, v = example(j)
    v.local = v.local.astype(dtype)
    local, root, old = v.local.copy(), v.root.copy(), v.residual.copy()
    rescue(v, rig)
    pins = (v.required | v.support)[:, j]
    np.testing.assert_array_equal(v.root, root)
    np.testing.assert_array_equal(v.local[pins], local[pins])
    np.testing.assert_array_equal(v.residual[pins], old[pins])
    other = np.ones(73, bool)
    other[BODY73[BASES[j] : BASES[j] + 3]] = False
    np.testing.assert_array_equal(v.local[:, other], local[:, other])
    before, after = [to_global(t, rig.parents) for t in (local, v.local)]
    h = BODY73[TIPS[j]]
    np.testing.assert_allclose(before[:, h], after[:, h], atol=1.0e-5)
    y = rig.positions(v.local, root)
    np.testing.assert_allclose(
        v.residual, norm(y[:, BODY73[TIPS]] - v.goals), atol=1.0e-6
    )
    assert v.residual[:, j].max() < 0.75 * old[:, j].max()
    assert v.residual[:, j].mean() < 0.8 * old[:, j].mean()

    def stats(t):
        x = rig.positions(t, root)[:, BODY73]
        r = _rates(t[:, BODY73])
        return np.array(
            [
                r.max(),
                np.percentile(r, 99),
                norm(np.diff(x, n=3, axis=0)).sum(),
                norm(np.diff(x[:, TIPS[j]] - v.goals[:, j], axis=0)).sum(),
            ]
        )

    assert np.all(stats(v.local) <= stats(local) + 1.0e-5)


def test_small_unreachable_and_fully_bound_paths_are_unchanged():
    for j in (0, 2):
        rig, v = example(j, 0.006)
        x = v.local.copy()
        rescue(v, rig)
        np.testing.assert_array_equal(x, v.local)
        v.goals[:, j, 1] += 5
        v.residual[:, j] += 5
        v.required[:, j] = True
        rescue(v, rig)
        np.testing.assert_array_equal(x, v.local)
