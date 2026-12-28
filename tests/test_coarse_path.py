"""Check the rigid trajectory correction against independent dense solves."""

from __future__ import annotations

import numpy as np
import pytest

from motius.coarse import path


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 18, 61])
@pytest.mark.parametrize("w", [0.0, 0.01, 1.0, 150.0])
def test_elimination_banded(n, w):
    rng = np.random.default_rng(n)
    x = rng.normal(size=(n, 3))
    values = rng.normal(size=(n, 3))
    pins = rng.random(n) < 0.24
    pins[0] = True
    free = ~pins
    d = np.diff(np.eye(n), axis=0, n=3)
    a = np.eye(n) + w * (d.T @ d)
    rhs = x[free] - a[free][:, pins] @ values[pins]
    expected = values.copy()
    expected[free] = np.linalg.solve(a[free][:, free], rhs)
    out = path._solve(x, pins, values, w)
    np.testing.assert_array_equal(out[pins], values[pins])
    np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("box", [False, True])
def test_world_pins_travel_and_ground(box):
    rng = np.random.default_rng(693)
    for n in (3, 32, 4097):
        x = rng.uniform(-0.12, 0.12, size=(n, 3))
        x[:, 1] -= 0.04
        pins = np.zeros(n, bool)
        pins[[0, n // 2, n - 1]] = True
        gap = rng.uniform(0, 0.21, size=n)
        gap[pins] = 0.0
        orig = x.copy()
        out = path.smooth_displacement(x, pins, gap=gap.tolist(), crate=box)
        assert (
            np.linalg.norm(out, axis=1).max() <= np.linalg.norm(x, axis=1).max() + 1e-12
        )
        np.testing.assert_array_equal(x, orig)
        np.testing.assert_array_equal(out[pins], 0.0)
        assert np.all(gap + out[:, 1] >= -1e-12)
        if box:
            np.testing.assert_array_equal(out[gap < 0.035, ::2], 0.0)
        assert np.all(path.smooth_displacement(x, np.ones(n, bool)) == 0.0)


@pytest.mark.parametrize(
    "x,mask,kw",
    [
        (np.nan, [True], {}),
        (np.zeros((2, 2)), [0, 1], {}),
        (np.zeros((3, 3)), [1, 0], {}),
        (np.zeros((2, 3)), [0, 0], {"gap": [0.1, np.inf]}),
        (np.zeros((2, 3)), [0, 0], {"weight": -1}),
    ],
)
def test_invalid(x, mask, kw):
    with pytest.raises(ValueError):
        path.smooth_displacement(x, mask, **kw)


def test_whole_trajectory_decision(monkeypatch):
    refs = ["similarity", "fixed", "smooth"]

    def check(costs, n):
        monkeypatch.setattr(path, "_cost", lambda *args: costs[refs.index(args[-1])])
        assert path.choose_path(None, None, None, None, refs) == refs[n]

    def cost(a, b=0, e=0):
        return b, np.array([a, a, 0, 0, 0, e])

    check([cost(3), cost(2), cost(1, 0, 1)], 1)
    check([cost(3), cost(3), cost(4)], 1)
    check([cost(3), cost(4), cost(2)], 2)
    check([cost(3), cost(1, 2), cost(2, 1)], 0)
    check([cost(3, 1), cost(4), cost(2, 2)], 1)
    check([cost(3, 2), cost(4, 2), cost(5, 1)], 2)
    with pytest.raises(ValueError, match="ground"):
        path.choose_path(None, None, None, None, refs, strict=True)
