"""Ground clearance at the inner boundary of an arm's reachable shell."""

import numpy as np
import pytest

from motius.coarse.fold import capacity, unfold
from motius.coarse.kinematics import norm, shortest_arc, vec
from motius.coarse.project import _two_bone


def test_top_of_reachable_circle():
    start = np.array([[0.15, 0.14, 0.08], [0.2, 0.14, 0.05], [0.10, 0.80, 0.0]])
    goal = start + np.array([[0.0, -0.05, 0.0], [0.08, 0.0, 0.0], [0.0, -0.2, 0.35]])
    a, b = 0.30, 0.25
    high, slack = capacity(start, goal, a, b)
    np.testing.assert_allclose(slack[:2], [0.0, 0.03], atol=1e-8)
    assert high[0] < -0.15 and high[1] > 0.25
    for s, q, h in zip(start[1:], goal[1:], high[1:]):
        ray = q - s
        length = norm(ray)
        u = ray / length
        v = np.cross(u, np.eye(3)[np.argmin(abs(u))])
        v /= norm(v)
        offset = (length**2 + a**2 - b**2) / (2 * length)
        angle = np.linspace(0, 2 * np.pi, 8193)
        pts = (
            s
            + offset * u
            + np.sqrt(a * a - offset * offset)
            * (v * np.cos(angle[:, None]) + np.cross(u, v) * np.sin(angle[:, None]))
        )
        assert abs(pts[:, 1].max() - h) < 1e-6


@pytest.mark.parametrize("sign,j", [(1, 0), (-1, 1)])
@pytest.mark.parametrize("length", [37, 151])
def test_folded_wrist_clears_the_elbow_without_losing_contact(sign, j, length):
    base = 13 if j == 0 else 9
    n = length
    x = np.zeros((n, 24, 3))
    x[:, base - 1, 1] = 0.15
    g = np.broadcast_to(np.eye(3), (n, 24, 3, 3)).copy()
    b = np.zeros((24, 3))
    b[base : base + 3, 2] = [0.15, 0.30, 0.25]
    g[:, base - 1] = shortest_arc(np.array([0.0, 0.0, 1.0]), np.array([sign, 0.0, 0.0]))
    for k in range(base, base + 3):
        x[:, k] = x[:, k - 1] + vec(g[:, k - 1], b[k])
    goal = x[:, base] + np.array([0.0, -0.055, 0.0])
    # The wrist dips under the shoulder before leaving on the same side.
    goal[:, 2] = np.interp(
        np.arange(n), [0, 12, 17, n - 18, n - 13, n - 1], [0.2, 0.2, 0.0, 0.0, 0.2, 0.2]
    )
    before = g.copy()
    high, _ = capacity(x[:, base], goal, 0.30, 0.25)
    assert np.min(high) < -0.10
    unfold(g, x, b, base, goal)
    np.testing.assert_array_equal(g[[0, -1]], before[[0, -1]])
    high, margin = capacity(x[:, base], goal, 0.30, 0.25)
    assert high.min() >= 0.001 and margin.min() >= 0.0
    _two_bone(g, x, b, j, goal, np.zeros((n, 3)), np.zeros((n, 1)), True, True)
    elbow = x[:, base] + vec(g[:, base], b[base + 1])
    wrist = elbow + vec(g[:, base + 1], b[base + 2])
    assert elbow[:, 1].min() >= 0
    np.testing.assert_allclose(wrist, goal, atol=1e-6)
    # No additional correction when a legal elbow exists.
    saved = g.copy()
    unfold(g, x, b, base, goal)
    np.testing.assert_array_equal(g, saved)
