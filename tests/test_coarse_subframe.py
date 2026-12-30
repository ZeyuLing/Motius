"""Fractional wrist evaluation on the same skeleton before and after a path edit."""

from types import SimpleNamespace

import numpy as np
import pytest
from motius.coarse.kinematics import (
    BODY,
    BODY73,
    PARENT,
    TIPS,
    Rig,
    axis_angle,
    to_global,
)
from motius.coarse.subframe import sample_wrists


def mock_rig():
    names = ["end" + str(i) for i in range(73)]
    p = np.arange(-1, 72, dtype=int)
    for i, j in enumerate(BODY73):
        names[j] = BODY[i]
        if i:
            p[j] = BODY73[PARENT[i]]
    b = np.zeros((73, 3), dtype=float)
    b[1:9, 1] = 0.082
    for arm, hip, side in [(10, 63, -1), (37, 68, 1)]:
        b[arm - 1] = [0.065 * side, 0.037, 0.0]
        b[arm : arm + 3] = np.array(
            [
                [0.125 * side, 0.0, 0.0],
                [0.258 * side, -0.055, 0.0],
                [0.241 * side, 0.0, 0.12],
            ]
        )
        b[hip] = [0.09 * side, -0.036, 0.0]
        b[hip + 1 : hip + 3, 1] = -0.385
        b[hip + 3] = [0.0, -0.066, 0.128]
        b[hip + 4] = [0.0, 0.0, 0.083]
    return Rig(names, p, b)


def frames():
    rig = mock_rig()
    q = np.broadcast_to(np.eye(3), (4, 73, 3, 3)).copy()
    r = np.tile([0.0, 0.95, 0.0], (4, 1))
    r[:, 2] = np.linspace(0.0, 0.1, 4)
    for j, side in [(10, 1.0), (37, -1.0)]:
        q[:, j] = axis_angle(1, np.array([-0.12, 0.17, -0.13, 0.18]) * side)
    m = np.zeros((4, 4), bool)
    m[:, :2] = True
    g = rig.positions(q, r)[:, BODY73[TIPS]]
    return q, r, rig, m, g


def test_both_wrists_exact_and_keyframes_unchanged():
    q, r, rig, m, g = frames()
    t = np.arange(13) / 4.0
    ref = sample_wrists(q, r, t, rig, np.zeros_like(m), g, floor=False)
    x = sample_wrists(q, r, t, rig, m, g, floor=True)
    tips = BODY73[TIPS[:2]]
    assert np.max(abs(x.local - ref.local)) > 0.001
    np.testing.assert_array_equal(x.local[::4], q)
    np.testing.assert_array_equal(x.root[::4], r)
    assert (
        x.residual.shape == (len(t), 2)
        and x.residual.max() < 1.0e-6
        and x.required.all()
    )
    assert x.minimum_y.min() >= 0.0
    np.testing.assert_allclose(
        to_global(ref.local, rig.parents)[:, tips],
        to_global(x.local, rig.parents)[:, tips],
        atol=1.0e-9,
    )
    a = sample_wrists(q, r, [1.25, 0.5, 1.25], rig, m[:, :2], g[:, :2])
    np.testing.assert_allclose(x.local[[5, 2, 5]], a.local, atol=1.0e-7)


def test_adjacent_binds_are_not_connected():
    q, r, rig, m, g = frames()
    m[:, 1] = False
    p = SimpleNamespace(
        frames=4,
        bindings=[
            {"start": 0, "end": 1, "joint": "Lhand"},
            {"start": 2, "end": 3, "joint": "Lhand"},
        ],
    )
    t = np.arange(7) / 2
    a = sample_wrists(q, r, t, rig, m, g, program=p)
    np.testing.assert_array_equal(
        a.required[:, 0], [True, True, True, False, True, True, True]
    )
    assert not a.required[:, 1].any()
    free = sample_wrists(q, r, [1.5], rig, np.zeros_like(m), np.full_like(g, np.nan))
    np.testing.assert_allclose(a.local[3], free.local[0])
    p.bindings.pop()
    with pytest.raises(ValueError, match="disagreement"):
        sample_wrists(q, r, t, rig, m, g, program=p)


def test_source_target_and_singular_checks():
    q, r, rig, m, g = frames()
    g[1, 0, 0] += 3.0
    with pytest.raises(ValueError, match="Unreachable"):
        sample_wrists(q, r, [1], rig, m, g)
    fail = sample_wrists(q, r, [0.5], rig, m, g, strict=False)
    assert fail.residual.max() > 0.1
    with pytest.raises(ValueError, match="Unreachable"):
        sample_wrists(q, r, [0.5], rig, m, g)
    q[0, 1, 0, 0] = -1.0
    with pytest.raises(ValueError, match="proper"):
        sample_wrists(q, r, [0.5], rig, m, g)


def test_lift_toe_between_valid_keys():
    q, r, rig, m, g = frames()
    m.fill(False)
    t = [0.0, 0.5, 1.0]
    # At maximum down pitch the tip extends farther than either key.
    r[:, 1] = 0.976
    q[:, 65] = axis_angle(0, np.array([0.0, 2.54, 0.0, 2.54]))
    h = sample_wrists(q, r, t, rig, m, g, floor=False)
    assert h.minimum_y[1] < -0.005 and h.minimum_y[[0, 2]].min() > 0.0
    v = sample_wrists(q, r, t, rig, m, g, other_root=r)
    assert v.minimum_y.min() >= -1.0e-6


@pytest.mark.parametrize("time", [[], [4.0], [-0.1], [np.nan], [np.inf], [[0.0]]])
def test_bad_clock(time):
    q, r, rig, m, g = frames()
    with pytest.raises(ValueError):
        sample_wrists(q, r, time, rig, m, g)


def test_shape_and_floor():
    q, r, rig, m, g = frames()
    with pytest.raises(ValueError):
        sample_wrists(q, r, [0.0], rig, m.astype(float), g)
    with pytest.raises(ValueError):
        sample_wrists(q, r, [0.0], rig, m, g, other_root=r[1:])
    with pytest.raises(ValueError):
        sample_wrists(q, r, [0.0], rig, m, g, tolerance=-0.001)
    with pytest.raises(ValueError):
        sample_wrists(q, r, [0.0], rig, m, np.full_like(g, np.nan))
    r[:, 1] = -0.2
    with pytest.raises(ValueError, match="Floor"):
        sample_wrists(q, r, [1.0], rig, np.zeros_like(m), g)
