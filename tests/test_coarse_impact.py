"""Check worlds, clocks, degenerate elbow planes and the limits of the edit."""

from __future__ import annotations

import numpy as np
import pytest
from test_coarse_handheld import series

from motius.coarse.grasp import fit, hand
from motius.coarse.impact import strike
from motius.coarse.kinematics import axis_angle, norm, unit
from motius.coarse.program import Program


@pytest.mark.parametrize("joint", ["Rhand", "Lhand"])
def test_constant_target_independent_of_turns(joint):
    args = series(joint)
    _p, q, r, rig, key, t = args
    original = q.copy()
    w = hand(key)[0]
    x = rig.positions(q, r)
    target = x[t[0] + 3, w] + [0.04, 0.22, 0.4]
    z = strike(*args, target, wrist_slack=0, elbow_slack=0)
    np.testing.assert_array_equal(q, original)
    np.testing.assert_array_equal(z.frames, t[:-1] + 3)
    np.testing.assert_allclose(
        z.intersections, np.tile(target, (len(t) - 1, 1)), atol=1e-7
    )
    result = z.swing
    other = np.r_[0 : w - 2, w + 24 : 73]
    np.testing.assert_array_equal(result.local[:, other], original[:, other])
    np.testing.assert_allclose(
        rig.positions(result.local, r)[:, [w - 1, w]], x[:, [w - 1, w]], atol=1e-7
    )
    np.testing.assert_allclose(norm(result.tip - result.butt), 0.715, atol=1e-7)
    assert result.clearance > 0 and result.contact_error < 1e-4
    u = result.tip[:, 0]
    direction = (-1.0) ** np.arange(len(t))
    for k in (-1, 1):
        assert np.min((u[t] - u[t + k]) * direction) > 0.01145
    assert z.errors.max() < 1e-7 and z.along.min() >= 0.10 and z.along.max() <= 0.61


def test_independent_points_and_moving_world_origin():
    p, q, r, rig, key, t = series()
    r = r.copy()
    r[:, 0] += np.linspace(-0.25, 0.62, len(r))
    w = hand(key)[0]
    x = rig.positions(q, r)
    f = t[:-1] + [2, 3, 3, 4]
    target = x[f, w] + np.array([0.00, 0.22, 0.33])
    z = strike(p, q, r, rig, key, t, target, hits=f)
    np.testing.assert_array_equal(z.frames, f)
    np.testing.assert_allclose(z.intersections, target, atol=1e-7)
    assert z.errors.max() < 1e-7


def test_retract_straight_arm_and_keep_turns():
    args = series()
    _p, q, r, rig, key, t = args
    w = hand(key)[0]
    x = rig.positions(q, r)
    grip = fit(rig, key, 0.015, slant=np.pi / 4)
    edge = grip.offset + axis_angle(0, np.pi / 4)[:, 1] * 0.10
    target = x[t[0] + 3, w] + edge - 0.005 * unit(edge)
    with pytest.raises(ValueError, match="outside"):
        strike(*args, target, wrist_slack=0)
    with pytest.raises(ValueError, match="elbow"):
        strike(*args, target, elbow_slack=0.01)
    z = strike(*args, target)
    xyz = rig.positions(z.swing.local, r)
    np.testing.assert_allclose(xyz[t, w], x[t, w], atol=1e-7)
    assert 0.0049 < z.wrist_change < 0.006
    assert 0.02 < z.elbow_change < 0.06
    assert z.errors.max() < 1e-7


def test_invalid_lock_clock_edge_and_target():
    args = series()
    p, q, r, rig, key, t = args
    target = [0.0, 1.5, 1.0]
    for clock in [t[:-1], t[1:], t, t[:-1] + 2.0, t[:-1] + 7]:
        with pytest.raises(ValueError, match="interior"):
            strike(*args, target, hits=clock)
    for bad in [target[:2], [np.nan, 1, 0], np.ones((len(t), 3))]:
        with pytest.raises(ValueError, match="3D"):
            strike(*args, bad)
    with pytest.raises(ValueError, match="outside"):
        strike(*args, [3.0, 1.5, 1.0])
    for arg in [
        {"wrist_slack": 0.5},
        {"elbow_slack": -0.1},
        {"guard": 0.61},
        {"guard": np.nan},
    ]:
        with pytest.raises(ValueError, match="budget"):
            strike(*args, target, **arg)
    for channel in ("Relbow", "Rpole"):
        locked = Program.independent(p.frames, {**p.tracks, channel: [[0, 0, -1, 0]]})
        with pytest.raises(ValueError, match="pole or elbow"):
            strike(locked, q, r, rig, key, t, target)


def test_long_clock():
    p, q, r, rig, key, t = series(n=403)
    w = hand(key)[0]
    target = rig.positions(q, r)[t[0] + 3, w] + [0.0, 0.22, 0.4]
    z = strike(p, q, r, rig, key, t, target)
    assert len(z.frames) > 60 and z.errors.max() < 1e-6
    assert z.swing.local.shape == q.shape
