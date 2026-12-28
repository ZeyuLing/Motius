"""Regression checks for the joint arm and sword trajectory solve."""

import numpy as np
import pytest
from test_coarse_handheld import series

from motius.coarse import impact
from motius.coarse.continuity import matrix, rotvec
from motius.coarse.grasp import fit, hand
from motius.coarse.handheld import _check_path
from motius.coarse.kinematics import (
    axis_angle,
    norm,
    shortest_arc,
    to_global,
    to_local,
    unit,
)
from motius.coarse.path_bounds import clearance


def test_rotation_derivative_for_small_and_large_angles():
    rng = np.random.default_rng(4507)
    vectors = (
        unit(rng.normal(size=(4, 12, 3)))
        * np.array([0, 1.0e-6, 0.865, 3.141])[:, None, None]
    )
    step = unit(rng.normal(size=vectors.shape))
    slope = np.einsum("...ij,...j->...i", impact._derivative(vectors), step)
    v = matrix(vectors)
    eps = 1.0e-6
    numeric = (rotvec(v @ matrix(eps * step)) - rotvec(v @ matrix(-eps * step))) / (
        2 * eps
    )
    np.testing.assert_allclose(slope, numeric, atol=1.0e-7)


@pytest.mark.parametrize("side", ["Rhand", "Lhand"])
def test_locked_hand_line_with_joint_solve(monkeypatch, side):
    p, q, r, rig, joint, t = series(side)
    i = hand(side)[0]
    before = q.copy()
    target = rig.positions(q, r)[t[0] + 3, i] + [0.04, 0.22, 0.4]

    def stand_in(*_):
        raise ValueError("First attempt rejected")

    monkeypatch.setattr(impact, "_spread", stand_in)
    got = impact.strike(p, q, r, rig, joint, t, target)
    assert got.errors.max() < 1.0e-7
    assert got.wrist_change < 0.035001 and got.elbow_change < 0.060001
    assert got.swing.clearance > 0 and got.swing.contact_error < 1.0e-4
    assert impact._angles(got.swing.local[:, i]).max() <= 82.0
    np.testing.assert_array_equal(before, q)
    fixed = np.r_[0 : i - 2, i + 24 : 73]
    np.testing.assert_array_equal(q[:, fixed], got.swing.local[:, fixed])


def test_infeasible_radius_reports_necessary_motion():
    p, q, r, rig, joint, t = series()
    i = hand(joint)[0]
    grip = fit(rig, joint, 0.015, slant=np.pi / 4)
    near = grip.offset + 0.1 * axis_angle(0, np.pi / 4)[:, 1]
    f = (t[1:] + t[:-1]) // 2
    target = rig.positions(q, r)[f, i] + 0.3 * unit(near)
    target[-1] = rig.positions(q, r)[f[-1], i] + near - 0.042 * unit(near)
    with pytest.raises(ValueError, match=rf"stroke {len(f)}.*42\.000 mm"):
        impact.strike(p, q, r, rig, joint, t, target)


def _arc(side):
    roll = np.pi
    _, loc, r, rig, _, _ = series(side)
    w = hand(side)[0]
    q = loc[:2].copy()
    r = r[:2].copy()
    grip = fit(rig, side, 0.015, slant=np.pi / 4)
    axis = axis_angle(0, np.pi / 4)[:, 1]
    blade = grip.offset + 0.61 * axis
    x = to_global(q, rig.parents)
    down = shortest_arc(blade, np.array([0.0, -1.0, 0.0]))
    x[:, w] = (
        axis_angle(0, np.array([-0.375, 0.625]) * 1.2) @ axis_angle(1, roll) @ down
    )
    q = to_local(x, rig.parents)
    q[:, w + 1 : w + 24] = grip.rotations
    r[:, 1] += norm(blade) + 0.021 - 0.002 - rig.positions(q, r)[:, w, 1]
    return q, r, rig, w, axis, grip, 0.61, 0.105, 0.021


@pytest.mark.parametrize("side", ["Rhand", "Lhand"])
def test_contact_only_between_quarter_frame_checks(side):
    args = _arc(side)
    # At t=3/8 the blade points down. The quarter-frame samples on
    # either side are more than 5 mm clear while the actual tip dips 2 mm.
    assert _check_path(*args).clearance > 0.005
    with pytest.raises(ValueError, match="interpolated"):
        clearance(*args)
    args[1][:, 1] += 0.005
    safe = clearance(*args)
    assert 0.0 < safe.lower <= safe.sampled
    assert abs(safe.sampled - 0.003) < 1.0e-6 and safe.depth >= 3


def test_rotation_arc_does_not_skip_a_chunk_boundary():
    _, _, rig, w, axis, grip, forward, tail, envelope = _arc("Rhand")
    q, r, *_ = _arc("Rhand")
    cut = np.r_[np.zeros(65, int), np.ones(4, int)]
    with pytest.raises(ValueError, match="interpolated"):
        clearance(q[cut], r[cut], rig, w, axis, grip, forward, tail, envelope)
