"""Neck clearance on the Vicon73 tree, including frozen and impossible cases."""

import numpy as np
import pytest
from test_coarse_motion import synthetic

from motius.coarse.continuity import rotvec
from motius.coarse.kinematics import norm, to_global, tr
from motius.coarse.shaft_clearance import avoid, gaps


def hazard(penetration):
    rig, pose, root, _ = synthetic(61)
    xyz = rig.positions(pose, root)
    # Sweep the handle past the forward side of the head. The middle of
    # the shaft, not the spherical end, is closest to the head capsule.
    line = (xyz[:, 7] + xyz[:, 8]) / 2
    line[:, 2] += (
        0.081 + 0.017 - penetration + 0.0005 * (np.arange(len(root)) - 30) ** 2
    )
    offset = np.array([0.35, 0, 0])
    return rig, pose, root, (line - offset, line + offset, 0.017, 0.036)


@pytest.mark.parametrize("depth", [0.0002, 0.0032, 0.009])
def test_neck_swing_preserves_gaze_grasp_and_contacts(depth):
    rig, q, root, tool = hazard(depth)
    initial = q.copy()
    x = rig.positions(q, root)
    assert abs(gaps(x, tool).min() + depth) < 1.0e-6
    z, count = avoid(rig, q, root, tool)
    assert count == 0
    after = rig.positions(z, root)
    assert gaps(after, tool).min() >= 0
    np.testing.assert_array_equal(q, initial)
    keep = [i for i in range(73) if i not in (5, 7)]
    np.testing.assert_array_equal(z[:, keep], initial[:, keep])
    keep = [i for i in range(73) if i not in (6, 7, 8)]
    np.testing.assert_array_equal(after[:, keep], x[:, keep])
    np.testing.assert_array_equal(z[:10], q[:10])
    np.testing.assert_array_equal(z[-10:], q[-10:])
    gaze = to_global(z, rig.parents)[:, 7]
    np.testing.assert_allclose(gaze, to_global(q, rig.parents)[:, 7], atol=1.0e-6)
    swing = rotvec(tr(q[:, 5]) @ z[:, 5])
    assert norm(swing).max() <= np.deg2rad(8)
    assert norm(np.diff(swing, axis=0)).max() < np.deg2rad(1.3)


@pytest.mark.parametrize(
    ("depth", "free"), [(0.003, False), (0.06, True), (-0.011, True)]
)
def test_unreachable_frozen_and_clear(depth, free):
    rig, q, root, tool = hazard(depth)
    z, count = avoid(rig, q, root, tool, neck=free)
    np.testing.assert_array_equal(z, q)
    assert (count > 0) == (depth > 0)
