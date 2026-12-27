"""Numerical stability for articulated contact and stance detection."""

from types import SimpleNamespace

import numpy as np

from motius.coarse.continuity import matrix, orthogonalize, rotvec
from motius.coarse.kinematics import BODY73, axis_angle, norm, tr
from motius.coarse.project import planted
from motius.coarse.sole import settle


def test_promoted_stance_at_height_and_speed_boundaries():
    x = np.zeros((45, 4, 3), np.float32)
    x[:, 2:, 1] = 0.115
    x[:3, 2, 0] = np.arange(3) * 0.0015
    x[3:, 2, 1] = 0.1151
    gf, sf = planted(x)
    gd, sd = planted(x.astype(np.float64))
    np.testing.assert_array_equal(sf, sd)
    np.testing.assert_array_equal(gf, gd)
    assert sf[:, 3].all() and sf[:3, 2].all() and not sf[3:, 2].any()
    assert not sf[:, :2].any()


def test_repeated_frame_changes_use_rotations():
    a = matrix(np.array([[0.21, -0.07, 0.5], [0.4, -0.1, 0.03]])).astype(np.float32)
    a[0, 1] *= 1.000001
    b = orthogonalize(a)
    r = b.copy()
    for _ in range(40):
        r = b @ (tr(b) @ r)
    np.testing.assert_allclose(r, b, atol=1.0e-12, rtol=0)
    np.testing.assert_allclose(np.linalg.det(b), 1, atol=1.0e-12, rtol=0)


def test_sole_loses_impulse_but_not_locked_or_authored_rotations():
    n = 39
    offsets = np.zeros((73, 3))
    offsets[[66, 71], 2] = 0.12
    offsets[[67, 72], 2] = 0.08
    rig = SimpleNamespace(offsets=offsets, body=offsets[BODY73])
    base = np.tile(np.eye(3), (n, 73, 1, 1))
    projected = base.copy()
    projected[19, [65, 70]] = axis_angle(1, np.array([0.77]))
    goal = np.zeros((n, 63))
    root = np.zeros((n, 3))
    root[:, 1] = 0.08
    support = np.ones((n, 4), bool)
    locked = np.zeros_like(support)
    locked[19, 2] = True
    free = projected.copy()
    settle(free, base, root, rig, goal, locked, support)
    np.testing.assert_array_equal(free[:, 70:72], projected[:, 70:72])
    other = np.setdiff1d(np.arange(73), [65, 66])
    np.testing.assert_array_equal(free[:, other], projected[:, other])
    assert norm(rotvec(free[1:, 65] @ tr(free[:-1, 65]))).max() < 0.30
    np.testing.assert_allclose(np.linalg.det(free), 1.0, atol=1.0e-9)
    # Authored ankle frames have priority even outside locked spans.
    goal[:, 57] = 1.0
    authored = projected.copy()
    settle(authored, base, root, rig, goal, locked, support)
    np.testing.assert_array_equal(authored, projected)


def test_rotation_precision_follows_computation():
    from motius.coarse.kinematics import quat_matrix, shortest_arc

    p = np.array([[1.0, 2.0, 3.0]])
    q = np.array([[0.43, -0.98, 0.22]])
    r = shortest_arc(p, q)
    assert r.dtype == np.float64
    np.testing.assert_allclose((r @ tr(r))[0], np.eye(3), atol=1.0e-14, rtol=0)
    assert quat_matrix(np.array([[1, 0, 0, 0]], np.float16)).dtype == np.float32
