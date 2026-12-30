"""Trunk reconciliation must preserve a written spin in any Euler chart."""

import numpy as np
import pytest

from motius.coarse.adapt import reconcile_trunk
from motius.coarse.kinematics import trunk
from motius.coarse.program import Program


def pose(pitch, hip=0.0, lean=0.0, curl=0.0, twist=0.0, yaw=0.0, stride=1):
    n = len(pitch)
    table = np.zeros((n, 21), np.float32)
    table[:, 1] = 0.94
    for i, v in enumerate((yaw, pitch, twist, hip, lean, curl), 3):
        table[:, i] = np.deg2rad(v)
    return Program(1 + (n - 1) * stride, np.arange(n) * stride, table)


def agreement(p):
    x = p.render_tracks(np.arange(p.frames))
    pelvis = trunk(x[:, 3], x[:, 6], x[:, 8])
    chest = trunk(x[:, 3] + x[:, 5], x[:, 4], x[:, 7])
    return np.sum(pelvis[:, :, 2] * chest[:, :, 2], axis=1)


@pytest.mark.parametrize("shift", [-720.0, -360.0, 360.0, 720.0])
def test_equivalent_pitch_chart_preserves_both_turns(shift):
    u = np.linspace(0, 1, 137)
    hip = u * 695.0 - 300.0
    p = pose(
        hip + shift + 25 * np.sin(8 * u),
        hip,
        18 * np.cos(8 * u),
        -12 * np.cos(8 * u),
        15 * np.cos(8 * u),
        38 + 440 * u,
    )
    original = p.execute()
    assert np.min(agreement(p)) > 0
    got = reconcile_trunk(p)
    assert got is p
    np.testing.assert_array_equal(got.execute(), original)


@pytest.mark.parametrize("axis", [4, 7])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_sparse_turn_includes_interior_and_preserves_endpoints(axis, sign):
    p = pose([0.0, 0.0], stride=41)
    p.values[-1, axis] = np.deg2rad(sign * 360.0)
    q = reconcile_trunk(p)
    assert agreement(p).min() < -0.99
    assert agreement(q).min() > 0.999
    np.testing.assert_allclose(
        q.values[:, axis + 2 if axis == 4 else 8], p.values[:, axis], atol=1.0e-5
    )
    assert p.values[-1, 6] == 0 and p.values[-1, 8] == 0


def test_animated_pelvis_keeps_brief_fold():
    u = np.linspace(0.0, np.pi, 39)
    hip = 260.0 * u / np.pi
    p = pose(hip + 108.0 * np.sin(u) ** 12, hip, stride=2)
    assert -0.5 < agreement(p).min() < 0.0
    assert reconcile_trunk(p) is p


def test_missing_pelvis_channel_preserves_soft_correction():
    p = pose([0.0, 55.0, 108.0, 108.0, 52.0, 0.0], stride=9)
    q = reconcile_trunk(p)
    assert agreement(q).min() > agreement(p).min() + 0.5
    np.testing.assert_array_equal(p.values[:, :6], q.values[:, :6])
    np.testing.assert_array_equal(p.execute()[:, :6], q.execute()[:, :6])
    assert agreement(q).min() >= np.cos(np.radians(65.0)) - 1.0e-6
    np.testing.assert_array_equal(q.times, p.times)
    assert np.all(p.values[:, 6] == 0.0)


def test_animated_hip_with_genuine_missing_winding():
    p = pose([0.0, 100.0, 190.0, 280.0, 360.0], [0.0, 10.0, 0.0, -10.0, 0.0], stride=10)
    q = reconcile_trunk(p)
    assert agreement(p).min() < -0.95
    assert agreement(q).min() >= np.cos(np.radians(65.0)) - 1.0e-6
    np.testing.assert_array_equal(q.execute()[:, 4], p.execute()[:, 4])
    np.testing.assert_allclose(q.values[-1, 6], np.pi * 2, atol=1.0e-5)


def test_does_not_fix_a_twist_by_worsening_the_true_axis_error():
    p = pose([65.0, 75.0, 90.0], [-65.0, -75.0, -90.0], twist=180.0)
    assert agreement(p).min() > 0.999
    assert reconcile_trunk(p) is p
