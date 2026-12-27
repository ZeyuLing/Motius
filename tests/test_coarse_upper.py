"""Exact arm retraction, incompatible cues and upper layer editing."""

import numpy as np
import pytest
from test_coarse_motion import synthetic

from motius.coarse.edit import resize
from motius.coarse.kinematics import (
    BODY73,
    axis_angle,
    heading,
    norm,
    to_global,
    vec,
)
from motius.coarse.program import observed, positions
from motius.coarse.upper import free_upper, lock_lower, place_arms


def controls(n):
    rig, local, root, _ = synthetic(max(8, n))
    x = local[:n].astype("d")
    r = root[:n].astype("d")
    c = observed(to_global(x[:, BODY73]), r, rig.body).astype("d")
    return rig, x, r, c


@pytest.mark.parametrize("n", [1, 2, 5, 61])
def test_upper_length_and_hand_orientation(n):
    rig, x, r, c = controls(n)
    out = place_arms(x, r, c, rig)
    np.testing.assert_array_equal(out.local, x)
    u = np.linspace(0, 2 * np.pi, n)
    c[:, 9:15] += np.array([-0.02, 0.025, 0.01, 0.02, 0.025, 0.01])
    c[:, 21] += 0.04 * np.cos(u)
    c[:, 23] += 0.01
    z = place_arms(x, r, c, rig)
    assert z.wrist_error.max() < 2e-6 and np.max(z.outside) < 1e-6
    assert z.elbow_error.max() > 1e-3
    lock = np.r_[0:9, 13:36, 40:73]
    np.testing.assert_array_equal(z.local[:, lock], x[:, lock])
    g = to_global(z.local, rig.parents)
    np.testing.assert_allclose(
        g[:, [39, 12]], to_global(x, rig.parents)[:, [39, 12]], atol=2e-6
    )
    np.testing.assert_allclose(np.linalg.det(z.local), 1, atol=2e-6)
    xyz = rig.positions(z.local, r)
    np.testing.assert_allclose(xyz[:, [39, 12]], positions(c)[:, :2], atol=2e-6)
    distance = norm(xyz[:, 1:] - xyz[:, rig.parents[1:]])
    np.testing.assert_allclose(
        distance, np.broadcast_to(norm(rig.offsets[1:]), distance.shape), atol=1e-6
    )


def test_live_edit_keeps_legs_and_preserves_upper_orientation():
    rig, x, r, c = controls(21)
    u = x.copy()
    u[:, 0] = heading(0.12) @ x[:, 0]
    u[:, 3] = axis_angle(0, 0.06) @ x[:, 3]
    y = lock_lower(x, u)
    kept = np.r_[0, 63:73]
    np.testing.assert_array_equal(y[:, kept], x[:, kept])
    np.testing.assert_allclose(
        to_global(y, rig.parents)[:, 1:63],
        to_global(u, rig.parents)[:, 1:63],
        atol=2e-6,
    )
    c = observed(to_global(y[:, BODY73]), r, rig.body).astype("d")
    c[:, 9] *= 0.96
    c[:, :3] += 0.03
    v = free_upper(x, u, r, c, rig)
    np.testing.assert_array_equal(v.local[:, kept], x[:, kept])
    np.testing.assert_allclose(
        to_global(v.local, rig.parents)[:, 1:9],
        to_global(y, rig.parents)[:, 1:9],
        atol=2e-6,
    )
    longer = resize(rig, arm=1.2)
    path = longer.positions(v.local, r)[:, [39, 12]]
    canonical = rig.positions(v.local, r)[:, [39, 12]]
    assert norm(path - canonical).mean() > 0.012
    assert v.collar_deg.shape == (len(r), 2)


def test_world_miss_is_reported_and_invalid_inputs_fail():
    rig, x, r, c = controls(19)
    c[9, 9] = 2.0
    z = place_arms(x, r, c, rig, strict=False)
    assert z.outside[9, 0] > 0.5
    assert np.max(np.abs(z.wrist_error - z.outside)) < 3e-6
    with pytest.raises(ValueError, match="frame 9"):
        place_arms(x, r, c, rig)
    c[:, 21:24] = 0
    with pytest.raises(ValueError, match="both elbow"):
        place_arms(x, r, c, rig)
    with pytest.raises(ValueError, match="timeline"):
        place_arms(x[:-1], r, c, rig)
    with pytest.raises(ValueError, match="Vicon73"):
        lock_lower(x, x[:-1])
    with pytest.raises(ValueError, match="timeline"):
        place_arms(x, r * np.nan, c, rig)


def test_rigid_frame_equivariance_for_reconciled_arms():
    rig, x, r, c = controls(21)
    c[:, 21:27] += 0.01
    a = place_arms(x, r, c, rig)
    m = heading(0.6)
    off = np.array([0.4, 0.05, -0.7])
    u = x.copy()
    u[:, 0] = m @ x[:, 0]
    transformed = vec(m, r) + off
    v = c.copy()
    v[:, :3] = vec(m, c[:, :3]) + off
    v[:, 3] += 0.6
    b = place_arms(u, transformed, v, rig)
    np.testing.assert_allclose(a.local[:, 1:], b.local[:, 1:], atol=5e-6)
