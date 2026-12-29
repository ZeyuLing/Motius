"""Inter-frame collisions, rotating props and off-axis marker certification."""

import numpy as np
import pytest
from motius.coarse.kinematics import axis_angle, vec
from motius.coarse.swept import Motion, close_pairs, pairs, radii
from test_coarse_motion import synthetic


def make():
    rig, _, _, _ = synthetic()
    rig.offsets.fill(0.0)
    q = np.broadcast_to(np.eye(3), (2, 73, 3, 3)).copy()
    q[:, 11] = axis_angle(1, np.deg2rad([-60.0, 60.0]))
    return rig, q, np.zeros((2, 3))


def test_proxy_definition():
    query = pairs()
    assert query.shape == (1563, 2)
    assert len({tuple(sorted(row)) for row in query}) == len(query)
    assert query.min() > 0 and query.max() < 73
    assert (radii() > 0.0).all()
    rig, _, _ = make()
    assert all(not {a, rig.parents[a]} & {b, rig.parents[b]} for a, b in query)


def test_arms_cross_between_samples():
    rig, q, root = make()
    rig.offsets[12] = [0.0, 0.0, 1.0]
    rig.offsets[38] = [0.0, 0.0, 0.8]
    rig.offsets[39] = [0.03, 0.0, 0.0]
    motion = Motion(rig, q, root)
    query = [[12, 39]]
    t, *_ = close_pairs(motion.points, rig, query=query)
    assert len(t) == 0
    coarse = motion.self_clearance(query=query, depth=0)
    assert not coarse.clear and not coarse.penetrates
    continuous = motion.self_clearance(query=query)
    assert continuous.penetrates and continuous.witness == (0.5, 12, 39)
    assert continuous.lower <= continuous.observed < -0.04
    rig.offsets[38] += [0.0, 0.16, 0.0]
    clear = Motion(rig, q, root).self_clearance(query=query)
    assert clear.clear and not clear.penetrates
    assert clear.lower < 0.15 and clear.evaluations > 2


def test_signed_tapered_distance_matches_minimum():
    rig, q, root = make()
    rig.offsets[12] = [0.6, 0.0, 0.0]
    rig.offsets[38] = [0.3, 0.21, 0.3]
    rig.offsets[39] = [0.0, 0.0, -0.6]
    q[:] = np.eye(3)
    x = rig.positions(q, root)
    size = np.zeros(73)
    size[[11, 12, 38, 39]] = [0.035, 0.083, 0.047, 0.092]
    query = [[12, 39]]
    _, i, j, d, n, u, v = close_pairs(x, rig, 0.24, query=query, radius=size)
    assert len(i) == len(j) == 2 and (u > 0.5).all() and (v > 0.5).all()
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0)
    a, b = np.meshgrid(np.linspace(0.0, 1.0, 401), np.linspace(0.0, 1.0, 401))
    dist = np.sqrt((0.6 * a - 0.3) ** 2 + (0.3 - 0.6 * b) ** 2 + 0.21**2) - (
        0.082 + 0.048 * a + 0.045 * b
    )
    np.testing.assert_allclose(d, dist.min(), atol=4.0e-6)
    report = Motion(rig, q, root).self_clearance(
        query=query, radius=size, tolerance=0.10, depth=1
    )
    assert not report.clear and not report.penetrates
    assert report.lower <= d.min() + 1.0e-8
    assert (
        Motion(rig, q, root)
        .self_clearance(query=query, radius=size, tolerance=0.06)
        .clear
    )


def test_rotation_crosses_floor_and_offsets_move():
    rig, q, root = make()
    root[:, 1] = 0.85
    rig.offsets[12] = [0.0, -1.0, 0.0]
    q[:, 11] = axis_angle(0, np.deg2rad([-60.0, 60.0]))
    x = Motion(rig, q, root)
    assert x.points[..., 1].min() > 0.3
    report = x.floor()
    assert report.penetrates and report.witness == (0.5, 12)
    np.testing.assert_allclose(report.observed, -0.15, atol=1.0e-6)
    active = np.array([[True, True], [True, False]])
    offset = np.array([[0.03, -0.20, 0.0], [0.0, 0.0, 0.0]])
    goals = x.points[:, [11, 12]].copy()
    goals[:, 0] += vec(q[:, 11], offset[0])
    goals[1, 1] += 90.0
    drift = x.markers([11, 12], active, goals, offset=offset, subdivisions=8)
    np.testing.assert_array_equal(drift.intervals, [1, 0])
    np.testing.assert_allclose(drift.knots, 0.0, atol=1.0e-7)
    np.testing.assert_allclose(drift.observed, [0.1, 0.0], atol=1.0e-7)
    assert 0.0999999 <= drift.upper[0] <= 0.102
    assert drift.upper[1] < 1.0e-7


def test_rotating_box_tips_and_translation():
    rig, q, root = make()
    motion = Motion(rig, q, root)
    R = axis_angle(1, np.deg2rad([-60.0, 60.0]))
    half = [0.93, 0.11, 0.12]
    for pose in R:
        assert motion.box([0.8, 0.0, 0.0], pose, half).clear
    spin = motion.box([0.8, 0.0, 0.0], R, half)
    assert spin.penetrates and spin.witness[0] == 0.5
    assert motion.box([1.4, 0.0, 0.0], R, half).clear
    cross = motion.box(
        [[-0.6, 0.0, 0.0], [0.6, 0.0, 0.0]], np.eye(3), [0.03, 0.07, 0.08]
    )
    assert cross.penetrates and cross.observed < -0.1
    assert motion.box(
        [[-0.6, 0.42, 0.0], [0.6, 0.42, 0.0]], np.eye(3), [0.03, 0.07, 0.08]
    ).clear


def test_tapered_edge_intersects_small_box_in_its_interior():
    rig, q, root = make()
    rig.offsets[12] = [0.0, 0.0, 1.0]
    q[:] = np.eye(3)
    motion = Motion(rig, q, root)
    c = motion.box([0.0, 0.0, 0.55], np.eye(3), [0.02, 0.03, 0.04])
    assert c.penetrates and c.witness[1] == 12 and c.observed < -0.04
    assert motion.box([0.3, 0.0, 0.55], np.eye(3), [0.02, 0.03, 0.04]).clear


def test_chunk_boundary_and_root_motion():
    rig, q, _ = make()
    pos = np.zeros((139, 3))
    pos[:64, 0] = -1.0
    pos[64:, 0] = 1.0
    local = np.repeat(q[:1], len(pos), axis=0)
    motion = Motion(rig, local, pos)
    report = motion.box([0.0, 0.0, 0.0], np.eye(3), [0.02, 0.17, 0.21])
    assert report.penetrates and report.witness[0] == 63.5
    assert motion.floor(-0.1).clear


@pytest.mark.parametrize("bad", [(), [[0, 2]], [[12, 12]], [[16, 74]], [[1.5, 14]]])
def test_malformed_pair_lists(bad):
    with pytest.raises(ValueError):
        Motion(*make()).self_clearance(query=bad)


def test_motion_checks():
    rig, q, root = make()
    with pytest.raises(ValueError):
        Motion(rig, q[:1], root[:1])
    with pytest.raises(ValueError):
        Motion(rig, q * 1.5, root)
    with pytest.raises(ValueError):
        Motion(rig, q, root + np.nan)
    a = Motion(rig, q, root)
    with pytest.raises(ValueError):
        a.box([1.0, 2.0, 3.0], np.eye(3), [1.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        a.markers([12], [[1], [0]], np.zeros((2, 1, 3)))
    with pytest.raises(ValueError):
        a.self_clearance(radius=-radii())
    with pytest.raises(ValueError):
        a.floor(tolerance=-0.01)
