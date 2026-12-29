"""Support editing, subframe geometry and failure behaviour on synthetic takes."""

from dataclasses import replace

import numpy as np
import pytest
from motius.coarse import ledge
from motius.coarse._ledge_rows import derivative, mid, point, restore
from motius.coarse.continuity import matrix, orthogonalize
from motius.coarse.kinematics import heading, to_global, to_local, vec
from test_coarse_motion import synthetic


def data():
    rig, q, r, _ = synthetic(9)
    q = orthogonalize(q.astype("d"))
    r = r.astype("d")
    m = np.zeros((len(q), 4), bool)
    m[2:6, 0] = True
    m[3:7, 1] = True
    m[1:5, 2] = True
    m[5:, 3] = True
    p = ledge.Platform(np.array([0.0, 0.25, 4.5]), np.eye(3), -0.2, 0.3, 2.0, 0.25)
    return rig, q, r, p, m


def test_platform_frame():
    p = data()[3]
    R = heading(0.64)
    origin = np.array([0.5, 0.61, -0.3])
    c, w, h = replace(p, rotation=R, origin=origin).box()
    np.testing.assert_allclose(h, [1.0, 0.125, 0.25])
    np.testing.assert_allclose(w, R)
    np.testing.assert_allclose(c, origin + R @ np.array([0.0, -0.125, 0.05]))


@pytest.mark.parametrize(
    "args",
    [
        {"width": 0.0},
        {"far": -0.4},
        {"height": float("nan")},
        {"rotation": np.diag([1.0, 1.0, -1.0])},
        {"rotation": np.diag([1.0, -1.0, -1.0])},
        {"origin": np.zeros(2)},
    ],
)
def test_bad_platform(args):
    with pytest.raises(ValueError):
        replace(data()[3], **args).box()


@pytest.mark.parametrize(
    "args",
    [
        {"iterations": False},
        {"release": 0.0},
        {"iterations": 0},
        {"head_weight": -1.0},
        {"radius": np.full(73, -0.1)},
        {"head_path": np.zeros((9, 2))},
        {"offsets": np.full((4, 3), np.nan)},
    ],
)
def test_options(args):
    with pytest.raises((ValueError, TypeError)):
        ledge.polish(*data(), **args)


def test_malformed_tracks():
    rig, q, r, p, m = data()
    for a, b, c in [
        (q, r, m[:, :2]),
        (q, r, m.astype(int)),
        (q, np.full_like(r, np.inf), m),
        (q[:3], r[:3], m[:3]),
        (q * 2, r, m),
        (q, r[:5], m),
    ]:
        with pytest.raises(ValueError):
            ledge.polish(rig, a, b, p, c)
    with pytest.raises(ValueError):
        ledge.polish(rig, q, r, p, m, reference=(q[:5], r[:5]))


@pytest.mark.parametrize("joint", [39, 12, 72, 4])
def test_midpoint_jacobian(joint):
    rig, q, r, *_ = data()
    rng = np.random.default_rng(24212)
    q = matrix(rng.normal(size=q.shape[:-1]) * 0.087) @ q
    world = to_global(q, rig.parents)
    angular = rng.normal(size=(*q.shape[:-1], 2))
    root = rng.normal(size=(*r.shape, 2))
    J = np.zeros_like(angular)
    J[:, 0] = root
    idx = np.arange(1, 7, 2)
    off = np.array([-0.025, 0.005, 0.095])
    u = mid(q, r, rig)
    x, A, B = derivative(joint, off, rig, u, idx, world, J, angular)

    def evaluate(inc, side, col):
        values = world.copy()
        position = r.copy()
        t = idx + side
        values[t] = matrix(inc * angular[t, ..., col]) @ world[t]
        position[t] += inc * root[t, ..., col]
        P, Q, *_ = point(to_local(values, rig.parents), position, rig, 0.5)
        return P[idx, joint] + vec(Q[idx, joint], off)

    eps = 2.0e-6
    np.testing.assert_allclose(x, evaluate(0.0, 0, 0), atol=1.0e-10, rtol=0.0)
    for side, expected in enumerate([A, B]):
        for col in range(2):
            slope = (evaluate(eps, side, col) - evaluate(-eps, side, col)) / (2.0 * eps)
            np.testing.assert_allclose(
                slope, expected[..., col], rtol=1.0e-7, atol=5.0e-9
            )


@pytest.mark.parametrize("release", [True, False])
def test_support_edits(release):
    rig, q, r, p, m = data()
    offsets = np.array(
        [[-0.025, 0.0, 0.095], [0.025, 0.0, 0.095], [0.0, 0.0, 0.02], [0.0, 0.0, 0.02]]
    )
    original = (q.copy(), r.copy())
    result = ledge.polish(
        rig,
        q,
        r,
        p,
        m,
        reference=original,
        guide=original,
        head_path=rig.positions(q, r)[:, 7],
        release=release,
        iterations=3,
        offsets=offsets,
    )
    for a, b in zip(original, (q, r), strict=True):
        np.testing.assert_array_equal(a, b)
    finger = np.r_[13:36, 40:63]
    np.testing.assert_array_equal(result.local[:, finger], q[:, finger])
    joint = [39, 12, 70, 65]
    np.testing.assert_allclose(
        rig.positions(result.local, result.root)[:, joint][m],
        rig.positions(q, r)[:, joint][m],
        rtol=0.0,
        atol=1.0e-7,
    )
    np.testing.assert_allclose(
        to_global(result.local, rig.parents)[:, joint][m],
        to_global(q, rig.parents)[:, joint][m],
        rtol=0.0,
        atol=1.0e-7,
    )
    assert result.angle < 1.0e-7
    d = result.drift
    assert d.knots.max() < 1.0e-7
    np.testing.assert_array_equal(d.intervals, (m[1:] & m[:-1]).sum(0))
    assert (d.upper >= d.observed).all() and (d.observed >= d.knots).all()
    assert result.platform.clear and np.max(np.abs(result.local - q)) > 1.0e-6


def test_overlapping_box():
    rig, q, r, p, m = data()
    m[:] = False
    r[:, 1] -= 1.5
    p = replace(p, origin=np.array([0.0, 0.0, 0.0]), near=-1.0, far=3.0, height=2.0)
    result = ledge.polish(rig, q, r, p, m, iterations=1)
    assert not result.clear and result.floor.penetrates and result.platform.penetrates
    np.testing.assert_array_equal(result.drift.upper, np.zeros(4))


def test_reject_unreachable_or_singular():
    q = np.broadcast_to(np.eye(3), (1, 4, 3, 3)).copy()
    x = np.zeros((1, 4, 3))
    x[0, :, 0] = [0.0, 1.0, 2.0, 3.0]
    for val in [2.5, 3.2]:
        z = x.copy()
        z[0, 3, 0] = val
        with pytest.raises(ValueError):
            restore(z, x, q, np.ones(1, bool))
