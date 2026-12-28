"""Band factorization and acceptance tests on poses with deliberate reach errors."""

import itertools

import numpy as np
import pytest
from scipy.linalg import block_diag
from test_coarse_recover import example

from motius.coarse import trajectory as motion
from motius.coarse.continuity import matrix, rotvec
from motius.coarse.kinematics import BODY73, EXTRA73, TIPS, norm, to_global, tr
from motius.coarse.reach import _left


@pytest.mark.parametrize(("n", "k"), [(6, 6), (12, 27)])
def test_jerk_equations(n, k):
    rng = np.random.default_rng(47)
    b = motion._Bands(n, k)
    eq = np.eye(n * k)
    rhs = np.zeros(n * k)
    for r in range(4):
        d = rng.normal(size=(n - r, 9))
        j = rng.normal(size=(n, 9, k))
        w = rng.uniform(0.3, 2, size=(n - r, 1, 9))
        b.add(j, d, r, w)
        g = np.kron(np.diff(np.eye(n), r, axis=0), np.eye(9)) @ block_diag(*j)
        eq += (g.T * w.ravel()) @ g
        rhs -= g.T @ (w.ravel() * d.ravel())
    z = b.solve().ravel()
    np.testing.assert_allclose(eq @ z, rhs, atol=2.0e-10, rtol=1.0e-10)
    # Force one active inequality and leave a second one inactive.
    a = rng.normal(size=(n, k))
    a /= np.linalg.norm(a)
    step = np.linalg.solve(eq, a.ravel())
    bound = z @ a.ravel() - 0.1
    expected = z - step * (0.1 / (step @ a.ravel()))
    actual = b.solve([(a, bound), (-a, 1 - bound)]).ravel()
    np.testing.assert_allclose(actual, expected, atol=4.0e-6, rtol=1.0e-5)


def test_world_left_jacobian():
    rng = np.random.default_rng(73)
    q = rng.normal(size=(11, 3)) * 0.17
    q[0] = 0
    v = rng.normal(size=q.shape)
    d = rotvec(matrix(q + v * 1.0e-6) @ tr(matrix(q))) / 1.0e-6
    np.testing.assert_allclose(d, (_left(q) @ v[..., None])[..., 0], atol=5.0e-7)


@pytest.mark.parametrize("side", [0, 1, 2, 3])
def test_free_swing_keeps_locked_parts(side):
    rig, out = example(side)
    q, r = out.local.copy(), out.root.copy()
    p = rig.positions(q, r)
    err = out.residual.copy()
    hard = out.required | out.support
    motion.reduce_excursions(out, rig, p[:, 7])
    z = rig.positions(out.local, r)
    np.testing.assert_array_equal(out.root, r)
    np.testing.assert_array_equal(q[:, EXTRA73], out.local[:, EXTRA73])
    np.testing.assert_allclose(
        out.residual, norm(z[:, BODY73[TIPS]] - out.goals), atol=1.0e-7
    )
    np.testing.assert_allclose(
        p[:, BODY73[TIPS]][hard], z[:, BODY73[TIPS]][hard], atol=2.0e-7
    )
    assert np.all(out.residual.max(0) <= err.max(0) + 1.0e-7)
    assert norm(z[:, 7] - p[:, 7]).max() <= 0.060001
    assert (np.minimum(0.001, p[..., 1]) - z[..., 1]).max() < 1.0e-7
    a, b = [to_global(u[:, BODY73]) for u in (q, out.local)]
    keep = [0, 4, 5, 6, 7, *TIPS]
    np.testing.assert_allclose(a[:, keep], b[:, keep], atol=2.0e-7)
    assert out.residual.max() < err.max() - 0.001


def test_block_boundary_avoids_a_peak_and_always_advances():
    n = 4 * motion._BLOCK + 1
    error = np.zeros(n)
    error[183:202] = 0.070
    spans = list(motion._intervals(error, error > 0.02))
    assert any(a <= 183 and b >= 202 for a, b in spans)
    for n in (6, 192, 193, 201, 383, 384, 385, 1299):
        error = np.full(n, 0.08)
        error[125:142] = 0.05
        spans = list(motion._intervals(error, np.ones(n, bool)))
        assert spans[0][0] == 0 and spans[-1][1] == n
        if n > 192:
            assert 125 < spans[0][1] < 142
        for a, b in spans:
            assert 0 < b - a <= motion._BLOCK
            assert b == n or b - a >= motion._BLOCK // 2
        assert all(x[1] == y[0] for x, y in itertools.pairwise(spans))


@pytest.mark.parametrize(
    ("side", "n", "dtype"), [(0, 400, np.float64), (1, 193, np.float32)]
)
def test_long_wrist_with_opposite_hand_locked(side, n, dtype):
    from motius.coarse.project import Result

    rig, original = example(side)
    mid = min(192, n - 33)
    i = np.clip(np.arange(n) - mid + 32, 0, 64)
    q = original.local[i].astype(np.float32)
    r = original.root[i].astype(dtype)
    y = original.goals[i].astype(dtype)
    hard = original.required[i]
    hard[:, 1 - side] = True
    support = original.support[i]
    support[:, 2] = True
    p = rig.positions(q, r)
    err = norm(p[:, BODY73[TIPS]] - y)
    out = Result(r.copy(), q.copy(), y, hard, support, err.copy())
    motion.reduce_excursions(out, rig, p[:, 7])
    z = rig.positions(out.local, r)
    assert out.residual.max() < err.max() - 0.005
    np.testing.assert_array_equal(out.local[:, EXTRA73], q[:, EXTRA73])
    np.testing.assert_array_equal(out.root, r)
    np.testing.assert_array_equal(
        out.local[np.abs(np.arange(n) - mid) > 40], q[np.abs(np.arange(n) - mid) > 40]
    )
    np.testing.assert_allclose(out.residual, norm(z[:, BODY73[TIPS]] - y), atol=1.0e-7)
    locked = hard | support
    old = rig.positions(q.astype(dtype), r)[:, BODY73[TIPS]]
    new = rig.positions(out.local.astype(dtype), r)[:, BODY73[TIPS]]
    assert norm(old - new)[locked].max() <= 2.0e-7
    assert out.local.dtype == q.dtype
    assert motion._safe(q, out.local, motion._thresholds(q))
