"""Band factorization and acceptance tests on poses with deliberate reach errors."""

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
