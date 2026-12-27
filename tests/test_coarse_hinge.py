"""Twist relief with fixed end frames and fixed joint centres."""

import numpy as np
import pytest
from test_coarse_motion import synthetic

from motius.coarse.continuity import orthogonalize
from motius.coarse.hinge import _dynamics, _turn, settle_twist
from motius.coarse.kinematics import BASES, BODY73, TIPS, norm, to_global, unit


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("base", BASES)
def test_roll_spike_keeps_full_skeleton(base, dtype):
    rig, source, root, _ = synthetic(64)
    source = orthogonalize(source).astype(dtype)
    fix = source.copy()
    idx = BODY73[base : base + 3]
    axes = unit(rig.body[base + 1 : base + 3].astype(float))
    angle = np.zeros((len(fix), 2))
    angle[33] = [0.22, -0.30]
    fix[:, idx] = _turn(source[:, idx], *axes, angle)
    orig = fix.copy()
    before = _dynamics(fix[:, idx].astype(float))
    settle_twist(fix, source, rig)
    after = _dynamics(fix[:, idx].astype(float))
    for x, y in zip(before, after, strict=True):
        assert y.max() < 0.8 * x.max()
    atol = 2e-6 if dtype == np.float32 else 2e-13
    np.testing.assert_allclose(
        rig.positions(fix, root), rig.positions(orig, root), atol=atol, rtol=0
    )
    a, b = (to_global(z, rig.parents) for z in (orig, fix))
    np.testing.assert_allclose(
        a[:, BODY73[TIPS]], b[:, BODY73[TIPS]], rtol=0, atol=atol
    )
    skip = np.setdiff1d(np.arange(73), idx)
    np.testing.assert_array_equal(orig[:, skip], fix[:, skip])
    np.testing.assert_array_equal(orig[[0, -1]], fix[[0, -1]])


def test_performance_and_short_clips_are_preserved():
    rig, l, _root, _ = synthetic(58)
    idx = BODY73[9:12]
    a = np.zeros((len(l), 2))
    a[20:24, 0] = [0.6, 1.1, 1.9, 2.0]
    l[:, idx] = _turn(l[:, idx], *unit(rig.body[10:12]), a)
    for n in (1, 2, 3, 58):
        out = l[:n].copy()
        settle_twist(out, l[:n], rig)
        np.testing.assert_array_equal(l[:n], out)
    raw = l.copy()
    raw[:, idx] = l[0, idx]
    rig.parents[13] = idx[1]
    out = l.copy()
    settle_twist(out, raw, rig)
    np.testing.assert_array_equal(l, out)


def test_non_axial_offsets():
    rng = np.random.default_rng(52)
    rig, source, root, _ = synthetic(43)
    joint = BODY73[16:19]
    rig.offsets[joint[1:]] += rng.normal(size=(2, 3)) * 0.17
    src = orthogonalize(source)
    turn = src.copy()
    turn[:, joint] = _turn(
        src[:, joint],
        *unit(rig.body[17:19].astype(float)),
        rng.normal(size=(len(src), 2)),
    )
    assert norm(rig.positions(turn, root) - rig.positions(src, root)).max() < 1e-12
