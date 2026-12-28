"""Event clocks, free wrist rotation, and finite rigid grips on synthetic hands."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse
from test_coarse_grasp import hands

from motius.coarse.grasp import hand
from motius.coarse.handheld import _bounded, swing
from motius.coarse.kinematics import BODY73, heading, norm, to_global, to_local
from motius.coarse.program import CORE_TRACKS, Program, observed


def series(joint="Rhand", n=49):
    rig, local, _, _ = hands()
    wrist, _side = hand(joint)
    world = np.repeat(to_global(local[:1].astype(float), rig.parents), n, 0)
    root = np.repeat([[0.0, 1.0, 0.0]], n, 0)
    t = np.arange(n)
    events = np.arange(12, n - 12, 6)
    phase = (t - 12) * np.pi / 6
    arc = np.where((t >= 9) & (t <= events[-1] + 3), np.cos(phase), 0.0)
    angle = 0.60 * arc
    world[:, wrist - 2] = heading(angle)
    world[:, wrist - 1] = heading(angle)
    world[:, wrist] = heading(0.50 * np.sin(phase))
    q = to_local(world, rig.parents)
    c = observed(world[:, BODY73], root, rig.body)
    tracks = {
        name: np.column_stack([t, c[:, i * 3 : i * 3 + 3]])
        for i, name in enumerate(CORE_TRACKS)
    }
    p = Program.independent(n, tracks, events=events)
    return p, q, root, rig, joint, events


@pytest.mark.parametrize("joint", ["Lhand", "Rhand"])
def test_single_hand_turns(joint):
    p, q, r, rig, key, events = series(joint)
    original = q.copy()
    result = swing(p, q, r, rig, key, events)
    w, _ = hand(key)
    np.testing.assert_array_equal(q, original)
    other = np.r_[0:w, w + 24 : 73]
    np.testing.assert_array_equal(result.local[:, other], original[:, other])
    xyz = rig.positions(result.local, r)
    np.testing.assert_allclose(xyz[:, w], rig.positions(original, r)[:, w], atol=1.0e-7)
    np.testing.assert_allclose(norm(result.tip - result.butt), 0.715, atol=1.0e-7)
    assert result.clearance > 0 and result.contact_error < 1.0e-4
    u = result.tip[:, 0]
    direction = (-1.0) ** np.arange(len(events))
    for k in (-1, 1):
        assert np.min((u[events] - u[events + k]) * direction) > 0.01199


def test_grip_rejects_incompatible_locks_and_geometry():
    p, q, r, rig, key, t = series()
    for v in (
        t[::-1],
        t.astype(float),
        t[:-4],
        t + 16,
        t * 0,
        t.astype(np.uint32)[::-1],
    ):
        with pytest.raises(ValueError):
            swing(p, q, r, rig, key, v)
    with pytest.raises(ValueError, match="axis"):
        swing(p, q, r, rig, key, t, axis=3)
    with pytest.raises(ValueError, match="dimensions"):
        swing(p, q, r, rig, key, t, tail=-0.2)
    with pytest.raises(ValueError, match="proxy"):
        swing(p, q, r - [0, 2.0, 0], rig, key, t)
    with pytest.raises(ValueError, match="handle|Handle"):
        swing(p, q, r, rig, key, t, tail=0.001)
    with pytest.raises(ValueError, match="Vicon"):
        swing(p, q * 0.0, r, rig, key, t)
    with pytest.raises(ValueError, match="heading"):
        swing(p, q, r, rig, key, t, yaw=np.arange(1))
    axis = dict(p.tracks, RhandAxis=[[0, 1, 0, 0, 0, 1, 0]])
    other = Program.independent(p.frames, axis)
    with pytest.raises(ValueError, match="free orientation"):
        swing(other, q, r, rig, key, t)
    locked = replace(
        p,
        bindings=[
            {"joint": key, "start": 0, "end": p.frames - 1, "track": [[0, 0, 1, 0]]}
        ],
    )
    with pytest.raises(ValueError, match="free orientation"):
        swing(locked, q, r, rig, key, t)


def test_bound_solver_respects_exact_untouched_frames():
    h = sparse.eye(5, format="csc")
    a = sparse.csr_matrix(np.array([[0, 1, -1, 0, 0], [0, 0, -1, 1, 0]], float))
    g = np.zeros(5)
    b = np.array([0.24, 0.24])
    bound = np.array([0.0, 1.0, 0.12, 0.8, 0.0])
    v = _bounded(h, g, a, b, -bound, bound)
    np.testing.assert_allclose(v, [0, 0.12, -0.12, 0.12, 0], atol=1.0e-7)
    with pytest.raises(ValueError):
        _bounded(h, g, a, b, -bound * 0.1, bound * 0.1)
    with pytest.raises(ValueError):
        _bounded(h, g, a, b, -bound * 0, bound * 0)


def test_long_repeated_clock_and_unrelated_tail():
    p, q, r, rig, key, t = series(n=403)
    result = swing(p, q, r, rig, key, t)
    assert result.local.shape == q.shape
    assert result.clearance > 0
    assert len(t) > 60
