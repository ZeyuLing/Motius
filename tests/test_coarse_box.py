"""Regression tests on generated, editable interactions and changed proportions."""

from __future__ import annotations

import numpy as np
import pytest
from test_coarse_grasp import hands

from motius.coarse.edit import resize, retarget, retime
from motius.coarse.interaction import scene
from motius.coarse.kinematics import norm, to_global, tr, vec
from motius.coarse.program import Program
from motius.coarse.project import project
from motius.coarse.surface import geometry, touch


def carrier(p):
    n = p.frames
    pos = p.execute()[:, :3].copy()
    pos[:, 1] += 0.26
    pos[:, 2] += 0.41
    o = {
        "box": [0.4, 0.28, 0.3],
        "translation": np.column_stack([np.arange(n), pos]).tolist(),
        "grips": [],
    }
    for s, side in ((1, "Lhand"), (-1, "Rhand")):
        o["grips"].append(
            {
                "joint": side,
                "point": [0.20 * s, 0, 0],
                "offset": [-0.018 * s, 0, 0.075],
                "grip": [0, 0, 0, 1],
                "start": 3,
                "end": n - 5,
            }
        )
    return o


def test_face_with_planted_legs():
    rig, q, _r, p = hands()
    p = scene(p, [carrier(p)])
    p = Program.from_dict(p.to_dict())
    b = geometry(p)
    c = p.execute()
    z = project(q, c, rig, p, strict=True)
    world = to_global(z.local, rig.parents)
    x = rig.positions(z.local, z.root)
    for a, grip, _ in b.grips:
        j = 39 if a["joint"] == "Lhand" else 12
        t = slice(a["start"], a["end"] + 1)
        v = x[:, j] + vec(world[:, j], np.array(a["marker"]))
        np.testing.assert_allclose(v[t], b.center[t] + a["point"], atol=0.0005)
        np.testing.assert_allclose(world[t, j], b.rotation[t] @ grip, atol=0.0001)
    assert not z.surface_hits
    rel = vec(tr(b.rotation[:, None]), x - b.center[:, None])
    assert not touch(rel[:, rig.parents[1:]], rel[:, 1:], b.extent).any()
    assert (
        np.max(abs(norm(x[:, 1:] - x[:, rig.parents[1:]]) - norm(rig.offsets[1:])))
        < 1e-5
    )
    target = resize(rig, leg=1.04, arm=0.97)
    out, shift = retarget(z, c, p, rig, target, movable=True, world_pins=[13])
    assert np.max(abs(shift[13])) == 0
    assert out.marker_error.max() < 0.0005
    with pytest.raises(ValueError, match="pins"):
        retarget(z, c, p, rig, target, movable=True, world_pins=[p.frames])
    with pytest.raises(ValueError, match="finger"):
        project(q, c, rig, p, frozen_digits=True)


def test_whole_scene_retiming_and_geometry():
    _, _, _, p = hands()
    o = carrier(p)
    o["grips"][0]["end"] = 17
    a = scene(p, [o])
    revised, _t = retime(a, 42, [(3, 7), (17, 26)])
    b = geometry(revised)
    assert revised.bindings[0]["end"] == 26
    np.testing.assert_allclose(
        b.center[[0, 7, 26, -1]], geometry(a).center[[0, 3, 17, -1]], atol=1e-6
    )
    assert np.all(b.gap > 0)
    o["box"] = [-0.4, 0.28, 0.3]
    with pytest.raises(ValueError, match="positive"):
        scene(p, [o])
    o["box"] = [0.41, 0.28, 0.3]
    with pytest.raises(ValueError, match="face"):
        scene(p, [o])
    o = carrier(p)
    o["grips"][0]["offset"] = [0.018, 0, 0.075]
    with pytest.raises(ValueError, match="palm"):
        scene(p, [o])


def test_parallel_slab_edges():
    a = np.array([[0.1, -2, 0], [0.10001, -2, 0], [0.0, 0, 0], [1.0, -0.2, 0]])
    b = a.copy()
    b[:2, 1] = 2
    b[-1, 0] = -1
    np.testing.assert_array_equal(
        touch(a, b, np.array([0.1, 0.2, 0.3])), [True, False, True, True]
    )


def test_short_arm_reaches_the_side_around_the_corner():
    from motius.coarse.surface import Box, _outward

    # A bent elbow just behind a wide box. A pinned grip by itself allows
    # the forearm to pass through its side. Do not move the grip to fix it.
    rig, *_ = hands()
    anchor = np.array([0.002, 0.537, -0.216])
    points = np.array(
        [
            anchor,
            [-0.096, 0.425, -0.200],
            [-0.214, 0.207, -0.125],
            [-0.238, 0.0, -0.075],
        ]
    )
    rig.offsets[10:13] = np.diff(points, axis=0)
    q = np.tile(np.eye(3), (15, 73, 1, 1))
    rot = np.tile(np.eye(3), (15, 1, 1))
    pos = np.zeros((15, 3))
    pos[:, 1] = 0.5
    root = pos + anchor - rig.positions(q, pos * 0)[:, 9]
    box = Box(
        pos,
        rot,
        np.array([0.220, 0.180, 0.180]),
        [
            (
                {"joint": "Rhand", "start": 0, "end": 14},
                np.eye(3),
                np.array([-1.0, 0.0, 0.0]),
            )
        ],
    )
    x = rig.positions(q, root) - pos[:, None]
    assert touch(x[:, 11], x[:, 12], box.extent).all()
    out = _outward(rig, q, root, box)
    f = rig.positions(out, root) - pos[:, None]
    assert not touch(f[:, 9:12], f[:, 10:13], box.extent).any()
    np.testing.assert_allclose(x[:, 12:], f[:, 12:], atol=2e-6)
    np.testing.assert_allclose(x[:, :10], f[:, :10], atol=2e-6)
    np.testing.assert_allclose(to_global(out, rig.parents)[:, 12], rot, atol=2e-6)
    np.testing.assert_allclose(_outward(rig, out, root, box), out, atol=2e-6)
