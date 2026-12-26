"""Executable motion tests. Synthetic skeleton and tracks, no dataset required."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from motius.coarse.adapt import bind_curves, fair, level_for_sampling
from motius.coarse.api import Animation, invert, load_program, read_motion
from motius.coarse.edit import compose, local_keys, lock_upper, resize, retime
from motius.coarse.interaction import bind_socket
from motius.coarse.kinematics import (
    BODY,
    BODY73,
    PARENT,
    REST,
    Rig,
    angles,
    axis_angle,
    from_six,
    heading,
    norm,
    shortest_arc,
    six,
    to_global,
    to_local,
    trunk,
    vec,
)
from motius.coarse.policy import anchor_transform
from motius.coarse.program import Program, condition, observed, positions
from motius.coarse.project import bind_object, project
from motius.coarse.sketch import decode, encode_program


def synthetic(n=42):
    names = ["J" + str(i) for i in range(73)]
    parents = np.arange(-1, 72)
    offsets = np.zeros((73, 3), np.float32)
    offsets[1:, 2] = 0.01
    for i, j in enumerate(BODY73):
        names[j] = BODY[i]
        parents[j] = -1 if i == 0 else BODY73[PARENT[i]]
    offsets[1:8, 2] = [0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.06]
    offsets[8, 2] = 0.1
    for side, shoulder, hip in ((-1, 9, 63), (1, 36, 68)):
        offsets[shoulder] = [-0.04 * side, 0, 0.04]
        offsets[shoulder + 1 : shoulder + 4, 2] = [0.15, 0.30, 0.25]
        offsets[hip] = [-0.09 * side, 0, 0]
        offsets[hip + 1 : hip + 5, 2] = [0.42, 0.42, 0.1, 0.07]
        for i in range(shoulder + 4, shoulder + 27):
            parents[i] = shoulder + 3
    rig = Rig(names, parents, offsets)
    world = np.tile(np.eye(3, dtype=np.float32), (n, 73, 1, 1))
    world[:, :8] = REST
    for s, h, k in ((1, 36, 68), (-1, 9, 63)):
        for j, v in (
            (h, [s, 0, 0]),
            (h + 1, [0.25 * s, -0.9, 0.3]),
            (h + 2, [-0.3 * s, 0.3, 0.9]),
            (k, [0, -1.0, 0.24]),
            (k + 1, [0, -1.0, -0.24]),
            (k + 2, [0, -0.3, 0.9]),
        ):
            world[:, j] = shortest_arc(np.array([0.0, 0.0, 1.0]), np.asarray(v))
    x = np.linspace(0, 1, n)
    root = np.column_stack([0.16 * np.sin(x * 3), 0.89 + x * 0.0, 1.4 * x]).astype(
        np.float32
    )
    world[:] = heading(x * 0.34)[:, None] @ world
    local = to_local(world, rig.parents)
    curves = observed(world[:, BODY73], root, rig.body)
    prog = Program.fit(
        curves, stride=5, tolerance=0.022, events=[0, n - 1], quantize=False
    )
    return rig, local, root, prog


def test_rotation_representations():
    a = np.linspace(0.123, 6.7, 70)
    r = trunk(a, a * 0.55 - 0.2, np.cos(a) * 0.67)
    np.testing.assert_allclose(from_six(six(r)), r, atol=1.0e-6)
    np.testing.assert_allclose(trunk(*angles(r)), r, atol=1.0e-6)
    v = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    np.testing.assert_allclose(vec(shortest_arc(v, -v), v), -v, atol=1e-6)
    degenerate = from_six(np.zeros((1, 6), np.float32))
    np.testing.assert_allclose(np.linalg.det(degenerate), 1.0, atol=1.0e-6)


def test_sparse_round_trip_and_equivariance(tmp_path):
    rig, local, root, p = synthetic()
    q = invert(
        root, local, rig.names, rig.parents, rig.offsets, events=[11], detail=True
    )
    assert 11 in q.times and len(q.times) < len(root)
    assert q.values.shape[1] == 63
    r = rig.positions(local, root)
    np.testing.assert_allclose(
        positions(q.execute())[[0, 11, -1]],
        r[[0, 11, -1]][:, [39, 12, 70, 65]],
        atol=0.002,
    )
    t = anchor_transform(p, 0.65, (3.0, 0.0, -0.45))
    np.testing.assert_allclose(
        condition(p.execute()), condition(t.execute()), atol=0.00008
    )
    pth = tmp_path / "program.json"
    pth.write_text(json.dumps(q.to_dict()))
    np.testing.assert_allclose(load_program(pth).execute(), q.execute(), atol=1e-6)
    h = invert(root, local, rig.names, rig.parents, rig.offsets, fps=15)
    assert h.frames == 2 * len(root) - 1


def test_program_authoring():
    spec = {
        "frames": 31,
        "root": [[0, 0, 0.9, 0], [30, 0, 0.9, 0.75]],
        "body": [[0, 0, 0, 0], [15, 20, 15, 30], [30, 0, 0, 0]],
        "arms": [[[0, 0.4, 0.2, 0.1]], [[0, -0.4, 0.2, 0.1]]],
        "feet": [[[0, 0.1, 0.08, 0]], [[0, -0.1, 0.08, 0]]],
        "detail": {"head": [[0, 0, 1, 0, -1, 0, 0]]},
        "poses": [15],
    }
    q = Program.author(spec)
    assert 15 in q.times and q.values.shape[1] == 63
    c = q.execute()
    assert c.shape == (31, 63) and condition(c).shape == (31, 83)
    np.testing.assert_allclose(c[15, 3:6], np.radians([20, 15, 30]), atol=1.0e-6)
    np.testing.assert_array_equal(c[:, 39:], 0.0)
    with pytest.raises(ValueError):
        Program.author(dict(spec, fps=60))
    with pytest.raises(ValueError):
        Program.author(dict(spec, root=[[0, 0, 0.9, 0], [0, 0, 0.9, 0.1]]))


def test_scene_and_retiming():
    rig, local, root, p = synthetic()
    marker = np.array([0.0, 0.0, 0.045])
    t = np.arange(9, 27)
    x = rig.positions(local, root)
    y = to_global(local, rig.parents)
    from motius.coarse.interaction import rotation_track

    r = y[t, 12]
    target = x[t, 12] + vec(r, marker)
    pp = bind_socket(
        p,
        "Rhand",
        9,
        26,
        np.column_stack((t, target)),
        [0.0, 0.0, 0.0],
        rotation_track(t, r),
        grip=[0.0, 0.0, 0.0, 1.0],
        offset=marker,
    )
    c = bind_curves(pp)
    np.testing.assert_allclose(positions(c)[t, 1], x[t, 12], atol=2e-6)
    noisy = local.copy()
    noisy[:, 12] = axis_angle(0, 0.3) @ noisy[:, 12]
    f = project(noisy, c, rig, pp, floor=False, strict=True)
    assert f.marker_error.max() < 3e-5 and f.angle_error.max() < 1e-5
    assert np.all(f.required[t, 1])
    x = rig.positions(f.local, f.root)
    y = to_global(f.local, rig.parents)
    np.testing.assert_allclose(x[t, 12] + vec(y[t, 12], marker), target, atol=3.0e-5)
    rr, grid = retime(pp, 65, [(9, 11), (26, 51)])
    assert (11, 51) == (rr.bindings[0]["start"], rr.bindings[0]["end"])
    assert grid[11] == 9 and grid[51] == 26
    np.testing.assert_allclose(
        positions(rr.execute())[[11, 51], 1], x[[9, 26], 12], atol=3.0e-5
    )
    moved = anchor_transform(pp, 1.1, (0.1, 0.0, 1.0))
    np.testing.assert_allclose(
        condition(moved.execute()), condition(pp.execute()), atol=1e-4
    )
    with pytest.raises(ValueError):
        bind_socket(
            p, "Lhand", 1, 3, [[0, 0.2, 0.2, 0.3]], [0.0, 0.0, 0.0], offset=marker
        )
    with pytest.raises(ValueError):
        bind_object(
            pp, "Rhand", 14, 15, [[0, 0.2, 0.2, 0.3]], [0.0, 0.0, 0.0]
        ).execute()


def test_infeasible_binding_is_reported():
    rig, local, _, p = synthetic()
    p = bind_object(p, "Lhand", 2, 7, [[0, 4.0, 3.0, 4.0]], [0, 0, 0])
    c = bind_curves(p)
    f = project(local, c, rig, p)
    assert np.max(f.residual[f.required]) > 1.0
    with pytest.raises(ValueError, match="Unreachable"):
        f.check()
    # A reach failure cannot stretch a bone.
    x = rig.positions(f.local, f.root)
    np.testing.assert_allclose(
        norm(x[:, 38] - x[:, 37]), norm(rig.offsets[38]), atol=1.0e-6
    )


def test_limb_layers_and_fingers():
    rig, local, _root, p = synthetic()
    a = p.execute()
    b = anchor_transform(p, 0.4, (0.0, 0.0, 1.0)).execute()
    z = compose(a, b, rotate_path=False)
    np.testing.assert_array_equal(z[:, 3:15], a[:, 3:15])
    np.testing.assert_array_equal(z[:, 15:21], b[:, 15:21])
    lower = local.copy()
    lower[:, 0] = heading(0.5) @ lower[:, 0]
    out = lock_upper(local, lower)
    np.testing.assert_array_equal(out[:, :63], local[:, :63])
    np.testing.assert_allclose(
        to_global(out, rig.parents)[:, 63:],
        to_global(lower, rig.parents)[:, 63:],
        atol=1.0e-6,
    )
    edited = local_keys(
        out, rig, {"J13": [[2, 0.0, 0.0, 0.0, 1.0], [12, 0.0, 0.0, 1.0, 0.0]]}
    )
    np.testing.assert_array_equal(edited[13:], out[13:])
    np.testing.assert_allclose(edited[7, 13], axis_angle(2, np.pi / 2), atol=1e-6)
    with pytest.raises(ValueError):
        local_keys(out, rig, {"Head": [[0, 0, 0, 0, 1]]})
    q = resize(rig, leg=1.2, arm=0.9)
    np.testing.assert_allclose(q.offsets[64], rig.offsets[64] * 1.2)


def test_prescribed_track_smoothing():
    x = np.zeros((100, 3))
    y = x.copy()
    mask = np.zeros(100, bool)
    y[25:40, 2] = 0.6
    mask[25:40] = True
    out = fair(x, y, mask)
    np.testing.assert_array_equal(out[mask], y[mask])
    assert norm(np.diff(out, n=2, axis=0)).max() < norm(np.diff(y, n=2, axis=0)).max()
    np.testing.assert_array_equal(fair(x, y, np.zeros(100, bool)), x)


@pytest.mark.parametrize("n", [1, 2, 17, 123])
def test_any_length_and_optional_tracks(n):
    _rig, _local, _root, p = synthetic(n)
    assert p.execute().shape == (n, 63)
    if n > 1:
        q = decode(encode_program(p), frames=n)
        assert q.frames == n and q.values.shape[1] == 21
    with pytest.raises(ValueError):
        replace(p, values=np.zeros((1, 17)))


def test_rotation_chart_inverse():
    _, _, _, p = synthetic()
    c = p.execute()
    c[:, 4] = c[:, 6] = np.linspace(0.0, 2 * np.pi, len(c))
    d, inverse = level_for_sampling(c)
    target = positions(c) - c[:, None, :3]
    np.testing.assert_allclose(
        vec(inverse[:, None], positions(d) - d[:, None, :3]), target, atol=1.0e-5
    )


def test_exports(tmp_path):
    rig, local, _, p = synthetic()
    c = p.execute()
    result = project(local, c, rig, p, floor=False, auto_support=False)
    motion = Animation(p, c, local, result, rig)
    motion.save(tmp_path / "clip.npz")
    motion.save(tmp_path / "clip.bvh")
    compiled = read_motion(tmp_path / "clip.npz")
    assert compiled.frames == len(c)
    lines = (tmp_path / "clip.bvh").read_text().splitlines()
    channels = np.loadtxt(lines[lines.index("MOTION") + 3 :])
    assert channels.shape == (len(c), 3 + 3 * 73)
    np.testing.assert_allclose(channels[:, :3] * 0.01, result.root, atol=1.0e-6)
