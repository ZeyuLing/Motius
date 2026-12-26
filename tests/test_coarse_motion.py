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


def test_quarantined_clip_isolation():
    from motius.coarse.prepare import convert_arrays

    rig, _, root, _ = synthetic(20)
    outlier = root.copy()
    outlier[7, 1] = 8000.0
    x = np.zeros((2 * len(root), 73, 4), np.float32)
    x[..., 0] = 1.0
    data = {
        "q": x,
        "root": np.concatenate([outlier, root]),
        "offsets": np.stack([rig.offsets] * 2),
        "names": np.asarray(rig.names),
        "parents": rig.parents,
        "sizes": [len(root)] * 2,
        "records": np.frombuffer(
            json.dumps(
                [
                    {"key": str(i), "asset": str(i), "project": "", "text": ""}
                    for i in range(2)
                ]
            ).encode(),
            dtype=np.uint8,
        ),
    }
    a, c = convert_arrays(data)
    assert c[0]["skip"] == "root_jump" and c[1]["skip"] == ""
    assert c[1]["start"] == len(root) and np.isfinite(a["views"]).all()
    assert len(a["times"]) == sum(e[0] for e in c[1]["codec"])
    assert not a["views"][: len(root)].any() and a["views"][len(root) :].any()


def test_palm_floor_independent_of_finger_motion():
    from motius.coarse.clearance import lift_object, palm_clearance
    from motius.coarse.interaction import controls

    rig, _, _root, p = synthetic()
    hand = bind_socket(
        p,
        "Rhand",
        6,
        23,
        [[6, 0.0, 0.004, 0.0]],
        [0.0, 0.0, 0.0],
        grip=[2**-0.5, 0.0, 0.0, 2**-0.5],
        offset=[0.0, 0.0, 0.0],
    )
    np.testing.assert_allclose(palm_clearance(hand, rig)[6:24, 1], -0.006, atol=1.0e-6)
    with pytest.raises(ValueError):
        lift_object(hand, rig, max_shift=0.001)
    fixed, shift = lift_object(hand, rig)
    np.testing.assert_allclose(shift, [0.0, 0.007, 0.0], atol=1e-6)
    assert palm_clearance(fixed, rig).min() >= 0.00099
    assert palm_clearance(hand, rig).min() < 0
    mask, g, _ = controls(fixed, fixed.execute())
    before = controls(hand, hand.execute())
    np.testing.assert_array_equal(before[0], mask)
    np.testing.assert_array_equal(before[1], g)


def test_digit_clearance_preserves_the_palm():
    from motius.coarse.clearance import clear_digits

    rig, q, root, _ = synthetic()
    rig.parents[14] = 13
    rig.offsets[14, 2] = 0.08
    q[:, 12] = np.swapaxes(to_global(q, rig.parents)[:, 11], -1, -2) @ axis_angle(
        0, np.pi / 2
    )
    q[:, 13] = np.eye(3)
    root[:, 1] += 0.05 - rig.positions(q, root)[:, 12, 1]
    prior = q.copy()
    locked = np.zeros((len(root), 4), bool)
    locked[:, 1] = True
    assert rig.positions(q, root)[:, 14, 1].min() < -0.03
    clear_digits(q, rig, root, locked)
    np.testing.assert_array_equal(prior[:, BODY73], q[:, BODY73])
    assert rig.positions(q, root)[:, 14, 1].min() >= -1.0e-6


def test_foot_tracks_are_independent():
    from motius.coarse.support import settle

    _rig, _, _, p = synthetic()
    c = p.execute()
    c[:, 15:21] = [0.12, 0.076, 0.0, -0.12, 0.076, 0.0]
    c[:, 15] += np.sin(np.linspace(0.0, 3.0, len(c))) * 0.025
    c[17:28, 16] += 0.18 * np.sin(np.linspace(0.0, np.pi, 11))
    p = Program.fit(c, stride=3, tolerance=0.005, events=[20], quantize=False)
    p = bind_object(p, "Lhand", 21, 26, [[21, 0.34, 1.12, 0.27]], [0, 0, 0])
    new = settle(p)
    assert new.tracks and not p.tracks and new.events == p.events
    np.testing.assert_array_equal(new.execute()[:, :15], p.execute()[:, :15])
    np.testing.assert_array_equal(new.execute()[p.events], p.execute()[p.events])
    other = Program.from_dict(json.loads(json.dumps(new.to_dict())))
    np.testing.assert_allclose(other.execute(), new.execute(), atol=2.0e-6)
    shifted = anchor_transform(new, 0.57, (0.1, 0.0, 0.22))
    np.testing.assert_allclose(
        condition(shifted.execute()), condition(new.execute()), atol=0.0003
    )
    dest, _ = retime(new, 85, [(20, 36)])
    np.testing.assert_allclose(dest.execute()[36], new.execute()[20], atol=1.0e-6)
    with pytest.raises(ValueError):
        replace(new, tracks={"Lhand": [[1.5, 0, 0, 0]]})


def test_rigid_tool_roll_and_hand_offsets():
    from motius.coarse.interaction import controls
    from motius.coarse.shaft import shaft, transport

    _, _, _, p = synthetic()
    t = np.linspace(0, 4 * np.pi, p.frames)
    axis = np.column_stack([np.sin(t), np.zeros_like(t), np.cos(t)])
    butt = np.column_stack([np.sin(t) * 0.24, np.ones_like(t), np.cos(t) * 0.26])
    rotation = transport(axis) @ axis_angle(2, 0.12 * t)
    reference = rotation[:, None] @ axis_angle(0, np.array([-np.pi * 0.5, np.pi * 0.5]))
    hand_axes = np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    pp, obj, grip = shaft(
        p,
        0,
        butt,
        butt + axis,
        ["Lhand", "Rhand"],
        [0.41, 0.09],
        reference,
        hand_axes=hand_axes,
        offsets=[[0.03, 0.0, 0.075], [-0.03, 0.0, 0.075]],
    )
    np.testing.assert_allclose(obj[..., 2], axis, atol=2.0e-6)
    cc = pp.execute()
    locked, ori, offsets = controls(pp, cc)
    assert locked[:, :2].all()
    hand = positions(cc)[:, :2] + vec(ori[:, :2], offsets[:, :2])
    np.testing.assert_allclose(hand[:, 0] - hand[:, 1], axis * 0.32, atol=1.0e-6)
    np.testing.assert_allclose(ori[:, :2], obj[:, None] @ grip, atol=2.0e-6)
    np.testing.assert_allclose(
        vec(grip, hand_axes), [[0, 0, 1], [0, 0, 1]], atol=2.0e-6
    )
    with pytest.raises(ValueError):
        shaft(
            p,
            0,
            butt,
            butt + axis * np.linspace(1.0, 1.2, len(t))[:, None],
            ["Lhand", "Rhand"],
            [0.41, 0.09],
            reference,
        )


def test_retime_rigid_prop_with_staggered_grasps():
    from motius.coarse.interaction import controls, orientation, rotation_track
    from motius.coarse.program import sample_track

    _rig, _, _, body = synthetic()
    origin = [[0, 0, 1, 0], [12, 0.2, 1.1, 0], [31, -0.1, 1.3, 0.4]]
    rotations = rotation_track(
        [0, 7, 11, 18, 36], heading(np.array([0.0, 1.5, 4.0, 1.2, 2.0]))
    )
    marker = np.array([0.0, 0.04, 0.078])
    p = body
    points = np.array([[0.4, 0.0, 0.16], [-0.4, 0.0, 0.16]])
    for j, (name, start, end) in enumerate([("Lhand", 3, 34), ("Rhand", 6, 30)]):
        p = bind_socket(
            p,
            name,
            start,
            end,
            origin,
            points[j],
            rotations,
            grip=[0.0, 0.0, 1.0, 0.0],
            offset=marker,
        )
    assert len(p.bindings[0]["track"]) == 3
    p = Program.from_dict(json.loads(json.dumps(p.to_dict())))
    q, src = retime(p, 89, [(11, 32), (18, 57)])
    angle, d = 0.76, np.array([0.61, 0.0, -0.33])
    scene = anchor_transform(q, angle, d)
    v = scene.execute()
    mask, wrist, offsets = controls(scene, v)
    t = np.where(mask[:, :2].all(axis=1))[0]
    assert src[t[0]] == 6 and src[t[-1]] == 30
    expected = sample_track(origin, src[t])[:, None] + vec(
        orientation(rotations, src[t])[:, None], points
    )
    expected = vec(heading(angle), expected) + d
    result = positions(v)[t, :2] + vec(wrist[t, :2], offsets[t, :2])
    np.testing.assert_allclose(result, expected, atol=2e-6)
    np.testing.assert_allclose(norm(result[:, 0] - result[:, 1]), 0.8, atol=2e-6)
    again, _ = retime(q, 65)
    v = again.execute()
    mask, wrist, offsets = controls(again, v)
    placed = positions(v) + vec(wrist, offsets)
    spacing = norm(placed[:, 0] - placed[:, 1])
    np.testing.assert_allclose(spacing[mask[:, :2].all(axis=1)], 0.8, atol=2e-6)
    with pytest.raises(ValueError, match="collapsed"):
        retime(p, 4)
    with pytest.raises(ValueError, match="integer"):
        retime(p, 63, [(14.3, 20)])
    broken = dict(p.bindings[0])
    del broken["carrier"]
    with pytest.raises(ValueError, match="carrier"):
        replace(p, bindings=[broken])


def test_exact_author_program_keeps_independent_extrema_and_elbow_hints(tmp_path):
    from motius.coarse.adapt import hip_origin
    from motius.coarse.program import sample_track

    timegrid = np.arange(71)
    spec = {
        "frames": len(timegrid),
        "root": [
            [0, 0, 0.87, 0],
            [11, 0.08, 0.78, 0.2],
            [41, 0.09, 0.89, 0.5],
            [70, 0.3, 0.87, 1.2],
        ],
        "body": [[0, 0, -8, 0], [33, 27, 13, -7], [55, 63, 31, 18], [70, 48, 7, 1]],
        "tilt": [[0, 0, 0, 0], [38, -3, 8, 11], [55, 1, -5, -2]],
        "arms": [
            [
                [0, 0.23, 0, 0.25],
                [41, 0.31, 0.26, 0.24],
                [42, 0.27, 0.5, 0.31],
                [43, 0.29, 0.26, 0.24],
            ],
            [[0, -0.3, 0, 0.23]],
        ],
        "feet": [
            [
                [0, 0.1, 0.075, 0],
                [9, 0.1, 0.075, 0],
                [14, 0.12, 0.21, 0.23],
                [18, 0.1, 0.075, 0.4],
                [70, 0.1, 0.075, 0.4],
            ],
            [[0, -0.11, 0.075, 0]],
        ],
        "poses": [9, 43],
        "poles": {
            "L": [[5, 0.4, 0.07, 0.2], [31, 0.39, 0.19, 0.12]],
            "R": [[0, -0.5, 0, 0.2]],
        },
        "detail": {
            "Relbow": [[0, -0.37, 0.04, 0.05]],
            "Rhand": [[0, 0, 0, 1, 1, 0, 0]],
        },
    }
    program = Program.author(spec)
    d = program.to_dict()
    assert d["format"] == "tracks-v1" and "values" not in d
    path = tmp_path / "motion.json"
    path.write_text(json.dumps(d))
    p = load_program(path)
    raw = p.execute()
    np.testing.assert_allclose(
        raw[:, :3], sample_track(spec["root"], timegrid), atol=2e-7
    )
    np.testing.assert_allclose(
        raw[:, 3:6], np.radians(sample_track(spec["body"], timegrid)), atol=2e-7
    )
    np.testing.assert_allclose(
        raw[:, 9:12], sample_track(spec["arms"][0], timegrid), atol=2e-7
    )
    np.testing.assert_allclose(
        raw[:, 15:18], sample_track(spec["feet"][0], timegrid), atol=2e-7
    )
    np.testing.assert_array_equal(raw[:, 21:24], 0.0)
    assert set(p.tracks).intersection({"Lpole", "Rpole"}) == {"Lpole"}
    np.testing.assert_allclose(
        raw[:, 24:27], sample_track(spec["detail"]["Relbow"], timegrid), atol=2e-7
    )
    np.testing.assert_allclose(
        raw[:, 45:51], sample_track(spec["detail"]["Rhand"], timegrid, 6), atol=2e-7
    )
    np.testing.assert_array_equal(
        raw[18:, 15:18], np.broadcast_to(raw[18, 15:18], (53, 3))
    )
    # Editing one key has no effect on the other channels.
    d["tracks"]["Lhand"][2][3] = 0.45
    revised = Program.from_dict(d).execute()
    assert revised[42, 11] > 0.44
    np.testing.assert_array_equal(revised[:, :9], raw[:, :9])
    np.testing.assert_array_equal(revised[:, 12:], raw[:, 12:])
    q = anchor_transform(p, 1.71, [0.4, 0, -0.5])
    np.testing.assert_allclose(condition(q.execute()), condition(raw), atol=3e-5)
    np.testing.assert_allclose(
        hip_origin(p, 0.08466).execute(),
        hip_origin(p.dense(), 0.08466).execute(),
        atol=1e-6,
    )
    rr, t = retime(p, 100, [(42, 62)])
    np.testing.assert_allclose(rr.execute()[62], raw[42], atol=1e-6)
    assert t[62] == 42
    with pytest.raises(ValueError):
        Program.author(dict(spec, tilt=[[71, 0, 0, 0]]))


def test_elbow_hint_constrains_swivel_only():
    from motius.coarse.kinematics import unit

    rig, q, root, source = synthetic()
    base = replace(source, values=source.values[:, :21])
    c = base.execute()
    before = project(q, c, rig, base, floor=False, auto_support=False)
    x = rig.positions(before.local, before.root)
    a, b, w = x[:, 37], x[:, 38], x[:, 39]
    axis = unit(w - a)

    def orth(v):
        return unit(v - axis * (axis * v).sum(-1, keepdims=True))

    prior = orth(b - a)
    hint = axis_angle(0, 0.31)
    pole = orth(vec(hint, prior) + np.cross(axis, prior) * 0.36)
    t = np.arange(len(root))

    def run(distance):
        pts = vec(
            np.swapaxes(heading(c[:, 3]), -1, -2), a + pole * distance - before.root
        )
        p = replace(base, tracks={"Lpole": np.c_[t, pts].tolist()})
        np.testing.assert_array_equal(condition(p.execute()), condition(c))
        after = project(q, c, rig, p, floor=False, auto_support=False)
        return rig.positions(after.local, after.root)

    y = run(0.15)
    far = run(1.1)
    np.testing.assert_allclose(y[:, 39], w, atol=3e-6)
    np.testing.assert_allclose(y[:, 38], far[:, 38], atol=3e-6)
    assert np.mean(norm(orth(y[:, 38] - a) - pole)) < np.mean(norm(prior - pole)) * 0.5


def test_retime_preserves_adjacent_beats():
    _, _, _, base = synthetic(n=65)
    p = replace(base, events=[10, 11, 12, 16, 30])
    q, clock = retime(p, 24, [(12, 5)])
    assert clock[5] == 12
    assert set(p.events).issubset(clock[q.events].tolist())
    assert np.all(np.diff(clock) > 0)
    np.testing.assert_allclose(
        q.execute()[q.events], p.execute()[clock[q.events].astype(int)], atol=2e-6
    )


def test_external_program_single_array_repair(tmp_path):
    from motius.coarse.api import parse_json

    _, _, _, q = synthetic()
    path = tmp_path / "program.json"
    text = json.dumps(q.to_dict())
    at = text.index(']], "') + 1
    broken = text[:at] + text[at + 1 :]
    path.write_text(broken)
    with pytest.raises(json.JSONDecodeError):
        load_program(path)
    with pytest.warns(UserWarning, match=f"character {at} "):
        p = load_program(path, repair=True)
    np.testing.assert_allclose(p.execute(), q.execute(), atol=1e-6)
    assert parse_json(text, repair=True)[1] is None
    for v in [
        '{"x": [[1], "y": [[2]}',
        '{"x": [1,]}',
        '{"x": [[1], "y": }',
        '{"x": 1, "y": .3}',
    ]:
        with pytest.raises(json.JSONDecodeError):
            parse_json(v, repair=True)


def test_inner_reach_proximal_step_keeps_hard_frames():
    from motius.coarse.continuity import soften_fold

    n = 11
    parent = np.broadcast_to(np.eye(3), (n, 3, 3))
    start = np.zeros((n, 3))
    start[:, 1] = 0.8
    goal = start + [0.0, 0.0, 0.05]
    bones = np.array([[0.0, 0.0, 0.30], [0.0, 0.0, 0.25]])
    angles = np.zeros(n)
    angles[5] = 1.8
    a = heading(angles)
    b = heading(angles + np.pi)
    free = np.ones(n, bool)
    free[4] = False
    result = soften_fold(
        parent, np.stack([a, b, parent], axis=1), bones, start, goal, free, 0.043
    )
    assert result is not None
    use, upper, lower, hand = result
    assert not use[4] and use[5]
    np.testing.assert_allclose(upper[4], a[4])
    np.testing.assert_allclose(upper @ lower @ hand, parent, atol=1e-6)
    error = norm(vec(upper, bones[0]) + vec(upper @ lower, bones[1]) + start - goal)
    assert error.sum() < norm(vec(a, bones[0]) + vec(b, bones[1]) + start - goal).sum()
    free[:] = False
    assert (
        soften_fold(
            parent, np.stack([a, b, parent], axis=1), bones, start, goal, free, 0.043
        )
        is None
    )
    assert (
        soften_fold(
            parent, np.stack([a, a, parent], axis=1), bones, start, goal, ~free, 0.043
        )
        is None
    )


def test_handle_to_hips_preserves_literal_endpoints():
    from motius.coarse.adapt import hip_origin

    _, _, _, p = synthetic()
    c = p.execute()
    q = hip_origin(p, 0.08466, literal=True).execute()
    np.testing.assert_allclose(positions(c), positions(q), atol=1.0e-6)
    assert np.max(np.abs(c[:, :3] - q[:, :3])) > 0.08
    legacy = hip_origin(p, 0.08466).execute()
    np.testing.assert_allclose(legacy[:, 9:15], c[:, 9:15], atol=1.0e-7)


def test_inferred_palm_needs_relation_and_floor(tmp_path):
    from motius.coarse.adapt import prepare_draft
    from motius.coarse.interaction import controls
    from motius.coarse.palm import bind_palms
    from motius.coarse.weak import collect

    rig, _, _, _ = synthetic()
    raw = {
        "frames": 31,
        "root": [[0, 0, 0.52, 0], [30, 0, 0.52, 0.16]],
        "body": [[0, 0, 58, 0]],
        "arms": [[[0, 0.28, -0.46, 0.37]], [[0, -0.28, 0.08, 0.37]]],
        "feet": [[[0, 0.13, 0.076, 0]], [[0, -0.12, 0.076, 0.1]]],
        "relations": [["Lhand", 6, 21], ["Rhand", 7, 20], ["Lfoot", 0, 29]],
    }
    path = tmp_path / "authored.json"
    path.write_text(json.dumps(raw))
    assert not load_program(path).bindings
    p = load_program(path, palms="plant")
    assert len(p.bindings) == 1
    assert bind_palms(p, raw["relations"]).bindings == p.bindings
    assert p.bindings[0]["joint"] == "Lhand"
    assert p.bindings[0]["palm_support"] == "plant"
    q = Program.from_dict(p.to_dict())
    with pytest.raises(ValueError, match="target rig"):
        prepare_draft(q)
    c = prepare_draft(q, 0.08466, rig=rig)
    fixed, r, offset = controls(q, c)
    assert fixed.sum() == 16
    xyz = positions(c) + vec(r, offset)
    np.testing.assert_allclose(xyz[fixed], np.tile(xyz[6, 0], (16, 1)), atol=1.0e-6)
    np.testing.assert_allclose(xyz[fixed][:, 1], 0.0, atol=1.0e-6)
    np.testing.assert_allclose(
        positions(c)[fixed], positions(q.execute())[fixed], atol=1.0e-6
    )
    slide = load_program(path, palms="slide")
    seq = prepare_draft(slide, 0.08466, rig=rig)
    assert np.ptp(positions(seq)[fixed][:, 2]) > 0.06
    collect([("planted", q)], tmp_path / "draft.npz", hip_drop=0.08466, rig=rig)
    with np.load(tmp_path / "draft.npz") as data:
        np.testing.assert_allclose(
            data["observations"], condition(level_for_sampling(c)[0]), atol=1.0e-6
        )


def test_live_and_offline_writer_share_input(tmp_path):
    import hashlib
    from types import SimpleNamespace

    from motius.coarse.native import Recipe, build, jobs, lines, request
    from motius.coarse.program import condition
    from motius.coarse.weak import DraftBank

    rig, loc, _, _ = synthetic(31)
    caption = "Lean, reach and turn on the last beat."
    row = {"key": "once", "asset": "actor", "split": "train", "caption": caption}
    recipe = Recipe("writer-v1-greedy", palms="plant")
    raw = {
        "frames": 31,
        "root": [[0, 0, 0.52, 0], [30, 0, 0.52, 0.16]],
        "body": [[0, 0, 58, 0]],
        "arms": [[[0, 0.28, -0.46, 0.37]], [[0, -0.28, 0.08, 0.37]]],
        "feet": [[[0, 0.13, 0.076, 0]], [[0, -0.12, 0.076, 0.1]]],
        "relations": [["Lhand", 6, 21], ["Rhand", 7, 20], ["Lfoot", 0, 29]],
    }
    seen = []

    def policy(text):
        assert text == request(caption)
        return json.dumps(raw)

    def predict(curves):
        seen.append(condition(curves))
        return loc.copy()

    sampler = SimpleNamespace(rig=rig, generate=predict)
    take, receipt = recipe.run(caption, policy, sampler, strict=False)
    (task,) = jobs([row], recipe.writer, "train")
    assert task["prompt"] == request(caption)
    record = {**task, **receipt}
    dest = tmp_path / "training"
    info = build(iter([record]), dest, rig, recipe, allow={"once": "actor"})
    assert info["clips"] == 1 and info["frames"] == 31
    buf = DraftBank(dest / "train.npz", "cpu")
    np.testing.assert_array_equal(buf.x.numpy(), seen[0])
    (stored,) = lines(dest / "programs.jsonl.gz")
    assert hashlib.sha256(seen[0]).hexdigest() == stored["observation_sha"]
    recovered = Program.from_dict(stored["program"])
    np.testing.assert_array_equal(recovered.execute(), take.program.execute())
    with pytest.raises(ValueError, match="recipe"):
        recipe.run(caption, policy, sampler, hip_drop=0.0)
    with pytest.raises(FileExistsError):
        build([record], dest, rig, recipe)
    for bad in (
        {"writer": "v2"},
        {"caption": "other"},
        {"key": "new"},
        {"asset": "new"},
        {"split": "valid"},
        {"response": "{}"},
        {"request_sha": "other"},
        {"prompt": "other"},
    ):
        with pytest.raises(ValueError):
            build(
                [{**record, **bad}],
                tmp_path / "broken",
                rig,
                recipe,
                allow={"once": "actor"},
            )
        assert not (tmp_path / "broken").exists()
    with pytest.raises(ValueError, match="duplicate"):
        build([record, record], tmp_path / "broken", rig, recipe)
    assert not (tmp_path / "broken").exists()
    hold = tmp_path / "hold"
    build([{**record, "split": "test"}], hold, rig, recipe, split="test")
    with pytest.raises(ValueError, match="train"):
        DraftBank(hold / "test.npz", "cpu")
