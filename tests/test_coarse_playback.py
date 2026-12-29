"""Playback clocks, rotating rigid sockets and contact-free edges."""

from dataclasses import replace

import numpy as np
import pytest
from motius.coarse.api import Animation
from motius.coarse.export import bvh
from motius.coarse.interaction import bind_socket, orientation, rotation_track
from motius.coarse.kinematics import heading, to_global, tr, vec
from motius.coarse.playback import bake, parts
from motius.coarse.program import sample_track
from motius.coarse.project import project
from scipy.spatial.transform import Rotation
from test_coarse_motion import synthetic


def moving(actor=False, untied=False):
    rig, q, r, program = synthetic(18)
    frame = np.arange(len(r))
    x = rig.positions(q, r)[:, 39]
    if actor:
        x = vec(tr(heading(program.execute()[:, 3])), x - r)
    rot = heading(np.linspace(-0.7, 0.9, len(frame)))
    grip = np.array([0.0, 0.013, 0.03])
    point = np.array([0.15, 0.0, -0.03])
    centre = x + vec(rot, grip - point)
    if not untied:
        program = bind_socket(
            program,
            "Lhand",
            2,
            15,
            np.column_stack((frame, centre)),
            point,
            rotation_track(frame, rot),
            grip=[0.0, 0.0, 0.0, 1.0],
            offset=grip,
        )
        if actor:
            program = replace(
                program, bindings=[dict(program.bindings[0], space="actor")]
            )
    v = program.execute()
    result = project(q, v, rig, program, auto_support=False, floor=False)
    return Animation(program, v, q, result, rig)


@pytest.mark.parametrize("rate", [1, 2, 3, 8])
def test_bake_preserves_knots_and_clock(rate):
    a = moving()
    clip = bake(a, rate)
    n = a.program.frames
    assert clip.fps == 30 * rate
    assert len(clip.local) == (n - 1) * rate + 1
    np.testing.assert_array_equal(clip.times * rate, np.arange(len(clip.local)))
    for field in ("local", "root", "required", "goals"):
        np.testing.assert_array_equal(
            getattr(clip, field)[::rate], getattr(a.final, field)
        )
    windows = list(parts(a, rate, intervals=3))
    for key in (
        "times",
        "local",
        "root",
        "goals",
        "active",
        "pinned",
        "offsets",
        "orientation",
    ):
        joined = np.concatenate([getattr(w, key) for w in windows])
        np.testing.assert_allclose(getattr(clip, key), joined, rtol=0, atol=1.0e-10)
    clip.check(support=True)


@pytest.mark.parametrize("actor", [False, True])
def test_moving_rigid_marker(actor):
    a = moving(actor)
    b = bake(a, 6, intervals=2)
    spec = a.program.bindings[0]
    ids = np.flatnonzero(b.active[:, 0])
    np.testing.assert_array_equal(ids, np.arange(12, 91))
    t = b.times[ids]
    g = to_global(b.local[ids], a.rig.parents)[:, 39]
    wrist = a.rig.positions(b.local[ids], b.root[ids])[:, 39]
    estimated = wrist + vec(g, np.asarray(spec["marker"]))
    expected = sample_track(spec["track"], t) + vec(
        orientation(spec["carrier"], t), np.asarray(spec["point"])
    )
    expected_rot = orientation(spec["orientation"], t)
    if actor:
        yaw = np.interp(t, np.arange(len(a.curves)), a.curves[:, 3])
        expected = b.root[ids] + vec(heading(yaw), expected)
        expected_rot = heading(yaw) @ expected_rot
    np.testing.assert_allclose(estimated, expected, atol=3.0e-6)
    np.testing.assert_allclose(g, expected_rot, atol=2.0e-6)
    assert b.pinned[:, 0].sum() == len(t)


def test_distinct_intervals_do_not_create_contact():
    a = moving()
    spec = a.program.bindings[0]
    a.program = replace(a.program, bindings=[dict(spec, end=7), dict(spec, start=8)])
    b = bake(a, 4)
    assert b.active[28, 0] and b.active[32, 0]
    assert not b.active[29:32].any() and not b.pinned[29:32].any()
    assert not b.active[:8].any() and not b.active[61:].any()


def test_slerp_with_no_constraints():
    a = moving(untied=True)
    b = bake(a, 2, floor=False)
    np.testing.assert_allclose(b.root[1::2], 0.5 * (b.root[::2][:-1] + b.root[2::2]))
    assert not b.active.any()
    q = b.local[::2]
    d = Rotation.from_matrix((q[1:] @ tr(q[:-1])).reshape(-1, 3, 3))
    half = Rotation.from_rotvec(0.5 * d.as_rotvec()).as_matrix().reshape(q[1:].shape)
    np.testing.assert_allclose(b.local[1::2], half @ q[:-1], atol=2.0e-6)
    assert (b.errors()[0] == 0.0).all()


def test_sampled_stance_is_optional_in_check():
    a = moving(untied=True)
    a.final.support[3:6, 2] = True
    a.final.goals[3:6, 2, 0] += 3.0
    x = bake(a, 4)
    assert x.active[:, 2].sum() == 9 and not x.required.any()
    with pytest.raises(ValueError, match="Lfoot"):
        x.check(support=True)


def test_strict_marker_detects_interior_unreachable():
    a = moving()
    spec = a.program.bindings[0]
    track = spec["track"].copy()
    track.insert(8, [7.5, 4, 2, 10])
    # Integer evaluations are unchanged, the new key exists only between them.
    spec = dict(spec, track=track)
    a.program = replace(a.program, bindings=[spec])
    with pytest.raises(ValueError, match="Lhand"):
        bake(a, 2, max_shift=0.02)
    out = bake(a, 2, max_shift=0.02, strict=False)
    assert out.errors()[0][15, 0] > 5.0


def test_export_baked_clock_and_rotations(tmp_path):
    b = bake(moving(), 4)
    f = tmp_path / "upsampled.bvh"
    b.save(f)
    rows = f.read_text().splitlines()
    start = rows.index("MOTION")
    assert rows[start + 1] == f"Frames: {len(b.root)}"
    assert abs(float(rows[start + 2].split()[-1]) * b.fps - 1) < 1.0e-9
    names = [
        s.split()[1] for s in rows[:start] if s.lstrip().startswith(("JOINT ", "ROOT "))
    ]
    v = np.loadtxt(rows[start + 3 :])
    np.testing.assert_allclose(v[:, :3] * 0.01, b.root, atol=6.0e-10)
    index = [b.rig.names.index(k) for k in names]
    q = (
        Rotation.from_euler("ZXY", v[:, 3:].reshape(-1, 3), degrees=True)
        .as_matrix()
        .reshape(b.local.shape)
    )
    np.testing.assert_allclose(q, b.local[:, index], atol=2.0e-6)


@pytest.mark.parametrize("value", [0, False, -1, 0.7, float("inf"), float("nan")])
def test_invalid_clock(value, tmp_path):
    a = moving(untied=True)
    with pytest.raises(ValueError):
        bake(a, value)
    with pytest.raises(ValueError):
        bake(a, 1, intervals=value)
    if value != 0.7:
        with pytest.raises(ValueError):
            bvh(tmp_path / "no.bvh", a.rig, a.final.local, a.final.root, fps=value)


def test_subframe_floor_preserves_the_original_arm_and_fingers():
    a = moving(untied=True)
    q = a.final.local
    q[:] = np.eye(3)
    theta = np.pi / 2 + np.where(np.arange(len(q)) % 2 == 0, -0.45, 0.45)
    q[:, 38] = Rotation.from_euler("x", theta[:, None]).as_matrix()
    a.final.root[:] = [0.0, 0.247, 0.0]
    plain = bake(a, 8, floor=False)
    corrected = bake(a, 8, floor=True, intervals=3)
    assert a.rig.positions(q, a.final.root)[:, :, 1].min() > 0
    assert a.rig.positions(plain.local, plain.root)[:, :, 1].min() < -0.01
    assert a.rig.positions(corrected.local, corrected.root)[:, :, 1].min() > 0
    np.testing.assert_array_equal(corrected.local[::8], q)
    np.testing.assert_array_equal(corrected.local[:, 40:63], plain.local[:, 40:63])
    np.testing.assert_array_equal(corrected.root, plain.root)
    long_block = bake(a, 8, floor=True, intervals=100)
    np.testing.assert_allclose(long_block.local, corrected.local, rtol=0, atol=1.0e-12)


@pytest.mark.parametrize("angle", [False, True])
def test_corrupted_marker_sample(angle):
    clip = bake(moving(), 4)
    if angle:
        clip.orientation[9, 0] = heading(2.0)
    else:
        clip.goals[9, 0, 2] += 0.021
    with pytest.raises(ValueError, match="Lhand"):
        clip.check()
    with pytest.raises(ValueError):
        clip.check(angular=float("nan"))
    with pytest.raises(ValueError):
        clip.check(tolerance=-1.0)
