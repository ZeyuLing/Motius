"""Kinematic contracts for cleanup after refinement."""

from dataclasses import replace

import numpy as np
import pytest
from motius.coarse.api import Animation
from motius.coarse.easing import ease
from motius.coarse.interaction import bind_socket, errors
from motius.coarse.kinematics import (
    BODY73,
    TIPS,
    axis_angle,
    from_six,
    norm,
    six,
    to_global,
    to_local,
)
from motius.coarse.program import Program, observed, positions
from motius.coarse.project import Result
from scipy.spatial.transform import Rotation
from test_coarse_motion import synthetic


def impulse(n=32, *, actor=False):
    rig, local, root, _ = synthetic(n)
    # One planted foot and a left wrist held in a rigid grip.
    root = root[:1].astype("d").repeat(n, 0)
    root[:, 1] += 0.16
    g = to_global(local[:1].astype("d"), rig.parents).repeat(n, 0)
    c = observed(g[:, BODY73], root, rig.body)[:, :21]
    prog = Program(n, np.arange(n), c)
    h = g[0, 39]
    point = positions(c)[0, 0]
    marker = np.array([0.012, 0.005, -0.003])
    if actor:
        prog = replace(
            prog,
            bindings=[
                {
                    "joint": "Lhand",
                    "space": "actor",
                    "start": 0,
                    "end": n - 1,
                    "track": [[0, *c[0, 9:12]]],
                }
            ],
        )
    else:
        prog = bind_socket(
            prog,
            "Lhand",
            0,
            n - 1,
            [[0, *(point + h @ marker)]],
            [0.0, 0.0, 0.0],
            grip=Rotation.from_matrix(h).as_quat(),
            offset=marker,
        )
    # An unrequested one-frame extension that changes no planted transform.
    g[n // 2, 69] = axis_angle(0, -0.23) @ g[n // 2, 69]
    y = to_local(g, rig.parents).astype("f")
    goals = positions(c).astype("d")
    required = np.zeros((n, 4), bool)
    required[:, 0] = True
    support = np.zeros_like(required)
    support[:, 3] = True
    xyz = rig.positions(y, root)
    final = Result(
        root, y, goals, required, support, norm(xyz[:, BODY73[TIPS]] - goals)
    )
    final.marker_error, final.angle_error = errors(final, rig, c, prog)
    return Animation(prog, c, y.copy(), final.check(), rig)


@pytest.mark.parametrize("length", [32, 529])
def test_swing_preserves_the_root_and_plants(length):
    src = impulse(length)
    before = src.final
    local = before.local.copy()
    out = ease(src)
    out.final.check()
    assert out.final.residual[:, 2].max() < before.residual[:, 2].max() - 0.0001
    np.testing.assert_array_equal(before.local, local)
    np.testing.assert_array_equal(out.final.root, before.root)
    np.testing.assert_array_equal(out.final.local[:, :68], before.local[:, :68])
    for field in ["required", "support", "goals"]:
        np.testing.assert_array_equal(getattr(before, field), getattr(out.final, field))
    assert out.final.marker_error.max() < 1.0e-6
    np.testing.assert_allclose(np.linalg.det(out.final.local), 1.0, atol=2.0e-6)
    assert out.program is src.program and out.raw is src.raw
    assert not np.shares_memory(out.final.local, src.final.local)


def test_actor_binding_disallows_root_changes():
    src = impulse(actor=True)
    src.curves[:, 2] += 0.002
    out = ease(src, pelvis_mm=6.0)
    np.testing.assert_array_equal(src.final.root, out.final.root)
    np.testing.assert_array_equal(src.final.local[:, :63], out.final.local[:, :63])


@pytest.mark.parametrize("budget", [-0.01, 6.1, np.nan, np.inf, True, "2", None, 1j])
def test_invalid_budget(budget):
    with pytest.raises(ValueError, match="pelvis_mm"):
        ease(impulse(), pelvis_mm=budget)


def test_preserve_explicit_detail_and_short_inputs():
    src = impulse()
    detail = np.pad(src.curves, ((0, 0), (0, 42)))
    detail[:, 29] = 1.0
    detailed = replace(src, curves=detail)
    assert ease(detailed, pelvis_mm=3.0) is detailed
    short = impulse(4)
    assert ease(short) is short


def test_no_op_if_all_feet_locked():
    src = impulse()
    src.final.support[:, 2] = True
    assert ease(src) is src


def test_reject_invalid_input():
    src = impulse()
    with pytest.raises(ValueError, match="match"):
        ease(replace(src, curves=src.curves[1:]))
    src.final.local[3, 4, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ease(src)


def planted_bump(n=23, *, actor=False):
    # A single erroneous forward displacement with the chest, feet and wrists
    # stationary. Construct the sagittal two-link solution independently.
    anim = impulse(n)
    rig = anim.rig
    u = anim.final
    root = u.root.copy()
    g = to_global(u.local[:1].astype(float), rig.parents).repeat(n, axis=0)
    # Avoid amplifying float32 roundoff by repeatedly changing frames.
    g = from_six(six(g))
    t = n // 2
    length = float(rig.offsets[64, 2])
    mean = 0.55
    arc = 0.122
    for hip in (63, 68):
        g[:, hip] = axis_angle(0, np.pi / 2 - mean - arc)
        g[:, hip + 1] = axis_angle(0, np.pi / 2 - mean + arc)
    c = observed(g[:, BODY73], root, rig.body)[:, :21]
    p = Program(n, np.arange(n), c)
    targets = positions(c).astype("d")
    for j, (wrist, index) in enumerate([("Lhand", 39), ("Rhand", 12)]):
        if j == 0 and actor:
            p = replace(
                p,
                bindings=[
                    {
                        "joint": "Lhand",
                        "space": "actor",
                        "start": 0,
                        "end": n - 1,
                        "track": [[0, *c[0, 9:12]]],
                    }
                ],
            )
            continue
        anchor = np.array([0.015, 0.002, -0.001])
        h = g[0, index]
        p = bind_socket(
            p,
            wrist,
            0,
            n - 1,
            [[0, *(targets[0, j] + h @ anchor)]],
            [0.0, 0.0, 0.0],
            grip=Rotation.from_matrix(h).as_quat(),
            offset=anchor,
        )
    pivot = axis_angle(0, np.array(-0.017, dtype="d"))
    spine = np.array([0.0, -sum(rig.offsets[2:5, 2]), 0.0])
    d = pivot @ spine - spine
    root[t] += d
    g[t, 1:4] = pivot @ g[t, 1:4]
    z = 2.0 * length * np.cos(arc) * np.sin(mean) - d[2]
    down = 2.0 * length * np.cos(arc) * np.cos(mean) + d[1]
    theta = np.arctan2(z, down)
    bend = np.arccos(np.hypot(z, down) / (2.0 * length))
    for hip in (63, 68):
        g[t, hip] = axis_angle(0, np.pi / 2 - theta - bend)
        g[t, hip + 1] = axis_angle(0, np.pi / 2 - theta + bend)
    q = to_local(g, rig.parents).astype("f")
    x = rig.positions(q.astype(float), root)
    mask = np.zeros((n, 4), bool)
    mask[:, :2] = True
    out = Result(root, q, targets, mask, ~mask, norm(x[:, BODY73[TIPS]] - targets))
    out.marker_error, out.angle_error = errors(out, rig, c, p)
    assert out.residual.max() < 2.0e-6
    return Animation(p, c, q.copy(), out.check(), rig)


@pytest.mark.parametrize("budget", [1.0, 6.0])
def test_pelvis_pivots_only_around_stationary_chest(budget):
    src = planted_bump()
    assert ease(src) is src
    out = ease(src, pelvis_mm=budget)
    lock = np.r_[4:63, 65:68, 70:73]
    a, b = src.final, out.final.check()
    shift = 1000.0 * norm(b.root - a.root)
    assert 0.1 < shift.max() <= budget
    assert (
        norm(b.root - src.curves[:, :3]).max() < norm(a.root - src.curves[:, :3]).max()
    )
    np.testing.assert_array_equal(a.local[:, 0], b.local[:, 0])
    np.testing.assert_array_equal(a.local[:, 5:63], b.local[:, 5:63])

    def forward(u):
        return (
            src.rig.positions(u.local.astype(float), u.root)[:, lock],
            to_global(u.local.astype(float), src.rig.parents)[:, lock],
        )

    for before, after in zip(forward(a), forward(b), strict=True):
        np.testing.assert_allclose(before, after, atol=2.0e-6, rtol=0.0)
    assert b.marker_error.max() < 2.0e-6 and b.angle_error.max() < 2.0e-6
    np.testing.assert_allclose(np.linalg.det(b.local), 1.0, atol=2.0e-6)


def test_actor_contact_blocks_planted_pelvis_solve():
    a = planted_bump(actor=True)
    assert ease(a, pelvis_mm=6.0) is a


@pytest.mark.parametrize("kind", ["box", "shaft"])
def test_reject_colliding_candidates(kind):
    from motius.coarse.easing import _collision

    a = impulse()
    u = a.final
    x = a.rig.positions(u.local, u.root)
    n = len(x)

    def place(origin):
        p = replace(a.program, bindings=[])
        track = [[0, *origin]]
        if kind == "box":
            return bind_socket(
                p,
                "Lhand",
                0,
                n - 1,
                track,
                [0.1, 0, 0],
                grip=[0, 0, 0, 1],
                offset=[-0.01, 0, 0],
                box=[0.2, 0.2, 0.2],
            )
        for j, z in zip(("Lhand", "Rhand"), (0.05, 0.3), strict=True):
            p = bind_socket(
                p, j, 0, n - 1, track, [0.0, 0.0, z], grip=[0.0, 0.0, 0.0, 1.0]
            )
        return replace(
            p,
            bindings=[
                {**b, "shaft_length": 0.5, "head_radius": 0.09, "cylinder_radius": 0.02}
                for b in p.bindings
            ],
        )

    assert _collision(place(x[0, 69]), a.rig, x)
    assert not _collision(place([5.0, 5.0, 5.0]), a.rig, x)
