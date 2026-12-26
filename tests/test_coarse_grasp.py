"""Articulated contact on a synthetic two-handed rig."""

from __future__ import annotations

import numpy as np
import pytest
from test_coarse_motion import synthetic

from motius.coarse.grasp import BASES, close_hands, distances, fit, grasp_shaft
from motius.coarse.kinematics import axis_angle, norm, to_global, tr, unit, vec
from motius.coarse.program import Program
from motius.coarse.project import project


def hands():
    rig, local, root, p = synthetic(25)
    for i, s in ((12, 1), (39, -1)):
        rig.parents[i + 1 : i + 24] = i + np.array(
            [
                0,
                1,
                2,
                3,
                0,
                5,
                6,
                7,
                8,
                5,
                10,
                11,
                12,
                13,
                0,
                15,
                16,
                17,
                18,
                15,
                20,
                21,
                22,
            ]
        )
        off = rig.offsets[i : i + 24]
        off[1:, 2] = (
            np.array(
                [
                    106,
                    47,
                    30,
                    25,
                    3,
                    102,
                    45,
                    26,
                    30,
                    3,
                    94,
                    33,
                    20,
                    25,
                    3,
                    106,
                    44,
                    21,
                    30,
                    2,
                    73,
                    27,
                    26,
                ]
            )
            * 0.001
        )
        off[[5, 10, 15, 20], 0] = np.array([3, 3, 3, 8]) * s * 0.001
        off[[5, 10, 15, 20], 1] = np.array([-10, -9, 9, 10]) * 0.001
    return rig, local, root, p


@pytest.mark.parametrize("joint", ["Lhand", "Rhand"])
@pytest.mark.parametrize("degrees", [0, 31])
def test_fit_digits(joint, degrees):
    rig, local, root, _ = hands()
    w = 12 if joint == "Rhand" else 39
    angle = np.deg2rad(degrees)
    h = fit(rig, joint, 0.015, slant=angle)
    np.testing.assert_allclose(h.gaps.min(-1), 0.0, atol=1e-4)
    local[:, w + 1 : w + 24] = h.rotations
    position = rig.positions(local, root)
    world = to_global(local, rig.parents)[:, w]
    y = position[:, w + BASES[:, None] + np.arange(4)]
    d = vec(world, axis_angle(0, angle)[:, 1])
    c = position[:, w] + vec(world, h.offset)
    gap = distances(y, c[:, None], d[:, None]) - (h.radius + h.pad)
    np.testing.assert_allclose(gap.min(-1), 0.0, atol=1e-4)
    with pytest.raises(ValueError):
        fit(rig, joint, 0.40)


def test_two_hands_keep_constant_socket_transform_and_elbow_lengths():
    rig, local, root, p = hands()
    g = to_global(local, rig.parents)
    orig = rig.positions(local, root)
    a = np.array([[10, 11, 12], [37, 38, 39]])
    arms = orig[:, a]
    x = arms[:, :, 0].mean(1)
    d = unit(arms[:, 1, 0] - arms[:, 0, 0])
    butt = x + np.array([0.0, 0.03, 0.32]) - 0.38 * d
    tip = butt + 1.1 * d
    args = {
        "program": p,
        "rig": rig,
        "start": 0,
        "butt": butt,
        "tip": tip,
        "joints": ["Rhand", "Lhand"],
        "distances_along": [0.21, 0.55],
        "reference": g[:, [12, 39]],
        "arms": arms,
        "slants": [0.15, 0.31],
        "signs": [1.0, 1.0],
    }
    bound, r, h = grasp_shaft(**args)
    q = Program.from_dict(bound.to_dict())
    result = project(local, q.execute(), rig, q, auto_support=False, strict=True)
    grip = to_global(result.local, rig.parents)[:, [12, 39]]
    np.testing.assert_allclose(
        tr(r[:, None]) @ grip, np.broadcast_to(h, grip.shape), atol=1e-4
    )
    pos = rig.positions(result.local, result.root)
    marker = pos[:, [12, 39]] + vec(grip, np.array([b["marker"] for b in q.bindings]))
    np.testing.assert_allclose(
        marker,
        butt[:, None] + d[:, None] * np.array([0.21, 0.55])[None, :, None],
        atol=1e-4,
    )
    length = norm(np.diff(pos[:, a], axis=2))
    np.testing.assert_allclose(length, norm(np.diff(orig[:, a], axis=2)), atol=1e-5)
    with pytest.raises(ValueError):
        project(local, q.execute(), rig, q, frozen_digits=True)
    with pytest.raises(ValueError):
        grasp_shaft(**{**args, "distances_along": [0.3, 0.32]})


def test_partial_grip_blends_before_and_after():
    rig, local, _root, _p = hands()
    v = local.copy()
    g = fit(rig, "Rhand", 0.015)
    b = {
        "joint": "Rhand",
        "start": 9,
        "end": 15,
        "marker": g.offset.tolist(),
        "orientation": [[9, 0, 0, 0, 1]],
        "cylinder_radius": 0.015,
    }
    close_hands(v, rig, [b], transition=4)
    np.testing.assert_array_equal(v[:5], local[:5])
    np.testing.assert_array_equal(v[20:], local[20:])
    np.testing.assert_allclose(
        v[9:16, 13:36], np.repeat(g.rotations[None], 7, axis=0), atol=1e-7
    )
    assert (abs(v[8] - local[8]) > 1.0e-4).any()
    np.testing.assert_array_equal(v[:, 36:], local[:, 36:])
