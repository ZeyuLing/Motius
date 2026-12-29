"""Check the one-program edit path, free joints, contradictory bindings and exact layers."""

import json
from dataclasses import replace

import numpy as np
import pytest
from motius.coarse.inherit import (
    TRACKS,
    add_upper,
    carry_pose,
    lock_performance,
    replace_gait,
    select_detail,
    upper_values,
)
from motius.coarse.kinematics import (
    BODY73,
    angles,
    axis_angle,
    from_six,
    heading,
    norm,
    to_global,
    tr,
    trunk,
    vec,
)
from motius.coarse.program import Program, condition, observed
from test_coarse_motion import synthetic


def data(n=61):
    rig, local, root, _ = synthetic(max(n, 8))
    upper = local[:n].astype("d")
    walk = upper.copy()
    t = np.linspace(0, 1, n)
    upper[:, 38] = upper[:, 38] @ axis_angle(1, 1.8 * np.sin(12 * t))
    upper[:, 40] = upper[:, 40] @ axis_angle(0, t)
    upper[:, 0] = trunk(-t, 0.12 * np.cos(t), 0.1 * t)
    walk[:, 0] = trunk(1.3 * t, 0.12 + 0.03 * np.sin(t), -0.08 * t)

    def as_program(q, pos):
        value = observed(to_global(q[:, BODY73]), pos, rig.body)
        return Program(n, np.arange(n), value[:, :21], events=[n // 2])

    return (
        rig,
        upper,
        walk,
        as_program(upper, root[:n]),
        as_program(walk, root[:n] + np.stack([t * t, 0 * t, t], -1)),
    )


@pytest.mark.parametrize("n", [1, 2, 61, 181])
def test_rewrite_gait_and_add_sparse_keys(n):
    rig, q, _w, src, path = data(n)
    c = src.execute()
    gait = path.execute()
    p = replace_gait(src, path, rig, events=[n - 1])
    b = p.execute()
    assert set(p.events) == {n // 2, n - 1}
    np.testing.assert_array_equal(
        b[:, [*range(4), 6, 8, *range(15, 21)]],
        gait[:, [*range(4), 6, 8, *range(15, 21)]],
    )
    np.testing.assert_array_equal(b[:, [4, 5, 7]], c[:, [4, 5, 7]])

    def anchored(x):
        m = trunk(np.zeros(n), x[:, 6], x[:, 8]) @ rig.body[1]
        return x[:, 9:15].reshape(n, 2, 3) - m[:, None]

    np.testing.assert_allclose(anchored(c), anchored(b), atol=2e-7)
    prior = json.dumps(p.to_dict())
    detail = add_upper(p, c, q, rig)
    assert prior == json.dumps(p.to_dict())
    assert set(detail.tracks) == set(TRACKS)
    v = detail.execute()
    np.testing.assert_array_equal(condition(v)[:, :41], condition(b)[:, :41])
    x = Program.from_dict(json.loads(json.dumps(detail.to_dict()))).execute()
    np.testing.assert_allclose(x, v, atol=2.0e-6)
    u = upper_values(q, c[:, 3], rig, b[:, 9:12] - c[:, 9:12])
    xyz = (x[:, 21:27] - u[:, :6]).reshape(n, 2, 3)
    assert np.max(norm(xyz)) <= 0.015001
    a, b = [from_six(z.reshape(-1, 3, 6)) for z in (u[:, 6:], x[:, 33:51])]
    angle = np.rad2deg(
        np.arccos(np.clip(((tr(a) @ b).trace(axis1=-1, axis2=-2) - 1) * 0.5, -1, 1))
    )
    assert angle.max() <= 7.501
    assert norm(xyz[p.events]).max() < 1e-6
    for k in TRACKS:
        assert set(p.events) <= set(np.asarray(detail.tracks[k])[:, 0])
    np.testing.assert_array_equal(src.execute(), c)
    np.testing.assert_array_equal(path.execute(), gait)


def test_explicit_detail_and_poles_take_priority():
    rig, q, _, s, p = data()
    track = [[0, 0.1, 0.2, 0.3]]
    axes = [[0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]]
    u = replace(
        s,
        values=np.pad(s.values, ((0, 0), (0, 42))),
        tracks={"Lpole": track, "Relbow": track, "headAxis": axes},
    )
    e = replace_gait(u, p, rig)
    y = add_upper(e, u.execute(), q, rig)
    assert "Lelbow" not in y.tracks and "Relbow" not in y.tracks
    assert y.tracks["Lpole"] == track
    np.testing.assert_allclose(y.execute()[:, 33:39], u.execute()[:, 33:39])
    np.testing.assert_allclose(y.execute()[:, 24:27], e.execute()[:, 24:27])
    y.tracks["Lpole"][0][1] = 999.0
    assert u.tracks["Lpole"] == e.tracks["Lpole"]


def test_bound_feet_and_conflicts():
    rig, q, w, s, g = data()
    foot = {"joint": "Lfoot", "start": 2, "end": 4, "track": [[2, 0.12, 0.10, 0.30]]}
    palm = dict(foot, joint="Lhand")
    leg = replace(g, bindings=[foot])
    p = replace_gait(s, leg, rig)
    assert p.bindings == [foot] and p.bindings[0] is not foot
    np.testing.assert_array_equal(leg.execute()[:, 15:21], p.execute()[:, 15:21])
    with pytest.raises(ValueError, match="binding"):
        replace_gait(replace(s, bindings=[palm]), g, rig)
    with pytest.raises(ValueError, match="binding"):
        replace_gait(s, replace(g, bindings=[palm]), rig)
    with pytest.raises(ValueError, match="bound hands"):
        lock_performance(q, w, replace(p, bindings=[palm]), rig)
    with pytest.raises(ValueError, match="Retime"):
        replace_gait(s, data(21)[-1], rig)
    changed = p.execute()
    changed[:, 9] += 0.05
    with pytest.raises(ValueError, match="arm gesture"):
        add_upper(Program(len(q), np.arange(len(q)), changed), s.execute(), q, rig)


@pytest.mark.parametrize("share", [0.0, 0.5, 1.0])
def test_locked_global_performance(share):
    rig, q, w, source, walk = data()
    out = carry_pose(q, w, share=share)
    a, b, c = [to_global(v, rig.parents) for v in (q, w, out)]
    dy = angles(w[:, 0])[0] - angles(q[:, 0])[0]
    np.testing.assert_allclose(
        c[:, 1:63], heading(dy)[:, None] @ a[:, 1:63], atol=1.0e-6
    )
    np.testing.assert_allclose(c[:, 63:], b[:, 63:], atol=1.0e-6)
    if share == 0:
        np.testing.assert_array_equal(out[:, 63:], w[:, 63:])
        np.testing.assert_array_equal(out[:, 0], w[:, 0])
    np.testing.assert_array_equal(out[:, 2:63], q[:, 2:63])
    x, y = [rig.positions(v, np.zeros((len(q), 3))) for v in (q, out)]
    pos = vec(heading(dy)[:, None], x[:, 1:63] - x[:, 1:2])
    np.testing.assert_allclose(y[:, 1:63] - y[:, 1:2], pos, atol=1.0e-6)
    if share == 0.5:
        p = replace_gait(source, walk, rig)
        result = lock_performance(q, w, p, rig, share=share)
        np.testing.assert_array_equal(result.local[:, :63], out[:, :63])


def test_bad_timings_or_axes():
    rig, q, w, src, _gait = data()
    val = upper_values(q, src.execute()[:, 3], rig, np.zeros((len(q), 3)))
    for bad in [[-1], [2.5], [True], [len(q)]]:
        with pytest.raises(ValueError):
            select_detail(val, bad)
    assert {3, 18} <= set(select_detail(val, iter([3, 18])))
    for kwargs in [{"angle": 0}, {"angle": 181}, {"distance": np.inf}]:
        with pytest.raises(ValueError):
            select_detail(val, **kwargs)
    with pytest.raises(ValueError):
        select_detail(val * 0)
    with pytest.raises(ValueError):
        carry_pose(q, w[:-1])
    with pytest.raises(ValueError):
        carry_pose(q, w, share=1.1)
    with pytest.raises(ValueError):
        upper_values(q, src.execute()[:, 3], rig, np.zeros(3))
