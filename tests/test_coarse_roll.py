"""Rigid terminal heel release with an unchanged landing onset and world marker."""

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from test_coarse_motion import synthetic

from motius.coarse import anatomy, api
from motius.coarse.adapt import constraints
from motius.coarse.ground import Ground
from motius.coarse.interaction import controls, errors
from motius.coarse.kinematics import BODY73, TIPS, heading, norm, vec
from motius.coarse.program import EFFECTORS, Program, condition, positions
from motius.coarse.project import project
from motius.coarse.roll import roll


def cue(foot="Lfoot", lift=9, last=18):
    i = EFFECTORS.index(foot)
    start = [
        0,
        "plant",
        [0, 80, 0],
        [0] * 6,
        [30, -67, 22],
        [-30, -67, 22],
        [0, -86, 4],
        [0, -86, 4],
    ]
    start[4 + i] = ["!", 10 if i == 2 else -10, 0]
    table = {
        "format": "reach-v1",
        "rows": [
            start,
            [last, "push"] + ["="] * 6,
            [last + 4, "float", "=", "=", "=", "=", [2, -50, 10], [1, -52, 5]],
        ],
        "rolls": [{"joint": foot, "row": 0, "lift": lift, "yaw": 23, "angle": 42}],
    }
    return table


def make(foot="Lfoot", length=0.137, lift=9, last=18):
    rig, q, _, _ = synthetic(last + 5)
    j = EFFECTORS.index(foot)
    rig.offsets[BODY73[TIPS[j] + 1]] = [0, length, 0]
    table = cue(foot, lift, last)
    program = api.compile_program(table, rig=rig)
    return rig, q, table, program


@pytest.mark.parametrize("foot", ["Lfoot", "Rfoot"])
@pytest.mark.parametrize("length", [0.114, 0.137, 0.164])
def test_landing(foot, length):
    rig, _, table, p = make(foot, length)
    q = api.compile_program({"rows": table["rows"], "format": "reach-v1"}, rig=rig)
    assert len(q.bindings) == 1 and len(p.bindings) == 2
    assert q.events == p.events
    np.testing.assert_array_equal(constraints(q)[0], constraints(p)[0])
    i = EFFECTORS.index(foot)
    x = positions(p.execute().astype(float))
    fixed = positions(q.execute().astype(float))
    np.testing.assert_allclose(x[:10, i], fixed[:10, i], rtol=0, atol=2.0e-7)
    h = x[9:19, i, 1]
    assert np.all(np.diff(h) > 0) and h[-1] - h[0] > 0.03
    mask, r, off = controls(p, p.execute())
    assert np.array_equal(np.flatnonzero(mask[:, i]), np.arange(9, 19))
    toe = x[:, i] + vec(r[:, i], off[:, i])
    assert np.max(norm(toe[9:19] - toe[9])) < 1.0e-6
    assert abs(toe[9, 1] - 0.002) < 2.0e-7
    assert abs(np.rad2deg(np.arctan2(*(toe[9] - x[9, i])[::2])) - 23) < 1.0e-4
    c, u, _ = api.execution(p, rig, authored=True, literal=True)
    assert not condition(u)[:, 41:].any()
    assert np.max(norm(positions(c)[:19, i] - x[:19, i])) < 1.0e-6
    v = Program.from_dict(json.loads(json.dumps(p.to_dict())))
    np.testing.assert_array_equal(v.execute(), p.execute())
    assert Ground.departure(v).spans[-1][1] == 18
    with pytest.raises(ValueError, match="ground"):
        api.execution(p, rig, floor=Ground([(0, 12)]))
    assert table == cue(foot)


@pytest.mark.parametrize("foot", ["Lfoot", "Rfoot"])
@pytest.mark.parametrize("facing", [-151, 0, 145])
def test_finite_target(foot, facing):
    rig, q, table, p = make(foot)
    i = EFFECTORS.index(foot)
    table["rolls"][0]["yaw"] = facing
    p = api.compile_program(table, rig=rig)
    c = api.execution(p, rig, authored=True, literal=True)[0]
    # Force angular smoothing to run through the start of the roll.
    q[::2, BODY73[TIPS[i] - 1]] = heading(np.array(2.9))
    f = project(q, c, rig, p, strict=True, auto_support=False)
    err, angle = errors(f, rig, c, p)
    assert np.max(err) < 2.0e-5 and np.max(angle) < 1.0e-5
    y = rig.positions(f.local, f.root)
    pos = y[9:19, BODY73[TIPS[i] + 1]]
    site = p.bindings[-1]["track"][0][1:]
    assert np.max(norm(pos - site)) < 2.0e-5
    assert y[:, BODY73[TIPS[i]] : BODY73[TIPS[i]] + 3, 1].min() > -0.0001
    rig.offsets[BODY73[TIPS[i] + 1]] *= 1.15
    with pytest.raises(ValueError, match="target skeleton"):
        project(q, c, rig, p, strict=True)
    new = api.compile_program(table, rig=rig)
    assert new.bindings[-1]["marker"] != p.bindings[-1]["marker"]


def test_short_roll_and_time_change():
    rig, _, _table, p = make(lift=0)
    assert len(p.bindings) == 1 and p.bindings[0]["start"] == 0
    both = cue("Rfoot")
    both["rows"][0][6] = ["!", 10, 0]
    both["rolls"] += cue("Lfoot")["rolls"]
    adapted = anatomy.program(both, rig, frames=45)
    assert len(adapted.bindings) == 4 and adapted.events == [0, 36, 44]
    assert all(
        b["start"] == 18 and b["end"] == 36
        for b in adapted.bindings
        if b.get("toe_support")
    )
    assert not condition(adapted.execute())[:, 41:].any()


@pytest.mark.parametrize(
    "key,value",
    [
        ("row", 2),
        ("row", True),
        ("joint", "Lhand"),
        ("joint", "Rfoot"),
        ("yaw", True),
        ("yaw", np.nan),
        ("angle", 0),
        ("angle", 75),
        ("angle", 100),
        ("lift", 23),
        ("lift", 18),
        ("lift", -1),
        ("lift", 8.5),
    ],
)
def test_bad_request(key, value):
    rig, _, t, _ = make()
    t["rolls"][0][key] = value
    with pytest.raises(ValueError):
        api.compile_program(t, rig=rig)


def test_non_substitution():
    rig, _, t, p = make()
    assert p.events == [0, 18, 22]
    for update in (
        {"joint": "Lhand"},
        {"space": "actor"},
        {"toe_support": "bad"},
        {"marker": [0.0, 0.0, 0.0]},
        {"track": [[9, 0, 0, 0], [13, 1, 0, 0]]},
    ):
        b = deepcopy(p.bindings)
        b[-1].update(update)
        with pytest.raises(ValueError):
            replace(p, bindings=b)
    with pytest.raises(ValueError):
        roll(p, rig, "Lfoot", 9, 18, lift=10, yaw=2, angle=22)
    with pytest.raises(ValueError):
        roll(p, rig, "Rfoot", 0, 18, lift=10, yaw=2, angle=22)
    t["rows"][0][6] = ["@", 40, 7, 50]
    with pytest.raises(ValueError):
        api.compile_program(t, rig=rig)
    t = cue()
    t["rolls"] *= 2
    with pytest.raises(ValueError):
        api.compile_program(t, rig=rig)
    with pytest.raises(ValueError):
        make(length=0.05)
    with pytest.raises(ValueError):
        api.compile_program(dict(t, rolls=[{}]), rig=rig)
    with pytest.raises(TypeError):
        api.compile_program(dict(t, rolls={}), rig=rig)
