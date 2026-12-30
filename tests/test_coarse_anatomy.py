"""Normalized limb keys, absolute contact timing and strict measurement."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from motius.coarse import anatomy
from motius.coarse.adapt import constraints
from motius.coarse.api import compile_program, execution, load_program, refine
from motius.coarse.kinematics import BENDS, BODY73, TIPS, Rig, norm, to_global
from motius.coarse.palm import bind_palms
from motius.coarse.program import Program, condition, observed, positions
from test_coarse_motion import synthetic


def human(n=31):
    rig, q, r, _ = synthetic(n)
    q = q.astype(float)
    return (
        rig,
        q,
        r.astype(float),
        observed(to_global(q, rig.parents)[:, BODY73], r, rig.body)[:, :21],
    )


def draft():
    return {
        "rows": [
            [
                0,
                "ready",
                [0, 81, 0],
                [0, 0, 0, 0, 0, 0],
                [0, -89, 0],
                [0, -90, 0],
                ["!", 12, 0],
                ["!", -12, 0],
            ],
            [
                9,
                "pivot",
                [0, 74, 8],
                [104, 8, 31, 1, 10, 3],
                "=",
                [0, 0, 100],
                "=",
                [-4, -78, -50],
            ],
            [
                30,
                "cross",
                [10, 75, 17],
                [356, 3, -6, 0, 0, 0],
                ["@", 31, 79, 55],
                "=",
                "=",
                ["!", -12, 0],
            ],
        ]
    }


def test_world_contact_and_free_repetition():
    rig, *_ = human()
    table = draft()
    p = anatomy.program(table, rig)
    c = p.execute().astype(float)
    x = positions(c)
    assert p.frames == 31 and p.events == [0, 9, 30]
    np.testing.assert_allclose(x[:, 2] - [0.12, 0.07, 0.0], 0, atol=1.0e-6)
    np.testing.assert_allclose(x[-1, 0], [0.31, 0.79, 0.55], atol=1.0e-6)
    m, a = constraints(p)
    assert m[:, 2].all() and not a.any() and m[:, 0].sum() == 1
    assert np.isclose(np.rad2deg(c[-1, 3]), 356.0)
    local = anatomy.basis(c, rig).local(x)
    np.testing.assert_allclose(local[[0, 9], 0], [[0, -0.89, 0]] * 2, atol=1.0e-6)
    np.testing.assert_allclose(local[[9, 30], 1], [[0, 0, 1]] * 2, atol=1.0e-6)
    assert np.linalg.norm(x[9, 0] - x[0, 0]) > 0.02
    assert np.array_equal(
        c, Program.from_dict(json.loads(json.dumps(p.to_dict()))).execute()
    )


def test_same_free_key_other_proportions():
    rig, *_ = human()
    b = rig.offsets.copy()
    b[BODY73[BENDS[:2]]] *= 1.36
    b[BODY73[TIPS[2:]]] *= 0.81
    second = Rig(rig.names, rig.parents, b)
    a, c = [anatomy.program(draft(), r).execute().astype(float) for r in (rig, second)]
    assert np.max(norm(positions(a) - positions(c))) > 0.01
    for y, r in zip([a, c], [rig, second], strict=True):
        u = anatomy.basis(y, r).local(positions(y))
        np.testing.assert_allclose(u[9, 1], [0, 0, 1], atol=1.0e-6)
    np.testing.assert_allclose(positions(a)[:, 2], positions(c)[:, 2], atol=1.0e-6)


def test_draft_control_shape_and_draw():
    rig, q, _, _ = human()
    t = draft()
    t["rows"][0][-2:] = [[0, -87, 0], [0, -87, 0]]
    t["rows"][-1][-1] = [0, -74, -21]
    t["rows"][-1][4] = [0, -49, 35]
    p = anatomy.program(t, rig)

    def generate(c):
        v = condition(c)
        assert v.shape == (31, 83) and np.isfinite(v).all() and not v[:, 41:].any()
        return q.copy()

    a = refine(
        SimpleNamespace(rig=rig, generate=generate), p, authored=True, literal=True
    )
    assert a.final.local.shape == (31, 73, 3, 3) and np.isfinite(a.final.local).all()


def test_loader_explicit_format(tmp_path):
    rig, *_ = human()
    table = dict(format="reach-v1", **draft())
    old = deepcopy(table)
    f = tmp_path / "reach.json"
    f.write_text(json.dumps(table))
    p = load_program(f, rig=rig)
    np.testing.assert_array_equal(p.execute(), anatomy.program(table, rig).execute())
    assert old == table
    with pytest.raises(ValueError):
        compile_program(table)
    with pytest.raises(ValueError):
        compile_program(table, palms="plant", rig=rig)


def test_short_pad_is_explicit():
    rig, *_ = human()
    table = draft()
    table["rows"][1][4] = ["!", 12, 8]
    a = anatomy.program(table, rig)
    b = anatomy.program(table, rig, palms=False)
    pads = [b for b in a.bindings if b.get("palm_support")]
    assert len(pads) == 1 and pads[0]["start"] == pads[0]["end"] == 9
    assert pads[0]["track"][0][2] == 0.0 and "marker" in pads[0]
    assert all("marker" not in socket for socket in b.bindings)
    c, stage, _ = execution(a, rig, authored=True, literal=True)
    assert np.isfinite(c).all() and not condition(stage)[:, 41:].any()
    from dataclasses import replace

    unlabeled = replace(b, bindings=[])
    assert not bind_palms(unlabeled, [["Lhand", 9, 9]]).bindings
    with pytest.raises(ValueError):
        bind_palms(unlabeled, [], minimum=False)


def test_support_edges_measured_without_rounding():
    rig, q, r, c = human()
    mask = np.zeros((len(c), 4), bool)
    mask[3:11, 3] = True
    mask[21, 3] = True
    c[3:11, 18:21] = [0.100371, 0.07231, -0.00428]
    d = anatomy.measure(
        c,
        [0, 7, 30],
        ["depart", "mark", "return"],
        rig,
        support=mask,
        points=rig.positions(q, r),
    )
    assert d["format"] == "reach-v1"
    times = [u[0] for u in d["rows"]]
    assert times == [0, 3, 7, 10, 21, 30] and d["rows"][2][1] == "mark"
    assert times == [u[0] for u in d["arcs"]["pose"]]
    p = compile_program(d, rig=rig)
    w, _ = constraints(p)
    assert np.array_equal(w, mask)
    np.testing.assert_allclose(
        positions(p.execute())[mask], positions(c)[mask], atol=5.0e-7
    )
    c[5, 18] += 0.01
    with pytest.raises(ValueError, match="moving"):
        anatomy.measure(c, [0, 30], ["a", "b"], rig, support=mask)


def test_scene_socket_does_not_infer_a_world_target():
    rig, *_ = human()
    obj = {
        "translation": [[0, 0.1, 0.8, 0.3], [30, 0.4, 0.9, 0.9]],
        "grips": [{"joint": "Rhand", "start": 0, "end": 30, "point": [0, 0, 0]}],
    }
    table = dict(**draft(), objects=[obj])
    p = anatomy.program(table, rig)
    np.testing.assert_allclose(
        positions(p.execute())[[0, 30], 1],
        [[0.1, 0.8, 0.3], [0.4, 0.9, 0.9]],
        atol=1.0e-6,
    )
    with pytest.raises(ValueError):
        anatomy.program(table, rig, frames=12)


@pytest.mark.parametrize("n", [3, 9, 39, 253])
def test_arcs_retime_without_interpolating_bytes(n):
    rig, *_ = human()
    arc = {"pose": [[0, 1, 2, 3, 4], [9, 5, 6, 255, 8], [30, 9, 10, 11, 12]]}
    p = anatomy.program(dict(**draft(), arcs=arc), rig, frames=n)
    assert p.frames == n
    assert p.events == [u[0] for u in p.arcs["pose"]]
    assert [u[1:] for u in p.arcs["pose"]] == [u[1:] for u in arc["pose"]]
    assert constraints(p)[0][:, 2].all()


def test_measure_on_dense_actual_frames():
    rig, _, _, c = human()
    times = np.arange(len(c))
    d = anatomy.measure(c, times, [str(k) for k in times], rig, precision=1.0e-4)
    p = anatomy.program(d, rig, limit=False)
    np.testing.assert_allclose(
        positions(p.execute()), positions(c), atol=6.0e-6, rtol=0.0
    )


@pytest.mark.parametrize("time", [[], [1], [0, 0], [0, 7, 6], [0, 3.5], [False, True]])
def test_bad_timing(time):
    with pytest.raises(ValueError):
        anatomy._timing(time, None)


@pytest.mark.parametrize("n", [0, True, -1, 2.5, 2])
def test_no_event_collisions(n):
    with pytest.raises(ValueError):
        anatomy.program(draft(), human()[0], frames=n)


@pytest.mark.parametrize(
    "col,value",
    [
        (2, "="),
        (4, "="),
        (5, ["!", 1]),
        (5, ["@", 1, 2]),
        (4, [1.0, np.nan, 1]),
        (5, [True, 2, 3]),
        (0, False),
        (1, " "),
    ],
)
def test_invalid_keys(col, value):
    d = draft()
    d["rows"][0][col] = value
    with pytest.raises(ValueError):
        anatomy.program(d, human()[0])


def test_parse_is_strict_and_repairs_are_auditable():
    text = json.dumps(draft()).replace("-89", "−89").replace("-90", "-ninety")
    with pytest.raises(ValueError):
        anatomy.parse(text)
    d, fix = anatomy.parse(text, repair=True)
    assert d == draft() and len(fix) == 2
    with pytest.raises(ValueError):
        anatomy.parse(text.replace("[9,", "[nine,"), repair=True)
    with pytest.raises(ValueError):
        anatomy.parse('{"rows":[],"rows":[]}')


def test_limit_keeps_declared_world_positions():
    t = draft()
    t["rows"][0][4] = [140, 0, 0]
    rig, *_ = human()
    c = anatomy.program(t, rig).execute().astype(float)
    fingers = positions(c)
    np.testing.assert_allclose(
        norm(anatomy.basis(c, rig).local(fingers)[0, 0]), 1.0, atol=2.0e-6
    )
    np.testing.assert_allclose(fingers[-1, 0], [0.31, 0.79, 0.55], atol=2.0e-6)
