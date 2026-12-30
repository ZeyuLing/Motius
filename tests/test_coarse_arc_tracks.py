"""Discrete arc control, independent edit clocks, and exact terminal frames."""

import json
from dataclasses import replace

import numpy as np
import pytest
from motius.coarse import _arc_solver as solver
from motius.coarse import arcs, reference
from motius.coarse.api import compile_program, refine
from motius.coarse.duration import set_duration
from motius.coarse.edit import replace_gait, retime
from motius.coarse.interaction import errors, scene
from motius.coarse.kinematics import (
    BASES,
    BENDS,
    BODY73,
    EXTRA73,
    TIPS,
    heading,
    norm,
    to_global,
    tr,
    vec,
)
from motius.coarse.program import Program, observed
from motius.coarse.project import project
from motius.coarse.surface import geometry, touch
from motius.coarse.tempo import apply_clock, instants
from test_coarse_box import carrier
from test_coarse_grasp import hands
from test_coarse_motion import synthetic


def arrange(n=37):
    rig, q, r, _ = synthetic(n)
    q = q.astype(float)
    r = r.astype(float)
    x = rig.positions(q, r)
    c = observed(to_global(q, rig.parents)[:, BODY73], r, rig.body)[:, :21]
    t = np.unique(np.r_[np.arange(0, n, 4), n - 1])
    beats = [[int(i), f"step{i}"] for i in t]
    doc = reference.materialize(c, beats, points=x)
    p = reference.program(doc)
    return rig, q, r, x, c, t, doc, p


def shift(data, step, mode="pose"):
    rows = [
        [i, *[v if v == 255 else v // 64 * 64 + (v + step) % 64 for v in rest]]
        for i, *rest in next(iter(data.values()))
    ]
    return {mode: rows}


@pytest.mark.parametrize("n", [2, 5, 37])
def test_table_and_program_round_trip(n):
    _rig, _q, _r, x, c, t, doc, p = arrange(n)
    assert p.arcs == doc["arcs"] == arcs.measure(x, c, t)
    clean = replace(p, arcs={})
    assert "arcs" not in clean.to_dict()
    assert clean.key_count + len(t) == p.key_count
    np.testing.assert_array_equal(clean.execute(), p.execute())
    for candidate in [p, replace(p.dense(), tracks={})]:
        data = json.loads(json.dumps(candidate.to_dict()))
        other = Program.from_dict(data)
        assert other.arcs == p.arcs
        np.testing.assert_allclose(candidate.execute(), other.execute(), atol=3.0e-6)


def test_discrete_clock_with_interval_corrections():
    _rig, _q, _r, x, c, _t, _doc, _p = arrange()
    input = [[0, "start"], [12, "lift"], [36, "end"]]
    d = reference.materialize(c, input, points=x, bounds=(0.008, 4.0))
    compressed = reference.compact(d)
    assert compressed["arcs"] == d["arcs"] == reference.expand(compressed)["arcs"]
    smooth = reference.smooth(c, compressed)
    adjusted = reference.change_beat(smooth, 1, elapsed=18)
    keys = adjusted["arcs"]["pose"]
    assert [k[0] for k in keys] == [0, 18, 42]
    assert [k[1:] for k in keys] == [k[1:] for k in d["arcs"]["pose"]]
    a = compile_program(adjusted)
    b = reference.program(adjusted)
    assert a.arcs == b.arcs == adjusted["arcs"]
    np.testing.assert_array_equal(a.execute(), b.execute())


def test_codes_do_not_depend_on_world_placement():
    _rig, _q, _r, x, c, t, _doc, p = arrange()
    a = 0.92
    h = heading(np.asarray(a))
    xx = vec(h, x) + [2.0, 3.0, 4.0]
    cc = c.astype(float)
    cc[:, 3] += a
    assert arcs.measure(xx, cc, t) == p.arcs


def test_bend_quantization_and_chart():
    _rig, _q, _, x, c, t, _doc, p = arrange()
    code = np.asarray(p.arcs["pose"])[:, 1:].astype("u1")
    assert np.all(code < 192)
    _ray, _tan, _r, _h, _, angle, _w, active = solver.directions(x, c, t, code)
    assert active.all()
    assert abs(angle).max() <= np.pi / 64 + 1.0e-6


@pytest.mark.parametrize("n", [1, 2, 3, 8, 37])
def test_tip_position_and_frame_fixed(n):
    rig, q, _r, x, c, _t, _, p = arrange(max(2, n))
    q = q[:n]
    c = c[:n]
    x = x[:n]
    if n == 1:
        p = Program(1, np.array([0]), c, arcs=arcs.measure(x, c, np.array([0])))
    p = replace(p, arcs=shift(p.arcs, 5))
    c = p.execute()
    z = project(q, c, rig, replace(p, arcs={}), floor=False)
    a = arcs.apply(z, c, p, rig, floor=False)
    assert a is not z
    assert a.root is z.root and a.goals is z.goals
    other = np.setdiff1d(np.arange(73), BODY73[BENDS])
    before = rig.positions(z.local, z.root)
    after = rig.positions(a.local, a.root)
    np.testing.assert_allclose(after[:, other], before[:, other], atol=2.0e-6)
    np.testing.assert_array_equal(z.local[:, EXTRA73], a.local[:, EXTRA73])
    assert norm(before[:, BODY73[BENDS]] - after[:, BODY73[BENDS]]).max() > 0.001
    tip = BODY73[TIPS]
    np.testing.assert_allclose(
        to_global(z.local, rig.parents)[:, tip],
        to_global(a.local, rig.parents)[:, tip],
        atol=3.0e-6,
    )


def test_mean_free_controls_and_contact_priority():
    rig, q, _r, _x, c, _t, _, p = arrange()
    pattern = shift(p.arcs, 0, "change")
    for i, key in enumerate(pattern["change"]):
        step = int(np.rint(np.sin(i * 0.7) * 4))
        key[1] = 64 * (key[1] // 64) + (key[1] + step) % 64
    other = shift(pattern, 29, "change")
    first = replace(p, arcs=pattern)
    second = replace(p, arcs=other)
    c = p.execute()
    original = project(q, c, rig, replace(p, arcs={}))
    a = project(q, c, rig, first)
    b = project(q, c, rig, second)
    np.testing.assert_allclose(a.local, b.local, atol=1.0e-8)
    assert np.max(abs(a.local - original.local)) > 0.001
    single = replace(p, arcs={"change": pattern["change"][:1]})
    assert arcs.apply(original, c, single, rig) is original
    frozen = project(q, c, rig, first, frozen_upper=True)
    plain = project(q, c, rig, replace(p, arcs={}), frozen_upper=True)
    np.testing.assert_array_equal(frozen.local, plain.local)
    hinted = c.copy()
    hinted[:, 21:33] = 0.2
    assert arcs.apply(original, hinted, p, rig) is original


def test_independent_limb_tracks():
    rig, q, _r, _x, _c, _t, _doc, p = arrange()
    a = shift(p.arcs, 8)
    for key in a["pose"]:
        key[2:] = [255] * 3
    z = project(q, p.execute(), rig, replace(p, arcs={}))
    u = arcs.apply(z, p.execute(), replace(p, arcs=a), rig)
    other = np.setdiff1d(np.arange(73), BODY73[[BASES[0], BENDS[0], TIPS[0]]])
    np.testing.assert_array_equal(z.local[:, other], u.local[:, other])
    assert np.max(abs(z.local - u.local)) > 0.001


def test_no_contact_regression():
    rig, q, _root, p = hands()
    p = replace(p, values=p.values[:, :21], tracks={})
    p = scene(p, [carrier(p)])
    c = p.execute()
    z = project(q, c, rig, p, strict=True)
    x = rig.positions(z.local, z.root)
    p = replace(p, arcs=shift(arcs.measure(x, c, np.arange(0, len(c), 3)), 7))
    u = project(q, c, rig, p, strict=True)
    v, a = errors(u, rig, c, p)
    assert np.max(v) < 0.001 and np.max(a) < np.radians(0.1)
    b = geometry(p)
    y = rig.positions(u.local, u.root)
    box = vec(tr(b.rotation)[:, None], y - b.center[:, None])
    assert not touch(box[:, rig.parents[1:]], box[:, 1:], b.extent).any()
    np.testing.assert_allclose(x[:, BODY73[TIPS]], y[:, BODY73[TIPS]], atol=3.0e-6)


def test_retime_every_clock():
    _rig, _q, _r, _x, _c, _t, _doc, p = arrange()
    p = replace(p, arcs={"pose": [[3, 0, 255, 191, 255], [5, 5, 0, 255, 255]]})
    clock = instants(p)
    assert {3, 5}.issubset(clock)
    assert apply_clock(p, clock, clock * 2).arcs == arcs.clock(p.arcs, lambda k: 2 * k)
    new, _ = retime(p, 73)
    assert new.arcs == arcs.clock(p.arcs, lambda k: 2 * k)
    longer = set_duration(p, 83)
    assert len(longer.arcs["pose"]) == 2 and longer.frames == 83
    bare = replace(p, events=[])
    compressed, _ = retime(bare, 4)
    assert [x[0] for x in compressed.arcs["pose"]] == [1, 2]
    with pytest.raises(ValueError, match="collapsed"):
        retime(bare, 3)
    with pytest.raises(ValueError, match="collapses"):
        arcs.clock(bare.arcs, lambda v: 0)


def test_replace_gait_selects_knees_from_donor():
    _rig, _q, _r, _x, _c, _t, _doc, p = arrange()
    b = replace(p, arcs=shift(p.arcs, 12, "change"))
    ed = replace_gait(p, b)
    assert ed.arcs == arcs.combine(p.arcs, b.arcs)
    assert len(ed.arcs) == 2
    for a, z in zip(ed.arcs["pose"], ed.arcs["change"], strict=True):
        assert a[3:] == [255, 255] and z[1:3] == [255, 255]
        assert a[1:3] != [255, 255] and z[3:] != [255, 255]


def test_no_new_flow_inputs():
    from types import SimpleNamespace

    rig, q, _r, _x, _c, _t, _doc, p = arrange()
    received = []

    def draw(value):
        received.append(value.copy())
        return q.copy()

    sampler = SimpleNamespace(rig=rig, generate=draw)
    a = refine(sampler, replace(p, arcs={}))
    b = refine(sampler, replace(p, arcs=shift(p.arcs, 6)))
    np.testing.assert_array_equal(received[0], received[1])
    np.testing.assert_array_equal(a.raw, b.raw)
    assert np.max(abs(a.final.local - b.final.local)) > 0.01


@pytest.mark.parametrize(
    "a",
    [
        None,
        [],
        {"bad": []},
        {"pose": []},
        {"pose": [[1, 2]]},
        {"pose": [[0, 192, 1, 1, 2]]},
        {"pose": [[0, 255, 1, -1, 0]]},
        {"pose": [[0, True, 1, 1, 2]]},
        {"pose": [[0, 1, 1, 0, 0]] * 2},
        {"pose": [[1000, 1, 1, 1, 1]]},
        {"pose": [[0, 1, 1, 1, 1]], "change": [[2, 1, 1, 1, 1]]},
    ],
)
def test_invalid_stream(a):
    _, _, _, p = synthetic(8)
    with pytest.raises(ValueError):
        replace(p, arcs=a)


def test_authorized_arm_track_precedes_optional_retarget_adjustment(monkeypatch):
    from motius.coarse import arm_posture
    from motius.coarse.edit import resize, retarget

    def fail(*args):
        pytest.fail("do not override arc control")

    rig, q, _r, p = hands()
    p = replace(p, values=p.values[:, :21], tracks={})
    p = scene(p, [carrier(p)])
    c = p.execute()
    z = project(q, c, rig, p, strict=True)
    x = rig.positions(z.local, z.root)
    p = replace(p, arcs=arcs.measure(x, c, np.arange(0, len(c), 3)))
    monkeypatch.setattr(arm_posture, "preserve_flexion", fail)
    target = resize(rig, arm=0.97)
    a, _d = retarget(z, c, p, rig, target, preserve_flexion=True)
    a.check()


def test_terminal_frames_with_single_precision_ancestry():
    rig, q, r, x, _c, _t, _doc, _p = arrange()
    q = q.astype("f").astype(float)
    # Measured levels of accumulated per-joint rounding during FK.
    q[:, 1:5] *= 1.0 + 1.5e-7
    g = to_global(q, rig.parents)
    x = rig.positions(q, r)
    a = np.full((len(q), 4), 0.32)
    out = solver.apply(q, g, x, rig, a, floor=False)
    actual = rig.positions(out, r)
    fixed = np.setdiff1d(np.arange(73), BODY73[BENDS])
    assert np.max(norm(x[:, fixed] - actual[:, fixed])) < 1.0e-10
    assert np.max(norm(x - actual)) > 0.002
    tips = BODY73[TIPS]
    np.testing.assert_allclose(
        to_global(out, rig.parents)[:, tips], g[:, tips], rtol=0.0, atol=1.0e-10
    )
