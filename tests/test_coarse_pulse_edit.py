"""A sparse count change, conflict checks and the final FK clock."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_coarse_handheld import series
from test_coarse_pulse import gesture

from motius.coarse.api import Animation, compile_program
from motius.coarse.events import elapsed
from motius.coarse.grasp import hand
from motius.coarse.keyframes import decode
from motius.coarse.kinematics import BODY73, TIPS, axis_angle, norm, to_global, to_local
from motius.coarse.native import Recipe, digest, template
from motius.coarse.program import CORE_TRACKS, Program, observed
from motius.coarse.project import Result
from motius.coarse.pulse_edit import (
    _arc_box,
    _arc_point,
    compile_phrase,
    confirm,
    phrase,
)


@pytest.mark.parametrize(
    "side,axis,count,change,first",
    [(4, 0, 7, 5, 1), (5, 0, 5, 7, -1), (4, 1, 10, 5, 1), (5, 2, 6, 4, 1)],
)
def test_count_clock_and_direction(side, axis, count, change, first):
    data, cue = gesture(side, axis, count)
    original = compile_phrase(data, cue)
    before = original.program.execute()
    doc, t = elapsed(data, cue["pulse"], meter=True)
    v = compile_program(decode(doc), palms="plant")
    np.testing.assert_array_equal(original.turns, t[cue["pulse"]["rows"]])
    np.testing.assert_array_equal(before[original.turns], v.execute()[original.turns])
    edit = compile_phrase(data, cue, count=change, first=first)
    other = edit.program.execute()
    assert edit.wrist == ("Lhand" if side == 4 else "Rhand") and edit.axis == axis
    assert len(edit.turns) == change + 1 and len(before) == len(other)
    np.testing.assert_array_equal(edit.turns[[0, -1]], original.turns[[0, -1]])
    col = 9 if side == 4 else 12
    rest = np.delete(np.arange(21), np.arange(col, col + 3))
    np.testing.assert_array_equal(other[:, rest], before[:, rest])
    np.testing.assert_array_equal(
        other, Program.from_dict(edit.program.to_dict()).execute()
    )
    dx = np.diff(other[edit.turns, col + axis])
    assert np.all(dx[1:] * dx[:-1] < 0) and np.sign(dx[0]) == first


def test_boundary_preserves_other_tracks_and_the_source_clock():
    data, cue = gesture(4, 1, 6)
    data["rows"] = data["rows"][2:-2]
    data["rows"][0][0] = 0
    cue["pulse"]["rows"] = list(range(7))
    raw = compile_phrase(data, cue)
    a = compile_phrase(data, cue, extend=True)
    b = compile_phrase(data, cue, count=4, extend=True)
    assert a.offset == b.offset > 0 and raw.offset == 0
    assert a.program.frames == b.program.frames > raw.program.frames
    assert raw.turns[0] == 0 and raw.turns[-1] == raw.program.frames - 1
    np.testing.assert_array_equal(raw.turns + a.offset, a.turns)
    np.testing.assert_array_equal(
        a.program.execute()[a.turns], raw.program.execute()[raw.turns]
    )
    np.testing.assert_array_equal(
        a.program.execute()[:, :9], b.program.execute()[:, :9]
    )
    assert b.turns[-1] - b.turns[0] == 36


def test_pulse_refuses_bad_clock_bindings_layers_and_ambiguous_input():
    data, cue = gesture(4, 0)
    z = compile_phrase(data, cue)
    p, t = z.program, z.turns
    for v in (None, {}, {"pulse": None}, dict(cue, box={})):
        with pytest.raises(ValueError):
            compile_phrase(data, v)
    for f in (-1, 1.3, 0, True):
        with pytest.raises(ValueError):
            phrase(p, t, count=f)
    for opts in ({"first": 0}, {"first": True}, {"count": 30}, {"extend": 1}):
        with pytest.raises(ValueError):
            phrase(p, t, **opts)
    for bad in (
        t[:3],
        t.astype(float),
        [0, 1, 2, 3],
        [0, 5, 9, p.frames],
        [1, 6, 6, 9],
    ):
        with pytest.raises(ValueError):
            phrase(p, bad)
    for bad in (
        replace(
            p,
            bindings=[
                {"start": 0, "end": 1, "joint": "Lhand", "track": [[0, 0.2, 0.7, 0.1]]}
            ],
        ),
        Program.independent(p.frames, {**p.tracks, "Lpole": [[0, 1, 0, 0]]}),
        Program.independent(p.frames, {**p.tracks, "Lhand": [[0, 1, 0, 0]]}),
    ):
        with pytest.raises(ValueError):
            phrase(bad, t)


def example(joint):
    p, q, r, rig, _, t = series(joint)
    w, _ = hand(joint)
    world = to_global(q, rig.parents)
    world[:, w - 2] = world[:, w - 2] @ axis_angle(0, 0.38)
    world[:, w - 1] = world[:, w - 1] @ axis_angle(0, -0.36)
    local = to_local(world, rig.parents)
    c = observed(world[:, BODY73], r, rig.body)
    times = np.arange(len(q))
    p = Program.independent(
        len(q),
        {
            k: np.column_stack([times, c[:, i * 3 : i * 3 + 3]])
            for i, k in enumerate(CORE_TRACKS)
        },
    )
    plan = phrase(p, t)
    targets = rig.positions(local, r)[:, BODY73[TIPS]]
    empty = np.zeros(targets.shape[:2], bool)
    result = Result(r, local, targets, empty, empty, np.zeros(empty.shape))
    return plan, result, rig, w


@pytest.mark.parametrize("joint", ["Lhand", "Rhand"])
def test_final_fk_restores_missed_peak_without_touching_the_other_channels(joint):
    z, base, rig, w = example(joint)
    assert confirm(z, base, rig) is base
    frame = z.turns[1]
    local = base.local.copy()
    local[frame - 1, w - 2 : w + 1] = local[frame, w - 2 : w + 1]
    xyz = rig.positions(local, base.root)
    fail = replace(base, local=local, residual=norm(xyz[:, BODY73[TIPS]] - base.goals))
    fixed = confirm(z, fail, rig)
    assert fixed is not fail and confirm(z, fixed, rig) is fixed
    kept = np.delete(np.arange(73), [w - 2, w - 1, w])
    np.testing.assert_array_equal(fixed.local[:, kept], local[:, kept])
    np.testing.assert_array_equal(fixed.root, base.root)
    np.testing.assert_allclose(
        to_global(fixed.local, rig.parents)[:, w],
        to_global(local, rig.parents)[:, w],
        atol=1e-6,
    )
    assert np.max(fixed.residual) < np.max(fail.residual)
    locked = replace(fail, support=np.ones_like(fail.support))
    with pytest.raises(ValueError):
        confirm(z, locked, rig)


def test_arc_projects_to_spherical_cap_without_changing_radius():
    rng = np.random.default_rng(87)
    v = rng.normal(size=(300, 3))
    w = rng.normal(size=v.shape)
    u = rng.normal(size=v.shape)
    u /= norm(u)[:, None]
    lo, hi = _arc_box(v, w, u)
    for shift in (lo, hi, (lo + hi) / 2):
        x = _arc_point(v, w, u, shift)
        np.testing.assert_allclose(norm(x), norm(v), atol=1.0e-7)
        np.testing.assert_allclose(((x - v) * u).sum(-1), shift, atol=1.0e-7)
        assert np.max(norm(x - w) - norm(v - w)) < 1.0e-7


def test_timed_run_and_replay(monkeypatch):
    from motius.coarse import native

    data, cue = gesture(4, 0, 4)
    a = json.dumps(data)
    b = json.dumps(cue)
    rec = Recipe("writer", notation="timed", annotator="clock")
    assert (
        digest(template("timed"))
        == "2e5f2ee1f2cea9844aabe08bc561cca0716d088e88a75086c8c38564d67c722c"
    )
    _plan, base, rig, _w = example("Lhand")
    p, repair = rec.compile(a, annotation=b, rig=rig)
    assert p.to_dict() == compile_phrase(data, cue, extend=True).program.to_dict()
    capture = []

    def dummy(edit, final, subject):
        capture.append(edit)
        assert final is base and subject is rig
        return final

    monkeypatch.setattr(
        native,
        "refine",
        lambda s, p, **kw: Animation(p, p.execute(), base.local, base, rig),
    )
    monkeypatch.setattr("motius.coarse.pulse_edit.confirm", dummy)
    out, meta = rec.run(
        "wave", lambda _: a, SimpleNamespace(rig=rig), annotate=lambda _: b
    )
    assert len(capture) == 1 and meta["pulse"]["turns"] == capture[0].turns.tolist()
    assert meta["repair_at"] == repair and out.program.to_dict() == p.to_dict()
