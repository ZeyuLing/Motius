"""An explicit total, independent body tracks and geometry have separate invariants."""

import copy
import json

import numpy as np
import pytest
from test_coarse_grasp import hands
from test_coarse_keyframes import phrase

from motius.coarse.api import compile_program
from motius.coarse.edit import compose, replace_gait
from motius.coarse.events import elapsed
from motius.coarse.fixed import elapsed_rows, recover, request
from motius.coarse.native import Recipe, build, digest, jobs, lines
from motius.coarse.shaft_clearance import _swivel, segments


def keys():
    raw = phrase()
    rows = raw["keys"] = raw.pop("rows")
    rows[2][0] = 19
    rows[-1][0] = 62
    return raw


def test_absolute_roundtrip_and_clock_recovery():
    a = keys()
    original = copy.deepcopy(a)
    assert elapsed_rows(a, 62) == phrase()
    assert a == original
    for vals, kind in [
        ([0, 12, 7, 43], "elapsed"),
        ([0, 12, 19, 62], "absolute"),
        ([0, 12, 19, 43], "mixed"),
        ([0, 10, 7, 39], "retimed"),
    ]:
        p = phrase()
        for row, t in zip(p["rows"], vals, strict=True):
            row[0] = t
        data, label = recover(p, 62)
        assert label == kind
        if label != "retimed":
            assert data == phrase()
        assert sum(r[0] for r in data["rows"]) == 62
        assert [r[0] for r in p["rows"]] == vals


@pytest.mark.parametrize(
    "where,value", [(0, 1), (1, 0), (1, True), (1, 14.3), (2, 11), (2, 12), (-1, 61)]
)
def test_absolute_errors(where, value):
    raw = keys()
    raw["keys"][where][0] = value
    with pytest.raises(ValueError):
        elapsed_rows(raw, 62)


def test_request_and_replay(tmp_path):
    rig = hands()[0]
    recipe = Recipe("unit", notation="fixed", elapsed=62)
    text = request("Run", 62)
    assert "ABSOLUTE" in text and "No fixed total" not in text and text.endswith("Run")
    row = next(
        jobs(
            [{"key": "test", "asset": "id", "split": "train", "caption": "Run"}],
            "unit",
            "train",
            "fixed",
            62,
        )
    )
    assert row["prompt"] == text and row["request_sha"] == digest(text)
    reply = json.dumps(keys())
    row.update(response=reply, response_sha=digest(reply))
    p = recipe.compile(reply)[0]
    assert p.to_dict() == compile_program(phrase()).to_dict()
    info = build([row], tmp_path / "examples", rig, recipe)
    assert info["recipe"]["elapsed"] == 62 and info["frames"] == 63
    assert (
        next(lines(tmp_path / "examples" / "programs.jsonl.gz"))["program"]
        == p.to_dict()
    )
    with pytest.raises(ValueError):
        Recipe("unit", notation="fixed")
    with pytest.raises(ValueError):
        Recipe("unit", elapsed=62)
    with pytest.raises(ValueError):
        Recipe("unit", notation="fixed", elapsed=62, clock=True)


def test_pulse_inside_absolute_interval():
    cfg = Recipe("unit", notation="fixed", elapsed=62, annotator="meter", meter=False)
    z = json.dumps(keys())
    assert "Rows:" in cfg.annotation_request("three cues", z)
    for l, r, d in [(0, 2, 12), (1, 3, 37), (1, 2, 31), (0, 3, 62)]:
        cue = {"rows": [l, r], "frames": d}
        _p, t = elapsed(phrase(), cue, total=62)
        assert t[0] == 0 and t[-1] == 62 and t[r] - t[l] == d
        assert np.all(np.diff(t) > 0)
        prog = cfg.compile(z, rig=hands()[0], annotation=json.dumps({"pulse": cue}))[0]
        assert prog.frames == 63
        assert set(t.tolist()) <= set(prog.events)
    for l, r, d in [(0, 3, 61), (1, 2, 61), (0, 2, 69)]:
        with pytest.raises(ValueError):
            elapsed(phrase(), {"rows": [l, r], "frames": d}, total=62)


def test_layered_tracks_preserve_world_feet():
    a = compile_program(phrase())
    data = phrase()
    data["rows"][2][2][2] += 44
    data["rows"][1][7][2] += 30
    b = compile_program(data)
    q = replace_gait(a, b)
    np.testing.assert_allclose(
        q.execute(), compose(a.execute(), b.execute(), rotate_path=False)
    )
    q.tracks["root"][0][-1] += 1
    assert b.tracks["root"][0][-1] != q.tracks["root"][0][-1]
    data["rows"][1][0] += 1
    with pytest.raises(ValueError):
        replace_gait(a, compile_program(data))


def test_finite_segment_and_gap():
    a = np.zeros((4, 3))
    b = np.array([[1.0, 0.0, 0.0]] * 3 + [[0.0, 0.0, 0.0]])
    s = np.array([[0.5, -0.5, 0.0], [1.5, -0.5, 0.0], [0.2, 1, 0.0], [2.0, 0.0, 0.0]])
    t = s + [[0, 1, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0]]
    np.testing.assert_allclose(segments(a, b, s, t), [0, 0.5, 1, 2])
    np.testing.assert_allclose(segments(t, s, b, a), [0, 0.5, 1, 2])
    a, b, c = [np.tile(p, (9, 1)) for p in [[0, 1, 0], [0, 0.58, 0.2], [0, 0.1, 0]]]
    z = _swivel(a, b, c, (b + [-0.035, 0, 0], b + [-0.035, 0.1, 0], 0.01, 0.02), True)
    assert np.max(abs(z)) < np.radians(38.01) and np.min(abs(z)) > 0
    np.testing.assert_allclose(z, z[0])
    assert np.all(
        _swivel(a, b, c, (b + [2, 0, 0], b + [3, 0, 0], 0.01, 0.02), True) == 0
    )
