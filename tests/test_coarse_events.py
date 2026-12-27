"""A geometric event must be reproducible from the row sequence and caption alone."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest
from test_coarse_grasp import hands
from test_coarse_keyframes import phrase

from motius.coarse.api import execution
from motius.coarse.events import compile_events, request
from motius.coarse.interaction import orientation
from motius.coarse.kinematics import norm
from motius.coarse.native import Recipe, build, digest, jobs, lines
from motius.coarse.program import Program, condition
from motius.coarse.surface import geometry


def test_pulse_preserves_endpoints_and_input_data():
    rig, *_ = hands()
    raw = phrase()
    orig = deepcopy(raw)
    mark = {"pulse": {"rows": [0, 1, 2], "frames": 11}}
    prog, times, info = compile_events(raw, mark, rig)
    assert not info and raw == orig
    np.testing.assert_array_equal(times, [0, 5, 11, 54])
    assert prog.frames == 55 and set(times[:3]) <= set(prog.events)
    old = Recipe("x", notation="keyframes").compile(json.dumps(raw))[0]
    np.testing.assert_allclose(
        old.execute()[[0, 12, 19, 62]], prog.execute()[times], atol=1e-6
    )
    prompt = request("A first pass", raw)
    indexed = json.loads(prompt.split("\nRows: ")[1])
    assert indexed[1][4] == raw["rows"][1][3] and indexed[1][5] == raw["rows"][0][4]
    assert indexed[2][:2] == [2, 19]


def test_replay_both_passes(tmp_path):
    rig, *_ = hands()
    base = Recipe("a", notation="keyframes", palms="plant")
    recipe = Recipe("a", notation="keyframes", annotator="b", palms="plant")
    raw = json.dumps(phrase())
    row = next(
        jobs(
            [{"key": "k", "asset": "a", "split": "train", "caption": "phase"}],
            "a",
            "train",
            "keyframes",
        )
    )
    cue = json.dumps({"pulse": {"rows": [0, 2], "frames": 12}})
    row.update(
        response=raw,
        response_sha=digest(raw),
        annotator="b",
        annotation=cue,
        annotation_response_sha=digest(cue),
        annotation_request_sha=digest(recipe.annotation_request(row["caption"], raw)),
    )
    build([row], tmp_path / "good", rig, recipe)
    saved = next(lines(tmp_path / "good" / "programs.jsonl.gz"))
    assert saved["annotation_request_sha"] == row["annotation_request_sha"]
    p, _ = recipe.compile(raw, caption="phase", rig=rig, annotation=cue)
    _, x, _ = execution(p, rig, **recipe.options)
    with np.load(tmp_path / "good" / "train.npz") as z:
        np.testing.assert_array_equal(z["observations"], condition(x))
    p0 = base.compile(raw, rig=rig)[0]
    p1 = recipe.compile(raw, rig=rig, annotation="{}")[0]
    assert p1.to_dict() == p0.to_dict()
    with pytest.raises(ValueError, match="Annotation changed"):
        build([dict(row, annotation="{}")], tmp_path / "bad", rig, recipe)
    assert not (tmp_path / "bad").exists()
    with pytest.raises(ValueError, match="Missing event"):
        recipe.compile(raw, rig=rig)
    with pytest.raises(ValueError, match="Unexpected event"):
        base.compile(raw, rig=rig, annotation=cue)
    with pytest.raises(ValueError, match="Extra event"):
        build([row], tmp_path / "extra", rig, base)
    with pytest.raises(ValueError):
        Recipe("a", annotator="b")


def handles():
    a = []
    for i, h in enumerate([24, 19, 74, 48, 19, 29]):
        a.append(
            [
                0 if i == 0 else 12,
                "key",
                [0, 69, 0],
                [22, 7, 0, 0, 0, 0],
                [22, h - 69, 40],
                [-22, h - 69, 40],
                [12, 7, 11],
                [-12, 7, -16],
            ]
        )
    return {"rows": a}


def test_set_down_uses_reach_beyond_ankles():
    rig, *_ = hands()
    rig.offsets[71:73] = [[0, 0.155, 0], [0, 0.08, 0]]
    raw = handles()
    for row in raw["rows"]:
        row[3][0] = 0
    p, t, _ = compile_events(raw, {"box": {"hold": [1, 4], "size": [40, 38, 32]}}, rig)
    box = geometry(Program.from_dict(p.to_dict()))
    assert len(p.bindings) == 2
    assert p.bindings[1]["start"] == t[1] and p.bindings[1]["end"] == t[4]
    assert np.max(np.abs(box.gap[[0, 12, 48, -1]])) < 1e-6 and np.max(box.gap) > 0.2
    np.testing.assert_array_equal(box.center[t[4]], box.center[-1])
    assert box.center[-1, 2] - 0.16 - 0.11 >= 0.235


def test_carrier_after_wrist_offset_fit():
    rig, *_ = hands()
    raw = handles()
    for row in raw["rows"]:
        row[3][0] = 0
        row[4] = [0, row[4][1] + 15, 56]
        row[5] = [0, row[5][1] + 25, 33]
    cue = {"bar": {"length": 110, "radius": 10, "near": "L", "touch": [4, 4]}}
    p, t, carrier = compile_events(raw, cue, rig)
    assert len(p.bindings) == 2 and carrier["a"] == t[4]
    source = Program.from_dict(p.to_dict())
    path = np.asarray(source.bindings[0]["track"])[:, 1:]
    axis = orientation(source.bindings[0]["carrier"], np.arange(p.frames))[:, :, 2]
    np.testing.assert_allclose(path + 1.10 * axis, carrier["tip"], atol=1.0e-6)
    np.testing.assert_allclose(norm(carrier["tip"] - path), 1.10, atol=1.0e-6)
    assert np.isclose(carrier["tip"][t[4], 1], 0.10) and path[:, 1].min() >= 0.015
    assert all(v["cylinder_radius"] == 0.015 for v in p.bindings)


@pytest.mark.parametrize(
    "cue",
    [
        {"pulse": {"rows": [0, 1, 2], "frames": 1}},
        {"pulse": {"rows": [0, 1, 1], "frames": 15}},
        {"pulse": {"rows": [0, True], "frames": 3}},
        {"pulse": {"rows": [0, 5], "frames": 3}},
        {"pulse": None},
        {"box": {"size": [4, 4, 0], "hold": [0, 2]}},
        {"other": {}},
        {"box": {}, "bar": {}},
    ],
)
def test_reject_malformed_annotations(cue):
    with pytest.raises(ValueError):
        compile_events(phrase(), cue, hands()[0])
