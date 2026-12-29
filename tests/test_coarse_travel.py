"""Writer inference and replay must agree without supplying any new flow channels."""

from __future__ import annotations

import gzip
import json

import numpy as np
import pytest
from motius.coarse.api import execution
from motius.coarse.keyframes import decode
from motius.coarse.native import Recipe, build, digest, jobs, request
from motius.coarse.program import Program, condition
from motius.coarse.row_recovery import recover
from motius.coarse.travel import BINS, FIELDS, TravelPrior, hint, measure
from test_coarse_motion import synthetic


def row():
    return [
        0,
        "stand",
        [0, 86, 0],
        [0, 0, 0, 0, 0, 0],
        [22, -4, 13],
        [-22, -4, 13],
        [12, 7, 0],
        [-12, 7, 0],
    ]


def message(last=None):
    return json.dumps(
        {
            "rows": [row(), last if last is not None else [9, "hold"] + ["="] * 6],
            "palms": [],
        }
    )


def test_literal_label_and_raw_text_survive():
    s = message().replace("stand", r"say \"two\" and six").replace("22", "twenty")
    data, a, edits = recover(s.replace("-twenty", "-22"))
    assert data["rows"][0][1] == 'say "two" and six' and data["rows"][0][4] == [
        20,
        -4,
        13,
    ]
    assert len(edits) == 1 and edits[0]["word"] == "twenty" and a is None


def test_multiple_number_words_need_no_external_calls():
    t = message().replace("86", "seventy").replace("13", "nine")
    data, a, edits = recover(t)
    assert a is None and [d["value"] for d in edits] == [70, 9, 9]
    assert data["rows"][0][2] == [0, 70, 0]


@pytest.mark.parametrize(
    "mod",
    [
        lambda t: t.replace("86", "eighty six"),
        lambda t: t.replace("86", "million"),
        lambda t: t.replace("86", "true"),
        lambda t: t.replace("86", '"ten"'),
        lambda t: t.replace("86", "-two"),
        lambda t: t.replace("9,", "nine,"),
        lambda t: t.replace('"palms": []', '"palms": [["L",zero,1]]'),
        lambda t: t.replace("stand", "__coarse_integer__").replace("86", "one"),
        lambda t: (
            t.replace("stand", "__coarse_integer__")
            .replace("86", "one")
            .replace("hold", "two")
        ),
        lambda t: t.replace('"palms": []', '"palms": [],"events":[five]'),
    ],
)
def test_no_inferred_clock_contacts_or_unknown_values(mod):
    with pytest.raises((ValueError, TypeError)):
        recover(mod(message()))


def test_typed_repeats():
    pose = row()
    pose[0] = 9
    revised, a, changes = recover(message(pose[:2] + pose[3:]))
    assert changes == [{"row": 1, "column": 2, "action": "repeat_by_type"}]
    assert revised["rows"][1][2] == "=" and a is None
    # Only apply the documented suffix shorthand to a fully specified prefix.
    assert recover(message(pose[:6] + ["="]))[2][0]["action"] == "repeat_ankle_suffix"
    assert recover(message([3, "k"] + ["="] * 5))[0]["rows"][1] == [3, "k"] + ["="] * 6
    with pytest.raises(ValueError):
        recover(message(pose[:-1]))
    with pytest.raises(ValueError):
        recover(message([4, "k", "=", "=", [0] * 3, [0] * 3, "="]))
    with pytest.raises(ValueError):
        recover(json.dumps({"rows": [pose[:7]]}))


def test_one_extra_void_cell_and_offsets():
    last = [10, "k"] + ["="] * 6
    parsed, _, fixes = recover(message(last + [[]]))
    assert parsed["rows"][-1] == last and fixes[0]["action"] == "remove_empty_tail"
    with pytest.raises(ValueError):
        recover(message(last + [[0, 0, 0]]))
    data, at, edits = recover(
        message().replace(']], "palms"', '], "palms"'), repair_array=True
    )
    assert at > 0 and not edits and decode(data) == decode(json.loads(message()))


def test_valid_poses_unchanged():
    data, at, edits = recover(message())
    assert not edits and at is None and json.loads(message()) == data
    strict = Recipe("x", notation="keyframes")
    soft = Recipe("x", notation="keyframes", recover_rows=True)
    a = strict.compile(message())[0]
    b = soft.compile(message())[0]
    np.testing.assert_array_equal(a.execute(), b.execute())
    bad = message([9, "k"] + ["="] * 5)
    with pytest.raises(ValueError):
        strict.compile(bad)
    np.testing.assert_array_equal(soft.compile(bad)[0].execute(), b.execute())
    with pytest.raises(ValueError):
        Recipe("x", recover_rows=True)
    with pytest.raises(ValueError):
        Recipe("x", notation="fixed", elapsed=20, recover_rows=True)


def test_measurements_unwrapped_and_metric():
    c = np.zeros((31, 21))
    c[:, 3] = np.linspace(3, 3.5, len(c))
    c[:, 0] = np.linspace(0, 1, len(c))
    c[9:21, 15] = np.linspace(0, 0.6, 12)
    c[20:, 15] = 0.6
    d = dict(zip(FIELDS, measure(c), strict=True))
    assert d["arrivals"] == 1 and d["reach"] == pytest.approx(0.6)
    assert d["root_path"] == d["net"] == 1 and d["turn"] == pytest.approx(0.5)
    np.testing.assert_allclose(measure(c), measure(np.pad(c, ((0, 0), (0, 42)))))
    for v in [c[:1], c[:, :19], c + np.nan]:
        with pytest.raises(ValueError):
            measure(v)


def data():
    n = 84
    x = np.linspace(0, 4, n)
    target = x[:, None] * np.ones((n, len(FIELDS)))
    target[:, FIELDS.index("arrivals")] = np.floor(x)
    batches = [(["move"] * n, np.c_[x, x**2], np.arange(n))]
    return target, [str(i) for i in range(n)], np.arange(n) % 3 == 0, batches


def test_calibration_by_asset(tmp_path):
    targets, assets, mask, batches = data()
    prior = TravelPrior.fit(targets, assets, mask, batches, groups=7)
    prior.save(tmp_path / "prior.npz")
    frozen = TravelPrior.load(tmp_path / "prior.npz")
    assert frozen.fingerprint() == prior.fingerprint()
    a, b = frozen.predict(["move", "move"], [[0.0, 0.0], [4.0, 16.0]])
    for name, edges in BINS.items():
        assert len(a[name]) == len(edges) and np.all(np.diff(b[name]) <= 0)
    assert b["reach"][2] > a["reach"][2]
    assert "displacement" in hint(b)
    with pytest.raises(ValueError):
        frozen.predict(["move"], [[0.0]])
    with pytest.raises(ValueError):
        frozen.bind("", lambda x: x)
    with pytest.raises(ValueError):
        prior.weights[0, 0] = 7
    with pytest.raises(ValueError):
        TravelPrior(prior.weights, prior.mapping[:, ::-1])
    with pytest.raises(ValueError):
        TravelPrior.fit(targets, assets, mask, [], groups=7)
    assets[0] = assets[1]
    with pytest.raises(ValueError):
        TravelPrior.fit(targets, assets, mask, batches, groups=7)


def test_frozen_writer_end_to_end(tmp_path):
    rig, *_ = synthetic()
    prior = TravelPrior.fit(*data(), groups=7)
    travel = prior.bind("fixture", lambda text: np.tile([4.0, 16.0], (len(text), 1)))
    recipe = Recipe("test", notation="keyframes", travel=travel, recover_rows=True)
    prompt = recipe.prompt("move")
    assert prompt.endswith("Caption: move") and "displacement" in prompt
    assert request("move", "keyframes") != prompt
    with pytest.raises(ValueError):
        Recipe("test", notation="timed", travel=travel)
    row = {"asset": "asset", "split": "train", "caption": "move", "key": "clip"}
    task = next(jobs([row], "test", "train", "keyframes", travel=travel))
    assert task["prompt"] == prompt and task["request_sha"] == digest(prompt)
    response = message([12, "settle"] + ["="] * 5)
    rec = dict(task, response=response, response_sha=digest(response))
    loc = tmp_path / "bank"
    receipt = build([rec], loc, rig, recipe, allow={"clip": "asset"})
    assert receipt["repairs"] == 1 and receipt["frames"] == 13
    assert receipt["recipe"]["travel"]["prior"] == prior.fingerprint()
    with gzip.open(loc / "programs.jsonl.gz", "rt") as f:
        log = json.loads(f.readline())
    assert len(log["row_edits"]) == 1 and log["response_sha"] == digest(response)
    compiled = Program.from_dict(log["program"])
    _, view, _ = execution(compiled, rig, **recipe.options)
    with np.load(loc / "train.npz", allow_pickle=False) as f:
        assert f["observations"].shape == (13, 83)
        np.testing.assert_array_equal(f["observations"], condition(view))
    with pytest.raises(ValueError, match="Unmatched prompt"):
        build([rec], tmp_path / "wrong", rig, Recipe("test", notation="keyframes"))
    assert not (tmp_path / "wrong").exists()
