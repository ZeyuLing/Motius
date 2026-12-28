"""Regression checks for alternating turns and both prompt contracts."""

import json

import numpy as np
import pytest
from test_coarse_grasp import hands
from test_coarse_keyframes import phrase

from motius.coarse.events import compile_events
from motius.coarse.native import Recipe, build, digest, jobs, request, template
from motius.coarse.program import Program
from motius.coarse.pulse import meter_turns


def test_foot_instruction_replay_and_cross_recipe_rejection(tmp_path):
    rig, *_ = hands()
    before = template("keyframes")
    after = template("footwork")
    assert (
        digest(before)
        == "eee5150d8fce1cb514b11bf1a0545c34f0fb99d8de66aaf59607026756ce5921"
    )
    assert (
        digest(after)
        == "2fc8657ef1cd8a5d9be5be6a471737c0c97033d2c196311f1cc5f3e3ec6856c4"
    )
    old = Recipe("a", notation="keyframes")
    new = Recipe("a", notation="footwork")
    assert old.identity(rig) != new.identity(rig)
    word = "Take two steps"
    row = next(
        jobs(
            [{"key": "k", "asset": "a", "split": "train", "caption": word}],
            "a",
            "train",
            "footwork",
        )
    )
    txt = json.dumps(phrase())
    row.update(response=txt, response_sha=digest(txt))
    assert row["prompt"] == request(word, "footwork") == after + word
    assert (
        old.compile(txt, rig=rig)[0].to_dict() == new.compile(txt, rig=rig)[0].to_dict()
    )
    build([row], tmp_path / "bank", rig, new)
    with pytest.raises(ValueError, match="Unmatched prompt"):
        build([row], tmp_path / "bad", rig, old)
    row.pop("prompt")
    with pytest.raises(ValueError, match="Request or response changed"):
        build([row], tmp_path / "bad", rig, old)
    assert not (tmp_path / "bad").exists()


def gesture(which, axis, count=6):
    top = phrase()["rows"][0]
    rows = []
    for i, (dt, v) in enumerate(
        [(0, 0), (6, -32), (4, -31)]
        + [(6, 31 if j % 2 == 0 else -31) for j in range(count)]
        + [(4, 32 if count % 2 else -32), (15, 0)]
    ):
        r = json.loads(json.dumps(top))
        r[0], r[1] = dt, str(i)
        r[which] = [0, 44, 22]
        r[which][axis] += v
        rows.append(r)
    return {"rows": rows, "palms": []}, {
        "pulse": {"rows": list(range(2, 3 + count)), "frames": count * 6}
    }


@pytest.mark.parametrize(
    ("side", "axis", "count"), [(4, 0, 6), (5, 0, 5), (4, 1, 4), (5, 2, 7)]
)
def test_meter_tracks_have_exact_turns_and_do_not_leak_into_other_tracks(
    side, axis, count
):
    rig, *_ = hands()
    data, cue = gesture(side, axis, count)
    a, t, _ = compile_events(data, cue, rig, meter=False)
    b, u, _ = compile_events(data, cue, rig)
    np.testing.assert_array_equal(t, u)
    ids = t[cue["pulse"]["rows"]]
    v = a.execute()
    w = b.execute()
    assert b.key_count <= a.key_count + 4 * len(ids) and b.key_count > a.key_count
    np.testing.assert_array_equal(w[ids], v[ids])
    col = (9 if side == 4 else 12) + axis
    np.testing.assert_array_equal(np.delete(w, col, axis=1), np.delete(v, col, axis=1))
    x = w[:, col]
    assert np.all((x[ids] - x[ids - 1]) * (x[ids] - x[ids + 1]) > 0)
    assert x[ids[0]] < x[ids[0] - 4] and v[ids[0], col] > v[ids[0] - 4, col]
    np.testing.assert_array_equal(w, Program.from_dict(b.to_dict()).execute())
    assert not b.bindings


def test_small_or_inconsistent_or_bound_pulses_are_not_forced():
    rig, *_ = hands()
    data, cue = gesture(4, 0)
    a, t, _ = compile_events(data, cue, rig, meter=False)
    ids = t[cue["pulse"]["rows"]]
    for times in ([1, 3, 4, 6], ids[:3], ids[::2]):
        assert meter_turns(a, times) is a
    for times in ([1.0, 3.0], [1, 1, 4], [-1, 7], [1, a.frames], [[1, 3]]):
        with pytest.raises(ValueError):
            meter_turns(a, times)
    data["rows"][1][4][0] = -60
    far, _, _ = compile_events(data, cue, rig, meter=False)
    assert meter_turns(far, ids) is far
    bound = a.to_dict()
    bound["bindings"] = [
        {"start": 1, "end": 4, "joint": "Lhand", "track": [[1, 0.2, 0.5, 0.1]]}
    ]
    with_socket = Program.from_dict(bound)
    assert meter_turns(with_socket, ids) is with_socket
