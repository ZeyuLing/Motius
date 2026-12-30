"""A single blank ankle in a supported takeoff is a documented shorthand."""

import json
from copy import deepcopy

import pytest
from motius.coarse.keyframes import decode
from motius.coarse.native import Recipe
from motius.coarse.row_recovery import recover


def motion():
    fixed = [[0, 86, 0], [4, 0, 0, 0, 0, 0], [22, 12, 12], [-22, 12, 12]]
    return {
        "rows": [
            [0, "start", *fixed, [12, 7, 0], [-12, 7, 0]],
            [10, "prepare", *fixed, "", "="],
            [6, "lift", *fixed, [12, 23, 31], "="],
            [5, "land", *fixed, [12, 7, 57], "="],
        ],
        "palms": [],
    }


@pytest.mark.parametrize("leg", [6, 7])
def test_hold_before_witnessed_step(leg):
    before = motion()
    if leg == 7:
        for row in before["rows"]:
            row[6], row[7] = row[7], row[6]
    emitted = json.dumps(before)
    strict = Recipe("local", notation="keyframes")
    with pytest.raises((TypeError, ValueError)):
        decode(strict.parse(emitted)[0])
    expected = deepcopy(before)
    expected["rows"][1][leg] = "="
    corrected, repair, edits = Recipe(
        "local", notation="keyframes", recover_rows=True
    ).parse(emitted)
    assert corrected == expected and repair is None
    assert decode(corrected) == decode(expected)
    assert edits == [
        {
            "action": "hold_before_step",
            "row": 1,
            "column": leg,
            "previous": 0,
            "swing": 2,
            "landing": 3,
        }
    ]
    assert recover(json.dumps(corrected)) == (expected, None, [])


@pytest.mark.parametrize(
    "row,col,change",
    [
        (1, 6, " "),
        (1, 6, None),
        (1, 6, []),
        (1, 6, [12, 7]),
        (1, 6, "=="),
        (0, 6, ""),
        (0, 7, [-12, 0, 0]),
        (1, 7, ""),
        (1, 7, [-12, 7, 0]),
        (2, 6, "="),
        (2, 6, [12, 7, 10]),
        (2, 7, [-12, 7, 0]),
        (3, 7, [-12, 7, 0]),
        (3, 6, [12, 5, 10]),
        (3, 6, "="),
        (3, 6, [12, False, 10]),
        (1, 0, 0),
    ],
)
def test_hold_requires_complete_witness(row, col, change):
    source = motion()
    source["rows"][row][col] = change
    with pytest.raises((TypeError, ValueError)):
        recover(json.dumps(source))


def test_empty_pose_token_must_be_an_ankle():
    p = motion()
    p["rows"][1][6] = "="
    for j in range(2, 6):
        b = deepcopy(p)
        b["rows"][1][j] = ""
        with pytest.raises((TypeError, ValueError)):
            recover(json.dumps(b))


def test_hold_requires_landing_and_initial_stance():
    p = motion()
    for rows in [p["rows"][:3], p["rows"][1:]]:
        rows[0][0] = 0
        with pytest.raises((TypeError, ValueError)):
            recover(json.dumps({"rows": rows}))


def test_hold_preserves_labels_and_contact_intervals():
    p = motion()
    p["rows"][1][1] = ""
    p["palms"] = [["L", 1, 2]]
    a, _, edits = recover(json.dumps(p))
    assert a["palms"] == p["palms"] and a["rows"][1][1] == "" and len(edits) == 1
    p["palms"][0][2] = 8
    with pytest.raises(ValueError):
        recover(json.dumps(p))
