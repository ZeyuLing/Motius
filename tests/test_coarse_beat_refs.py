"""The contact clock follows named poses through row edits."""

import json
from copy import deepcopy

import numpy as np
import pytest
from motius.coarse.interaction import orientation
from motius.coarse.keyframes import decode
from motius.coarse.program import Program, positions


def script():
    return {
        "rows": [
            [
                0,
                "load",
                [0, 83, 0],
                [0] * 6,
                [34, 22, 13],
                [-35, 20, 14],
                [13, 7, 3],
                [-13, 7, -3],
            ],
            [6, "持物", "=", "=", "=", "=", "=", "="],
            [9, "land", "=", "=", "=", "=", "=", "="],
            [7, "leave", "=", "=", "=", "=", "=", "="],
        ]
    }


def scene():
    return {
        "translation": [["持物", 0.3, 1.0, 0.2], ["land", 0.24, 1.2, 0.45]],
        "rotation": [["持物", 0, 0, 0, 1], ["land", 0, 1, 0, 0]],
        "grips": [
            {
                "joint": "Lhand",
                "start": "持物",
                "end": "land",
                "point": [0.16, 0, 0],
                "grip": [0, 0, 0, 1],
            }
        ],
    }


def test_same_physical_span_after_insertion():
    x = script()
    x["palms"] = [["R", "持物", "land"]]
    y = deepcopy(x)
    y["palms"] = [["R", 1, 2]]
    assert decode(x) == decode(y)
    x["rows"].insert(1, [3, "recoil", *["="] * 6])
    assert decode(x)["relations"] == [["Rhand", 9, 18]]
    x["rows"][3][0] = 4
    assert decode(x)["relations"] == [["Rhand", 9, 13]]


@pytest.mark.parametrize("extra", [0, 5, 17])
def test_shared_socket_clock(extra):
    x = script()
    x["objects"] = [scene()]
    x["events"] = [2, "land"]
    x["rows"][1][0] += extra
    raw = json.dumps(x)
    y = decode(x)
    assert raw == json.dumps(x)
    assert y["events"] == [2, 15 + extra]
    p = Program.author(y)
    b = p.bindings[0]
    assert (b["start"], b["end"]) == (6 + extra, 15 + extra)
    assert [row[0] for row in b["orientation"]] == [6 + extra, 15 + extra]
    tip = positions(p.execute())
    np.testing.assert_allclose(
        tip[[6 + extra, 15 + extra], 0],
        [[0.46, 1.0, 0.2], [0.08, 1.2, 0.45]],
        atol=2e-6,
    )
    q = orientation(b["carrier"], [6 + extra, 15 + extra])
    np.testing.assert_allclose(q[1], np.diag([-1, 1, -1]), atol=1.0e-8)


def test_explicit_binding_and_guides():
    x = script()
    x["bindings"] = [
        {
            "joint": "Rhand",
            "start": "持物",
            "end": "land",
            "track": [["持物", -0.22, 1.0, 0.52], ["land", -0.42, 1.12, 0.5]],
            "point": [0, 0, 0.1],
            "carrier": [["持物", 0, 0, 0, 1]],
            "orientation": [["land", 0, 0, 0, 1]],
        }
    ]
    x["poles"] = {"L": [["load", -0.3, 0, 0.4]]}
    row = decode(x)
    assert row["poles"]["L"][0][0] == 0
    p = Program.author(row)
    b = p.bindings[0]
    assert [b["start"], b["end"]] == [6, 15]
    assert [b["carrier"][0][0], b["orientation"][0][0]] == [6, 15]
    np.testing.assert_allclose(
        positions(p.execute())[15, 1], [-0.42, 1.12, 0.6], atol=2e-6
    )


@pytest.mark.parametrize(
    "a,b",
    [
        ("load", "unknown"),
        (" ", "land"),
        ("leave", "load"),
        ("load", 1),
        (True, 2),
        (3, 4),
        (-1, 0),
        ("1", "land"),
    ],
)
def test_invalid_reference(a, b):
    x = script()
    x["palms"] = [["R", a, b]]
    with pytest.raises(ValueError):
        decode(x)


@pytest.mark.parametrize(
    "field", ["palms", "poles", "bindings", "objects", "events", "detail"]
)
def test_reject_duplicate_label_only_when_referenced(field):
    x = script()
    x["rows"][-1][1] = "land"
    values = {
        "palms": [["L", "load", "land"]],
        "poles": {"R": [["land", 1, 1, 1]]},
        "detail": {"Lelbow": [["land", 1, 2, 3]]},
        "objects": [scene()],
        "bindings": [
            {"joint": "Rfoot", "start": 0, "end": "land", "track": [[0, 0, 0.07, 0]]}
        ],
        "events": ["land"],
    }
    x["palms"] = [["L", "load", "持物"]]
    assert decode(x)["relations"][0][2] == 6
    x[field] = values[field]
    with pytest.raises(ValueError, match="unique beat"):
        decode(x)


def test_numeric_only_clock_and_equal_names_not_used():
    x = script()
    for row in x["rows"]:
        row[1] = "walk"
    x["palms"] = [["R", 1, 2]]
    x["events"] = [0, 1, 20]
    x["detail"] = {"Lelbow": [[0, 1, 2, 3]]}
    y = decode(x)
    assert y["relations"] == [["Rhand", 6, 15]]
    assert y["events"] == x["events"] and y["detail"] == x["detail"]
