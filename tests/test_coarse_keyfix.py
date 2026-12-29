"""An optional repair must leave all already valid authored controls intact."""

import json

import pytest
from motius.coarse.keyfix import canonical_rows
from motius.coarse.keyframes import decode


def scores():
    return {
        "rows": [
            [
                0,
                "one",
                [0, 90, 0],
                [0, 0, 0, 0, 0, 0],
                [37, 21, 26],
                [-37, 21, 26],
                [9, 7, 0],
                [-9, 7, 0],
            ],
            [12, "hold", "=", "=", "=", "=", "=", "="],
        ],
        "palms": [["R", 0, 1]],
    }


def test_integer_only_at_unquoted_values():
    a = json.dumps(scores(), indent=2)
    assert canonical_rows(a) == (a, [])
    reply = a.replace("37,", "thirty,", 1).replace("12,", "twelve,", 1)
    clean, log = canonical_rows(reply)
    assert [
        (x["token"], reply[x["offset"] : x["offset"] + len(x["token"])]) for x in log
    ] == [("thirty", "thirty"), ("twelve", "twelve")]
    expected = scores()
    expected["rows"][0][4][0] = 30
    assert decode(json.loads(clean)) == decode(expected)
    assert canonical_rows(clean) == (clean, [])


def test_unique_repeat():
    x = scores()
    x["rows"][1].pop()
    clean, log = canonical_rows(json.dumps(x))
    assert log == [{"kind": "repeat", "row": 1}]
    assert json.loads(clean) == scores()


def test_ambiguity_and_multiple_failures():
    x = scores()
    x["rows"][1] = [
        2,
        "step",
        [0, 81, 0],
        [0, 0, 0, 0, 0, 0],
        "=",
        [7, 9, 0],
        [-8, 10, 0],
    ]
    with pytest.raises(ValueError, match="unique"):
        canonical_rows(json.dumps(x))
    x = scores()
    x["rows"][1].pop()
    x["rows"].append(x["rows"][1].copy())
    with pytest.raises(ValueError):
        canonical_rows(json.dumps(x))


@pytest.mark.parametrize(
    "case",
    [
        "two hundred",
        "2e",
        "zero-zero",
        "twelve.0",
        "nine plus one",
        "NaN",
        "true",
        "Infinity",
    ],
)
def test_rejects_noncanonical_tokens(case):
    raw = json.dumps(scores()).replace("37,", case + ",", 1)
    with pytest.raises(ValueError):
        canonical_rows(raw)


def test_repeated_field():
    with pytest.raises(ValueError, match="Duplicate"):
        canonical_rows('{"palms":[],' + json.dumps(scores())[1:])


def test_missing_coordinate_is_never_guessed():
    x = scores()
    x["rows"][0][4].pop()
    with pytest.raises(ValueError):
        canonical_rows(json.dumps(x))
    with pytest.raises(TypeError):
        canonical_rows(x)
