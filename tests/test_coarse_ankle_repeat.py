"""Only a redundant repeat with a second explicit ankle key may collapse."""

import json

import pytest
from motius.coarse.keyframes import decode
from motius.coarse.native import Recipe
from motius.coarse.row_recovery import recover


def example(side):
    label = 1 if side == 7 else -1
    prefix = [[0, 88, 0], [0, 0, 0, 0, 0, 0], [25, 4, 13], [-25, 4, 13]]
    a = [0, "ready", *prefix, [12, 7, 0], [-12, 7, 0]]
    b = [6, "step", *prefix, "=", "="]
    c = [7, "land", *prefix, "=", "="]
    b[side] = [-15 * label, 14, -19]
    c[side] = [-17 * label, 7, -31]
    target = {"rows": [a, b.copy(), c], "palms": []}
    b.insert(14 - side, "=")
    return {"rows": [a, b, c], "palms": []}, target


@pytest.mark.parametrize("side", [6, 7])
def test_explicit_ankle_data_and_timing_unchanged(side):
    raw, target = example(side)
    text = json.dumps(raw)
    with pytest.raises((ValueError, TypeError)):
        decode(raw)
    data, offset, edits = recover(text)
    assert data == target and offset is None
    assert edits == [
        {"action": "collapse_ankle_repeat", "row": 1, "column": 14 - side, "witness": 2}
    ]
    assert recover(json.dumps(data)) == (target, None, [])
    assert not Recipe("test", notation="keyframes").recover_rows
    assert Recipe("test", notation="keyframes", recover_rows=True).parse(text) == (
        data,
        offset,
        edits,
    )
    assert json.dumps(raw) == text


@pytest.mark.parametrize("side", [6, 7])
@pytest.mark.parametrize(
    "mistake",
    [
        "terminal",
        "ambiguous",
        "other",
        "mixed",
        "numerical",
        "damaged",
        "repeat",
        "time",
        "contacts",
        "first",
        "six",
    ],
)
def test_do_not_guess_foot_or_position(side, mistake):
    a, _ = example(side)
    rows = a["rows"]
    other = 13 - side
    if mistake == "terminal":
        rows.pop()
    elif mistake == "ambiguous":
        rows[-1][side] = "="
    elif mistake == "other":
        rows[-1][other], rows[-1][side] = rows[-1][side], "="
    elif mistake == "mixed":
        rows[1][3] = "="
    elif mistake == "numerical":
        rows[1][other] = [10, 13, 0]
    elif mistake == "damaged":
        rows[1][6 if side == 6 else 8].pop()
    elif mistake == "repeat":
        rows[1] = rows[1][:2] + ["="] * 6 + [[0, 0, 0]]
    elif mistake == "time":
        rows[1][0] = 0
    elif mistake == "contacts":
        a["palms"] = [["L", 2, 0]]
    elif mistake == "first":
        rows.pop(0)
        rows[0][0] = 0
    elif mistake == "six":
        rows[1].append("=")
    with pytest.raises((ValueError, TypeError)):
        recover(json.dumps(a))
