"""Opt-in recovery of typed repetitions, empty tails and bare integer words.

All edits are auditable and limited to elapsed-frame pose rows. Do not use this
for fixed-frame programs, grip coordinates, absolute clocks or event times.
"""

from __future__ import annotations

import json
import re

from .api import parse_json
from .keyframes import decode

_WIDTHS = (3, 6, 3, 3, 3, 3)
_WORDS = {
    **dict(
        zip(
            [
                "zero",
                "one",
                "two",
                "three",
                "four",
                "five",
                "six",
                "seven",
                "eight",
                "nine",
                "ten",
                "eleven",
                "twelve",
                "thirteen",
                "fourteen",
                "fifteen",
                "sixteen",
                "seventeen",
                "eighteen",
                "nineteen",
            ],
            range(20),
            strict=True,
        )
    ),
    **dict(
        zip(
            [
                "twenty",
                "thirty",
                "forty",
                "fifty",
                "sixty",
                "seventy",
                "eighty",
                "ninety",
            ],
            range(20, 100, 10),
            strict=True,
        )
    ),
}


def _literals(text, error):
    """Match isolated English numerals in pose vectors, ignoring ASCII letter case."""
    marker = "__coarse_integer__"
    holes = []

    def flag(match):
        word = match[0]
        if word.lower() not in _WORDS:
            return word
        holes.append((word, match.start()))
        return json.dumps({marker: len(holes) - 1})

    masked = re.sub(r'"(?:[^"\\]|\\.)*"|(?<!\w)[A-Za-z]+(?=\s*[,\]])', flag, text)
    if not holes or holes[0][1] != error.pos:
        raise error
    parsed = json.loads(masked)
    if (
        not isinstance(parsed, dict)
        or not isinstance(parsed.get("rows"), list)
        or json.dumps(parsed).count(marker) != len(holes)
    ):
        raise error
    entries = []
    for j, row in enumerate(parsed["rows"]):
        if not isinstance(row, list) or len(row) != 8:
            continue
        for k, v in enumerate(row[2:], 2):
            if not isinstance(v, list):
                continue
            for i, value in enumerate(v):
                if (
                    isinstance(value, dict)
                    and value == {marker: len(entries)}
                    and len(entries) < len(holes)
                ):
                    word, pos = holes[len(entries)]
                    v[i] = _WORDS[word.lower()]
                    entries.append(
                        {
                            "action": "integer",
                            "row": j,
                            "column": k,
                            "coordinate": i,
                            "at": pos,
                            "word": word,
                            "value": v[i],
                        }
                    )
    if len(entries) != len(holes):
        raise error
    return parsed, entries


def _ankle_repeat(row, j, following):
    """Collapse a duplicate ankle repeat only during a documented step."""
    if (
        j == 0
        or not isinstance(following, list)
        or len(following) != 8
        or not all(
            isinstance(x, list) and len(x) == w
            for x, w in zip(row[2:6], _WIDTHS[:4], strict=True)
        )
    ):
        return None
    for frozen, active in [(6, 7), (7, 6)]:
        if row[frozen : frozen + 2] != ["=", "="] or following[frozen] != "=":
            continue
        corrected = row[: frozen + 1] + row[frozen + 2 :]
        if all(
            isinstance(x[active], list) and len(x[active]) == 3
            for x in (corrected, following)
        ):
            return corrected, {
                "action": "collapse_ankle_repeat",
                "row": j,
                "column": frozen + 1,
                "witness": j + 1,
            }
    return None


def _before_step(rows, j):
    """Read an empty ankle as a hold only immediately before a witnessed step."""
    if j == 0 or j + 2 >= len(rows):
        return None
    previous, current, swing, land = rows[j - 1 : j + 3]
    if not all(
        isinstance(v, list) and len(v) == 8 for v in (previous, current, swing, land)
    ):
        return None

    def point(v):
        return (
            isinstance(v, list)
            and len(v) == 3
            and all(type(n) in (int, float) for n in v)
        )

    for foot, other in ((6, 7), (7, 6)):
        if current[foot] != "" or not all(
            v[other] == "=" for v in (current, swing, land)
        ):
            continue
        start, lift, stop = previous[foot], swing[foot], land[foot]
        if not all(map(point, [start, previous[other], lift, stop])):
            continue
        # A hold at the earlier coordinate is a grammar convention. Do not
        # infer height, stride or the side of a step from a label.
        if start[1] == previous[other][1] == stop[1] < lift[1]:
            corrected = current.copy()
            corrected[foot] = "="
            return corrected, {
                "action": "hold_before_step",
                "row": j,
                "column": foot,
                "previous": j - 1,
                "swing": j + 1,
                "landing": j + 2,
            }
    return None


def _expand(row, j, following=None):
    if not isinstance(row, list):
        raise TypeError(f"Invalid pose row {j}")
    if len(row) == 8:
        return row, None
    if len(row) == 9 and row[-1] == []:
        return row[:-1], {"row": j, "column": 8, "action": "remove_empty_tail"}
    if len(row) == 9:
        collapsed = _ankle_repeat(row, j, following)
        if collapsed is not None:
            return collapsed
    if j == 0 or len(row) != 7:
        raise ValueError(f"Cannot infer columns in row {j}")
    # Only an explicit trailing repeat can extend to the last ankle. This
    # grammar is a convention, not a claim to know what the writer intended.
    cols = row[2:]
    choices = []
    for k in range(len(_WIDTHS)):
        candidate = cols[:k] + ["="] + cols[k:]
        if all(
            v == "=" or (isinstance(v, list) and len(v) == w)
            for v, w in zip(candidate, _WIDTHS, strict=True)
        ):
            choices.append((k, candidate))
    if not choices:
        raise ValueError(f"Missing or malformed coordinate in row {j}")
    if all(col == choices[0][1] for k, col in choices):
        k, candidate = choices[-1]
        action = "repeat_by_type"
    elif (
        cols[-1] == "="
        and choices[-1][0] == 5
        and all(isinstance(v, list) for v in cols[:4])
    ):
        k, candidate = choices[-1]
        action = "repeat_ankle_suffix"
    else:
        raise ValueError(f"Ambiguous repeat in row {j}")
    return row[:2] + candidate, {"row": j, "column": k + 2, "action": action}


def recover(text, *, repair_array=False):
    """Return parsed rows, optional array repair offset, and an edit log.

    Does not relax validation of finite numbers, time deltas or contact spans.
    A missing typed slot can only repeat the previous row. A final repeat
    following four literal vectors can cover both ankles. An explicit empty
    ninth column can be dropped. Two ankle repeats can be collapsed when
    the next row confirms the same three-vector and repeat pattern.
    An empty ankle string can also repeat just before a step whose
    rise, landing and opposite support are explicit. Other malformed
    coordinates still raise.
    """
    edits = []
    try:
        data, at = parse_json(text, repair=repair_array)
    except json.JSONDecodeError as exc:
        data, edits = _literals(text, exc)
        at = None
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise TypeError("Expected elapsed-frame rows")
    updated = []
    for i, row in enumerate(data["rows"]):
        following = data["rows"][i + 1] if i + 1 < len(data["rows"]) else None
        recovered = _before_step(data["rows"], i)
        row, fix = recovered if recovered is not None else _expand(row, i, following)
        if fix is not None:
            edits.append(fix)
        updated.append(row)
    data = {**data, "rows": updated}
    decode(data)
    return data, at, edits
