"""Opt-in recovery of a missing repeat, a trailing placeholder or a bare integer word.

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
    """Normalize isolated English numerals only inside the numeric pose vectors."""
    marker = "__coarse_integer__"
    holes = []

    def flag(match):
        word = match[0]
        if word not in _WORDS:
            return word
        holes.append((word, match.start()))
        return json.dumps({marker: len(holes) - 1})

    masked = re.sub(r'"(?:[^"\\]|\\.)*"|(?<!\w)[a-z]+(?=\s*[,\]])', flag, text)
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
                    v[i] = _WORDS[word]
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


def _expand(row, j):
    if not isinstance(row, list):
        raise TypeError(f"Invalid pose row {j}")
    if len(row) == 8:
        return row, None
    if len(row) == 9 and row[-1] == []:
        return row[:-1], {"row": j, "column": 8, "action": "remove_empty_tail"}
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
    ninth column can be dropped. Malformed coordinates still raise.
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
        row, fix = _expand(row, i)
        if fix is not None:
            edits.append(fix)
        updated.append(row)
    data = {**data, "rows": updated}
    decode(data)
    return data, at, edits
