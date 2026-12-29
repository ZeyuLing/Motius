"""Recover bare integer words and at most one uniquely implied repeat in a pose table."""

from __future__ import annotations

import json
import re

from .keyframes import decode


def _word(value):
    digits = [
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
    ]
    teens = [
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
    ]
    tens = [
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
    ]
    words = dict(zip(digits + teens, range(20)))
    words.update({v: 10 * i for i, v in enumerate(tens, 2)})
    return words.get(value.lower())


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate field")
    return result


def _invalid(value):
    raise ValueError(f"Unexpected JSON number {value}")


def canonical_rows(text):
    """Return the reply and a separate edit list. Reject ambiguous corrections.

    The result is still subject to the ordinary compiler and execution checks.
    Valid JSON stays byte-identical, including whitespace and descriptive beats.
    """
    edits = []
    if not isinstance(text, str):
        raise TypeError("Expected a reply string")
    offset = 0
    while True:
        try:
            doc = json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid)
            break
        except json.JSONDecodeError as error:
            # Accept a bare English integer only where JSON expects an array value.
            m = re.match(r"[a-zA-Z]+(?=\s*[,\]])", text[error.pos :])
            if not m or _word(m.group()) is None:
                raise
            if text[: error.pos].rstrip()[-1:] not in (",", "["):
                raise
            word = m.group()
            orig = error.pos + offset
            value = str(_word(word))
            text = text[: error.pos] + value + text[error.pos + len(word) :]
            offset += len(word) - len(value)
            edits.append({"kind": "integer", "offset": orig, "token": word})
    if not isinstance(doc, dict) or not isinstance(doc.get("rows"), list):
        raise TypeError("Expected a table of key poses")
    for i, row in enumerate(doc["rows"]):
        if i == 0 or not isinstance(row, list) or len(row) != 7:
            continue
        if any(r["kind"] == "repeat" for r in edits):
            raise ValueError("Multiple damaged rows")
        options = {}
        for j in range(2, 8):
            copy = dict(doc, rows=doc["rows"].copy())
            copy["rows"][i] = row[:j] + ["="] + row[j:]
            try:
                decode(copy)
            except (ValueError, TypeError, KeyError, IndexError):
                continue
            options[json.dumps(copy["rows"][i], ensure_ascii=False)] = copy["rows"][i]
        if len(options) != 1:
            raise ValueError("No unique repeated field")
        doc["rows"][i] = next(iter(options.values()))
        edits.append({"kind": "repeat", "row": i})
    decode(doc)
    return (
        json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if edits
        else text
    ), edits
