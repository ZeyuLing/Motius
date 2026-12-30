"""Optional lexical normalization of spelled integers in relative pose rows."""

from __future__ import annotations

import json
import re

from .keyframes import decode
from .row_recovery import _WORDS

_TOKEN = re.compile(
    r'"(?:[^"\\]|\\.)*"|(?<=[\[,])([ \r\n\t]*)(-?[ \r\n\t]*[A-Za-z]+(?:-[A-Za-z]+)?)(?=[ \r\n\t]*[,\]])'
)
_KEY = "__motius_spelled_integer__"


def _number(raw):
    """Recognize only ASCII cardinal integers up to ninety-nine."""
    negative = raw.startswith("-")
    parts = raw[1:].lstrip().lower().split("-") if negative else raw.lower().split("-")
    digits = [_WORDS.get(w) for w in parts]
    if any(x is None for x in digits):
        return None
    n = digits[0]
    if len(digits) > 1:
        if len(digits) != 2 or n < 20 or n % 10 or not 1 <= digits[1] <= 9:
            return None
        n += digits[1]
    return -n if negative else n


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return data


def _finite(token):
    raise ValueError(f"Non-finite literal {token}")


def normalize_numbers(text, *, elapsed=False):
    """Return a string and an audit trail using character offsets in the input.

    Accept an unquoted cardinal word in a pose vector. With elapsed=True
    also accept a non-negative word in the dt column. No absolute time,
    binding, object, support, label or quoted string is rewritten. Restrict
    this to otherwise well-formed, decodable elapsed-frame pose rows.
    Existing compiler recovery policies remain separate and unchanged.
    """
    if not isinstance(text, str) or not isinstance(elapsed, bool):
        raise TypeError("Expected JSON text and a boolean elapsed flag")
    hits = []

    def flag(m):
        raw = m[2]
        if raw is None:
            return m[0]
        number = _number(raw)
        if number is None:
            return m[0]
        hits.append((m.start(2), raw, number))
        return m[1] + json.dumps({_KEY: len(hits) - 1})

    masked = _TOKEN.sub(flag, text)
    obj = json.loads(masked, object_pairs_hook=_unique, parse_constant=_finite)
    if (
        not isinstance(obj, dict)
        or not isinstance(obj.get("rows"), list)
        or "keys" in obj
    ):
        raise ValueError("Expected elapsed-frame pose rows")
    if json.dumps(obj).count(_KEY) != len(hits):
        raise ValueError("Ambiguous integer marker")
    changes = []

    def apply(seq, i, row, col, coordinate):
        value = seq[i]
        if not isinstance(value, dict) or value != {_KEY: len(changes)}:
            return
        a, s, n = hits[len(changes)]
        if col == 0 and s.startswith("-"):
            raise ValueError("Negative elapsed time")
        seq[i] = n
        changes.append(
            {
                "row": row,
                "column": col,
                "coordinate": coordinate,
                "at": a,
                "word": s,
                "value": n,
                "action": "elapsed_integer" if col == 0 else "integer",
            }
        )

    for i, row in enumerate(obj["rows"]):
        if not isinstance(row, list) or len(row) != 8:
            raise ValueError("Expected eight fields per pose")
        if elapsed:
            apply(row, 0, i, 0, None)
        for j, data in enumerate(row[2:], 2):
            if isinstance(data, list):
                for k in range(len(data)):
                    apply(data, k, i, j, k)
    if len(changes) != len(hits):
        raise ValueError("Integer words outside enabled pose fields")
    decode(obj)
    parts = []
    p = 0
    for a, raw, n in hits:
        parts.extend((text[p:a], str(n)))
        p = a + len(raw)
    parts.append(text[p:])
    return "".join(parts), changes
