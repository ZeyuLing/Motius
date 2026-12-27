"""Use an absolute clock when the caller gives an exact elapsed duration."""

from __future__ import annotations

import itertools
from copy import deepcopy

import numpy as np

from .keyframes import TEMPLATE, decode
from .tempo import integer_clock


def request(caption, elapsed):
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("Expected a motion caption")
    return template(elapsed) + caption


def template(elapsed):
    if type(elapsed) is not int or elapsed < 1:
        raise ValueError("The elapsed duration must be a positive integer frame count")
    text = TEMPLATE.replace('{"rows":[[dt,', '{"keys":[[frame,')
    a = text.index("No fixed total duration.")
    b = text.index('"beat" is', a)
    return (
        text[:a]
        + (
            f"The first column is an ABSOLUTE integer frame number on the 30fps timeline. "
            f"Start at frame 0 and finish exactly at frame {elapsed}. "
            f"Every successive row has a strictly LARGER frame number. "
            f'The final key is [{elapsed},"beat",...]. Hold the last pose there if the action ends earlier. '
        )
        + text[b:]
    )


def elapsed_rows(data, elapsed):
    if type(elapsed) is not int or elapsed < 1:
        raise ValueError("Invalid duration")
    if (
        not isinstance(data, dict)
        or "keys" not in data
        or set(data) - {"keys", "palms"}
    ):
        raise ValueError("Expected an absolute key sequence")
    out = deepcopy(data)
    rows = out["rows"] = out.pop("keys")
    if (
        not isinstance(rows, list)
        or len(rows) < 2
        or any(
            not isinstance(r, list) or len(r) != 8 or type(r[0]) is not int
            for r in rows
        )
    ):
        raise ValueError("Invalid absolute key poses")
    val = [r[0] for r in rows]
    if (
        val[0] != 0
        or val[-1] != elapsed
        or any(b <= a for a, b in itertools.pairwise(val))
    ):
        raise ValueError("Missing terminal frame or nonmonotone clock")
    for row, a, b in zip(rows[1:], val[:-1], val[1:], strict=True):
        row[0] = b - a
    decode(out)
    return out


def recover(rows, elapsed):
    """Opt-in migration for old dt-only drafts with an externally known duration.

    A matching sum is authoritative. Only infer a prefix clock when a unique
    switch from absolute indices to durations exactly satisfies the contract.
    Otherwise fit a monotone clock to the original relative elapsed times.
    """
    decode(rows)
    if type(elapsed) is not int or elapsed < 1 or set(rows) - {"rows", "palms"}:
        raise ValueError("Expected elapsed duration and plain key poses")
    out = deepcopy(rows)
    d = np.array([r[0] for r in out["rows"]], dtype=np.int64)
    t = np.cumsum(d)
    if t[-1] == elapsed:
        return out, "elapsed"
    cand = []
    for i in range(2, len(d)):
        if d[i] <= d[i - 1]:
            break
        if d[i] + int(t[-1] - t[i]) == elapsed:
            cand.append(i)
    if len(cand) == 1:
        i = cand[0]
        d[1 : i + 1] = np.diff(d[: i + 1])
        change = "absolute" if i + 1 == len(d) else "mixed"
    else:
        d = np.diff(integer_clock(t, elapsed + 1), prepend=0)
        change = "retimed"
    for r, u in zip(out["rows"], d, strict=True):
        r[0] = int(u)
    decode(out)
    return out, change
