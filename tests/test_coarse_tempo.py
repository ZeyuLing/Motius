"""Independent clocks keep key identity, coincidences and user-owned anchors."""

import json
from itertools import combinations

import numpy as np
import pytest

from motius.coarse.native import Recipe
from motius.coarse.program import Program
from motius.coarse.tempo import (
    CaptionClock,
    instants,
    integer_clock,
    pace,
    prior,
    rates,
    responsive,
)


def shot():
    return {
        "frames": 71,
        "root": [[0, 0, 0.89, 0], [17, 0.1, 0.82, 0.08], [70, 0.07, 0.86, 0.03]],
        "body": [[0, 0, 5, 12], [19, 25, 17, 12], [70, -4, 2, 5]],
        "arms": [
            [
                [0, 0.2, 0.1, 0.1],
                [17, 0.28, 0.2, 0.19],
                [19, 0.34, 0.21, 0.24],
                [42, 0.4, 0.45, 0.2],
            ],
            [[5, -0.21, 0.13, 0.3], [19, -0.35, 0.08, 0.43]],
        ],
        "feet": [[[0, 0.12, 0.075, 0]], [[0, -0.12, 0.075, 0.07]]],
        "phases": [[0, "brace"], [17, "turn"]],
        "focus": 19,
        "poses": [17, 19, 42],
        "poles": {"L": [[0, 0.29, 0.16, 0.18], [19, 0.31, 0.2, 0.14]]},
        "relations": [["Lfoot", 0, 19], ["Rfoot", 17, 70]],
    }


def test_discrete_clock_is_optimal():
    for src in ([0, 1, 2, 11, 12], [0, 8, 9, 10, 11], [0, 9]):
        for m in (7, 10, 14):
            targets = np.arange(len(src) - 1) % 2 + 1
            y = integer_clock(src, m, targets)
            assert y[0] == 0 and y[-1] == m - 1 and np.all(np.diff(y) >= targets)
            d = np.array(src) * (m - 1) / src[-1]
            alt = (
                np.r_[0, a, m - 1] for a in combinations(range(1, m - 1), len(src) - 2)
            )
            score = min(
                np.square(z - d).sum() for z in alt if np.all(np.diff(z) >= targets)
            )
            assert np.square(y - d).sum() == pytest.approx(score)
    with pytest.raises(ValueError):
        integer_clock([0, 1, 4], 2)
    with pytest.raises(ValueError):
        integer_clock([0, 1, 2], 4, [3, 2])


def test_clock_changes_only_key_times():
    q = shot()
    a = Program.author(q)
    peers = [(0.9 - i * 0.02, 30) for i in range(24)]
    ramp = CaptionClock("train-v1", lambda _caption: peers)
    b = responsive(a, peers)
    assert b.frames < a.frames
    fields = ramp.author(q, "twist")
    assert q == shot()
    restored = Program.author(fields)
    assert a.key_count == b.key_count
    np.testing.assert_array_equal(b.execute(), restored.execute())
    clock = dict(zip(instants(a), instants(b), strict=True))
    for name, values in a.tracks.items():
        for row, changed in zip(values, b.tracks[name], strict=True):
            assert changed == [clock[row[0]], *row[1:]]
    assert fields["focus"] == fields["relations"][0][-1] == fields["poses"][1]
    assert fields["phases"][1][0] == fields["relations"][1][1]
    assert ramp.author({**q, "events": [19]}, "turn")["frames"] == 71
    rec = Recipe("test-writer", clock=ramp)
    assert rec.compile(json.dumps(q), caption="turn")[0].frames < 71
    with pytest.raises(ValueError, match="caption"):
        rec.compile(json.dumps(q))


def test_clock_avoids_fast_tangents_and_bound_programs():
    q = shot()
    q["body"][1][1] = 147
    p = Program.author(q)
    limits = (2.0, 4.0, 6.0, 6.0)
    y = pace(p, 16, limits=limits)
    assert y.frames > 16
    assert np.all(rates(y).max(0) <= np.maximum(rates(p).max(0), limits) + 0.001)
    q["bindings"] = [
        {"joint": "Lhand", "start": 0, "end": 19, "track": [[0, 0, 1, 0.4]]}
    ]
    assert CaptionClock("test", lambda s: pytest.fail(s)).author(q, "hold") == q
    with pytest.raises(ValueError, match="Bound"):
        pace(Program.author(q), 20)
    assert prior(50, []) == 50
    assert prior(50, [(0.6, 800)] * 8, cap=1.4) == 70
    with pytest.raises(ValueError, match="descending"):
        prior(30, [(0.2, 50), (0.7, 40)])


def _plant():
    q = {
        "frames": 49,
        "root": [[0, 0, 0.62, 0], [48, 0, 0.62, 0]],
        "body": [[0, 0, 60, 0], [48, 0, 60, 0]],
        "arms": [
            [
                [0, 0.2, -0.1, 0.2],
                [18, 0.2, -0.53, 0.27],
                [20, 0.25, -0.55, 0.28],
                [48, 0.18, -0.02, 0.1],
            ],
            [[0, -0.2, 0, 0.15]],
        ],
        "feet": [[[0, 0.1, 0.07, 0]], [[0, -0.1, 0.07, 0]]],
        "relations": [["Lhand", 18, 20]],
    }
    return q


@pytest.mark.parametrize("mode", ["plant", "slide"])
def test_retime_preserves_palm_identity_and_marker(mode):
    from motius.coarse.api import compile_program
    from motius.coarse.tempo import support_clock

    src = _plant()
    clock = CaptionClock("fast", lambda c: [(1.0, 13)] * 8, 1.0, 5.0, (1e4,) * 4)
    base = compile_program(src, palms=mode)
    assert len(base.bindings) == 1
    raw = clock.author(src, "drop")
    early = compile_program(raw, palms=mode)
    assert not early.bindings
    rec = Recipe("sample", clock=clock, palms=mode)
    result, _ = rec.compile(json.dumps(src), caption="drop")
    assert result.frames == raw["frames"] < src["frames"]
    (a,) = result.bindings
    b = base.bindings[0]
    assert a["end"] - a["start"] >= 2
    assert [a["start"], a["end"]] == list(instants(result)[1:-1])
    np.testing.assert_allclose(
        np.array(a["track"])[[0, -1], 1:], np.array(b["track"])[[0, -1], 1:], atol=1e-7
    )
    assert a["orientation"][0][1:] == b["orientation"][0][1:]
    assert a["marker"] == b["marker"]
    assert a["palm_support"] == mode
    assert src == _plant()
    different = clock.author(src, "drop")
    different["arms"][0][0][1] += 0.05
    with pytest.raises(ValueError, match="matching track"):
        support_clock(base, compile_program(different))
    with pytest.raises(ValueError, match="only carries"):
        support_clock(result, base)


def test_retime_never_creates_support_or_touches_explicit_scene():
    from motius.coarse.api import compile_program

    q = _plant()
    q["relations"][0][-1] = 19
    slow = CaptionClock("slow", lambda c: [(0.99, 190)] * 8, 1.0, 5.0, (1e4,) * 4)
    rec = Recipe("sample", clock=slow, palms="plant")
    a, _ = rec.compile(json.dumps(q), caption="slow")
    assert not a.bindings and a.frames > q["frames"]
    q["bindings"] = [{"joint": "Lhand", "start": 18, "end": 29, "track": [[18, 0.1, 0.2, 0.3]]}]
    b, _ = rec.compile(json.dumps(q), caption="slow")
    before = compile_program(q, palms="plant")
    assert b.to_dict() == before.to_dict() and b.frames == q["frames"]
