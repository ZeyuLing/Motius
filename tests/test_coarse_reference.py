"""Tests of reference poses, compact intervals and isolated edits."""

import json
from copy import deepcopy

import numpy as np
import pytest
from motius.coarse import reference as ref
from motius.coarse.keyframes import decode
from motius.coarse.program import condition, positions


def sample(n=41):
    v = np.zeros((n, 63))
    t = np.linspace(0.0, 1.0, n)
    v[:, 1] = 0.9 + 0.04 * np.sin(2 * np.pi * t)
    v[:, 2] = t * 0.5
    v[:, 3] = 4 * np.pi * t
    v[:, 4] = t - 0.1
    v[:, 9:12] = np.column_stack(
        (0.36 + 0.09 * np.sin(t * 31), 0.4 * t, 0.16 * np.cos(17 * t))
    )
    v[:, 12:15] = [0.25, 0.23, 0.18]
    v[:, 15:18] = [0.11, 0.07, 0.08]
    v[:, 18:21] = [-0.11, 0.07, 0.05]
    v[n // 2, 9:12] = [0.31, 0.9, 0.46]
    return v


def beats():
    return [[0, "start"], [10, "anticipation"], [20, "hit"], [40, "hold"]]


def test_sample_reference():
    x = sample()
    a = ref.materialize(x, beats())
    assert [r[0] for r in a["rows"]] == [0, 10, 10, 20]
    assert decode(a)["phases"] == beats()
    y = ref.program(a).execute()
    assert y.shape == (41, 63)
    assert not condition(y)[:, 41:].any()
    assert y[-1, 3] == pytest.approx(4 * np.pi)
    y0 = y.copy()
    x[:] = 0
    np.testing.assert_array_equal(ref.program(json.loads(json.dumps(a))).execute(), y0)


@pytest.mark.parametrize("bound", [(0.04, 8), (0.018, 4)])
def test_bounded_error_and_compact_round_trip(bound):
    x = sample()
    table = ref.materialize(x, beats(), bounds=bound)
    s = ref.compact(table)
    assert len(s["rows"]) == len(beats())
    assert any(len(r) == 9 for r in s["rows"])
    assert ref.expand(s, depth=0) == ref.materialize(x, beats())
    a = ref.expand(json.loads(json.dumps(s)))
    assert a == table
    y = ref.program(s).execute()
    np.testing.assert_array_equal(y, ref.program(table).execute())
    for p, q in [(x[:, :3], y[:, :3]), (positions(x), positions(y))]:
        assert np.linalg.norm(p - q, axis=-1).max() <= bound[0]
    assert np.rad2deg(abs(y[:, 3:9] - x[:, 3:9])).max() <= bound[1]
    typed = [k for k in decode(a)["phases"] if k[1]]
    assert typed == beats()


def test_whole_pose_edit_never_moves_the_next_named_hold():
    table = ref.materialize(sample(), beats(), bounds=(0.015, 3))
    f = ref.compact(table)
    copy = deepcopy(f)
    _, _, v = ref._parts(ref.expand(f, depth=0))
    values = v[2].astype(float) / 10
    values[[10, 13, 17]] += [12, 3, 1]
    revised = ref.change_beat(f, 2, values=values, label="accent", elapsed=20)
    t, labels, g = ref._parts(ref.expand(revised, depth=0))
    assert t.tolist() == [0, 10, 30, 50] and labels == [
        "start",
        "anticipation",
        "accent",
        "hold",
    ]
    v[2, [10, 13, 17]] += [120, 30, 10]
    np.testing.assert_array_equal(g, v)
    assert f == copy
    assert ref.program(revised).frames == 51
    assert ref.change_beat(f, 2) == f
    with pytest.raises(ValueError):
        ref.change_beat(f, 2, elapsed=1)


@pytest.mark.parametrize(
    "index,kwargs",
    [
        (True, {}),
        (9, {}),
        (-1, {}),
        (0, {"elapsed": 1}),
        (1, {"elapsed": 0}),
        (1, {"label": " "}),
        (1, {"values": [1, 2]}),
        (1, {"values": [0.0004] * 21}),
        (1, {"values": [np.inf] * 21}),
    ],
)
def test_reject_invalid_editor_arguments(index, kwargs):
    data = ref.compact(ref.materialize(sample(), beats()))
    with pytest.raises(ValueError):
        ref.change_beat(data, index, **kwargs)


def test_all_static_and_single():
    for n in (1, 2, 50):
        x = np.repeat(sample()[:1], n, axis=0)
        refs = [[j, "hold"] for j in range(n)]
        table = ref.materialize(x, refs)
        assert ref.expand(ref.compact(table)) == table
        assert len(ref.program(table).execute()) == n


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        [[0, "x"]],
        [[1, "x"], [40, "end"]],
        [[0, "x"], [40, "end"], [40, "repeat"]],
        [[0, "x"], [2.0, "y"], [40, "end"]],
        [[False, "x"], [40, "end"]],
        [[0, "x"], [41, "end"]],
        [[0, "x"], [40, "  "]],
        [[0, "a", 2], [40, "x"]],
    ],
)
def test_invalid_references(bad):
    with pytest.raises(ValueError):
        ref.materialize(sample(), bad)


def test_invalid_input():
    for q in [np.zeros((2, 20)), np.empty((0, 21)), np.full((2, 21), np.nan), [1, 2]]:
        with pytest.raises(ValueError):
            ref.materialize(q, beats())
    for v in [(-1.0, 4.0), (0.03, float("inf")), (0.04,), True]:
        with pytest.raises(ValueError):
            ref.materialize(sample(), beats(), bounds=v)
    for precision in [-1, True, 5]:
        with pytest.raises(ValueError):
            ref.materialize(sample(), beats(), decimals=precision)


def test_reject_overspecified_nested_or_partial_tables():
    f = ref.compact(ref.materialize(sample(), beats(), bounds=(0.015, 3)))
    j = next(j for j, r in enumerate(f["rows"]) if len(r) == 9)
    for bad in [
        None,
        [],
        [[0, 0]],
        [[1, 0, 2]],
        [[1, -1, 3]],
        [[1, 2**21, 1]],
        [[1, True]],
        [[1, 0], [1, 0]],
        [[99999, 0]],
        [[2] + [10**9] * 21],
    ]:
        d = deepcopy(f)
        d["rows"][j][8] = bad
        with pytest.raises(ValueError):
            ref.expand(d)
    for bad in [
        dict(f, objects=[]),
        dict(f, palms=[["R", 0, 1]]),
        {},
        {"rows": [], "palms": []},
    ]:
        with pytest.raises(ValueError):
            ref.expand(bad)
    with pytest.raises(ValueError):
        ref.expand(f, depth=-1)
    with pytest.raises(ValueError):
        ref.compact(ref.materialize(sample(), beats(), decimals=3))
    a = ref.materialize(sample(), beats())
    a["rows"][0][1] = ""
    with pytest.raises(ValueError):
        ref.compact(a)


def test_long_holds_sparse_values_and_clock():
    src = np.zeros((37, 21))
    src[:, 2] = np.arange(len(src)) * 0.002
    src[14, 9] = 0.120
    table = ref.materialize(src, [[0, "a"], [36, "b"]], bounds=(0.01, 5))
    c = ref.compact(table)
    assert len(c["rows"][1][8]) > 0 and any(len(u) < 22 for u in c["rows"][1][8])
    assert ref.expand(c) == table
    other = ref.change_beat(c, 1, elapsed=72)
    t, n, v = ref._parts(table)
    u, m, z = ref._parts(ref.expand(other))
    assert n == m
    np.testing.assert_array_equal(z, v)
    np.testing.assert_array_equal(u, t * 2)


def test_selection_uses_only_poses_and_a_short_curve_word():
    a = sample(191)
    points = [[i, str(i)] for i in (0, 12, 53, 69, 95, 112, 132, 158, 190)]
    for bounds in [None, (0.04, 8)]:
        d = ref.materialize(a, points, bounds=bounds)
        old = deepcopy(d)
        q = ref.smooth(a, d)
        nested = ref.smooth(a, ref.compact(d))
        assert old == d and q.get("blend") == nested.get("blend")
        assert q["rows"] == d["rows"]
        v = ref.program(q).execute()
        y = ref.program(nested).execute()
        np.testing.assert_array_equal(y, v)
        np.testing.assert_array_equal(
            y, ref.program(json.loads(json.dumps(nested))).execute()
        )
        x = ref.program(d).execute()
        t = [z[0] for z in decode(d)["phases"]]
        np.testing.assert_allclose(x[t], y[t], atol=1.0e-12)

        def err(p):
            return np.linalg.norm(positions(p.astype(float)) - positions(a), axis=-1)

        assert err(y).max() <= err(x).max() + 1.0e-8
        assert err(y).mean() <= err(x).mean() + 1.0e-8
        assert ref.change_beat(nested, 1, label="test")["rows"][1][1] == "test"


def test_spline_improves_curve_without_storing_new_poses():
    # Measured left wrist follows a cubic and the two feet stay planted.
    from scipy.interpolate import CubicSpline

    t = np.arange(0, 1024, 5)
    p = np.zeros((t[-1] + 1, 21))
    target = np.rint(200 * np.cos(t / 14)) / 1000
    p[:, 9] = CubicSpline(t, target, bc_type="natural")(np.arange(len(p)))
    d = ref.materialize(p, [[int(v), "beat"] for v in t])
    h = ref.smooth(p, d)
    assert len(h["blend"]) == 7
    y = ref.program(h).execute()
    assert np.abs(y[:, 9] - p[:, 9]).max() < 1.0e-6
    assert set(h) == {"rows", "palms", "blend"}
    np.testing.assert_array_equal(y[:, 15:21], p[:, 15:21])
    b = ref.change_beat(h, 2, label="edited")
    assert b["blend"] == h["blend"] and b["rows"][2][1] == "edited"
    for bad in ["123456", "a234000", 7, []]:
        with pytest.raises(ValueError):
            ref.program(dict(d, blend=bad))
    for a in [p[:-1], p[:, :20], p * np.nan]:
        with pytest.raises(ValueError):
            ref.smooth(a, d)


def test_single_smoothing():
    a = sample(1)
    d = ref.materialize(a, [[0, "hold"]])
    assert ref.smooth(a, d) == d
    np.testing.assert_array_equal(
        ref.program(dict(d, blend="2222222")).execute(), ref.program(d).execute()
    )
