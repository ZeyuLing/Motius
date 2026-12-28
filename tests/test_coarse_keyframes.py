"""Co-timed poses, preserved support and a writer contract shared by training and inference."""

import json

import numpy as np
import pytest

from motius.coarse.api import compile_program, execution
from motius.coarse.keyframes import decode, encode
from motius.coarse.kinematics import BODY, BODY73, PARENT, Rig
from motius.coarse.native import Recipe, build, digest, jobs, request
from motius.coarse.program import condition


def phrase():
    return {
        "rows": [
            [
                0,
                "down",
                [0, 79, 0],
                [0, 17, 0, 7, 0, 0],
                [28, 13, 25],
                [-28, 12, 28],
                [10, 7, 10],
                [-10, 7, -9],
            ],
            [
                12,
                "swing",
                [2, 82, 5],
                [8, 6, 12, 0, 1, 1],
                "=",
                [-22, 44, 47],
                "=",
                [-9, 18, 14],
            ],
            [
                7,
                "land",
                [2, 85, 12],
                [11, 8, 16, 5, 1, 2],
                [28, 15, 14],
                [-17, 37, 48],
                "=",
                [-8, 7, 29],
            ],
            [43, "pause", "=", "=", "=", "=", "=", "="],
        ],
        "palms": [],
    }


def test_clock_keeps_repeated_values_and_contact_indices():
    data = phrase()
    data["palms"] = [["L", 1, 2]]
    q = decode(data)
    assert q["relations"] == [["Lhand", 12, 19]]
    assert q["frames"] == 63
    assert len(q["feet"][0]) == 2
    p = compile_program(data)
    assert p.events == [0, 12, 19, 62]
    c = p.execute()
    np.testing.assert_allclose(
        c[:, 15:18], np.tile([0.10, 0.07, 0.10], (63, 1)), atol=1.0e-6
    )
    np.testing.assert_allclose(
        c[19:], np.broadcast_to(c[19], c[19:].shape), atol=1.0e-6
    )
    data["rows"][2][0] += 270
    assert compile_program(data).frames == 333
    assert decode(data)["relations"] == [["Lhand", 12, 289]]
    # Labels do not select a predefined action or modify the observation.
    u = condition(compile_program(data).execute())
    data["rows"][1][1] = "unknown verb"
    np.testing.assert_array_equal(condition(compile_program(data).execute()), u)


def test_integer_inverse_and_unwrapped_turn():
    r = phrase()
    for row, theta in zip(r["rows"], [0, 151, 310, 360], strict=True):
        row[3] = [theta, 7, 12, 3, 0, 1]
    g = compile_program(r).execute()
    z = encode(g, stride=6, events=[12, 19], tolerance=0.025)
    q = compile_program(z)
    assert {0, 12, 19, 62} <= set(q.events)
    y = q.execute()
    k = np.array(q.events)
    np.testing.assert_allclose(y[k, :3], g[k, :3], atol=0.00501)
    np.testing.assert_allclose(y[k, 9:21], g[k, 9:21], atol=0.00501)
    np.testing.assert_allclose(y[k, 3:9], g[k, 3:9], atol=np.radians(0.501))
    assert y[-1, 3] == pytest.approx(2 * np.pi)
    assert compile_program(encode(g[:1])).frames == 1


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["rows"][1].__setitem__(0, 0),
        lambda d: d["rows"][1].__setitem__(0, 1.5),
        lambda d: d["rows"][0].__setitem__(2, "="),
        lambda d: d["rows"][1].__setitem__(3, [0, 1]),
        lambda d: d["rows"][0].__setitem__(4, [0, np.nan, 0]),
        lambda d: d["palms"].append(["L", 1, 5]),
        lambda d: d.__setitem__("scene", {}),
    ],
)
def test_checked_clock(change):
    r = phrase()
    change(r)
    with pytest.raises(ValueError):
        decode(r)


def author_rig():
    names = [str(i) for i in range(73)]
    parents = np.arange(-1, 72)
    bones = np.zeros((73, 3), np.float32)
    bones[1:, 2] = 0.07
    for j, k in enumerate(BODY73):
        names[k] = BODY[j]
        parents[k] = -1 if not j else BODY73[PARENT[j]]
    return Rig(names, parents, bones)


def test_bank_preserves_midpoint_and_request(tmp_path):
    rig = author_rig()
    recipe = Recipe("a", notation="keyframes")
    r = {"key": "row", "asset": "a", "split": "train", "caption": "perform"}
    one = next(jobs([r], "a", "train", "keyframes"))
    raw = json.dumps(phrase())
    one.update(response=raw, response_sha=digest(raw))
    assert one["prompt"] == request("perform", "keyframes")
    assert one["prompt"] != request("perform")
    q, _ = recipe.compile(raw)
    c, x, _ = execution(q, rig, **recipe.options)
    assert c[0, 1] == pytest.approx(0.79)
    build([one], tmp_path / "bank", rig, recipe)
    with np.load(tmp_path / "bank" / "train.npz") as z:
        np.testing.assert_array_equal(condition(x), z["observations"])
    with pytest.raises(ValueError, match="Unmatched prompt"):
        build([one], tmp_path / "wrong", rig, Recipe("a"))


def test_subcentimetre_rows_round_trip_measured_poses():
    x = compile_program(phrase()).execute()
    x[:, :3] += 0.0329
    x[:, 9:21] -= 0.0772
    x[:, 3:9] += np.radians(0.376)
    packed = encode(x, events=[3, 16], decimals=1)
    q = compile_program(json.loads(json.dumps(packed)))
    t = q.events
    assert {3, 16}.issubset(t)
    v = q.execute()
    np.testing.assert_allclose(v[t, :3], x[t, :3], atol=0.000501)
    np.testing.assert_allclose(v[t, 9:21], x[t, 9:21], atol=0.000501)
    np.testing.assert_allclose(v[t, 3:9], x[t, 3:9], atol=np.radians(0.0501))
    for invalid in (-1, True, 5, 1.5):
        with pytest.raises(ValueError):
            encode(x, decimals=invalid)


def test_world_bounds_on_compiled_program_and_interval():
    from motius.coarse.keyframes import encode_bounded
    from motius.coarse.program import positions

    x = compile_program(phrase()).execute()
    x[:, :3] += 0.00132
    x[14, 9] += 0.178
    x[:, 3] += np.linspace(0.017, 8 * np.pi, len(x)) ** 1.1
    radius = np.full(len(x), 0.018)
    radius[8:18] = 0.004
    packed = encode_bounded(x, events=[15, np.int64(60)], position=radius, angle=2.0)
    y = compile_program(json.loads(json.dumps(packed)))
    assert {15, 60} <= set(y.events)
    wire = y.execute()
    assert np.all(
        np.linalg.norm(positions(x) - positions(wire), axis=2).max(1) <= radius
    )
    assert np.all(np.linalg.norm(wire[:, :3] - x[:, :3], axis=1) <= radius)
    assert np.rad2deg(np.max(abs(wire[:, 3:9] - x[:, 3:9]))) <= 2.0
    assert len(encode_bounded(np.repeat(x[[0]], 400, 0))["rows"]) == 2
    assert len(encode_bounded(x[:1])["rows"]) == 1
    for bad in (
        {"events": [-1]},
        {"events": [0.75]},
        {"position": 0},
        {"angle": np.nan},
        {"position": 0.000001},
        {"position": [1, 1]},
    ):
        with pytest.raises(ValueError):
            encode_bounded(x, **bad)


def test_bounded_training_and_inversion_share_the_pose_clock(tmp_path, monkeypatch):
    import sys

    from motius.coarse.__main__ import cli
    from motius.coarse.api import invert
    from motius.coarse.prepare import convert_arrays

    t = np.linspace(0, 2 * np.pi, 47)
    q = np.zeros((len(t), 24, 4), np.float32)
    q[:, :, 0] = 1
    q[:, 0, 0] = np.cos(t / 2)
    q[:, 0, 2] = np.sin(t / 2)
    root = np.stack(
        [0.4 * t, 0.89 + 0.035 * np.sin(2 * t), 0.8 * np.cos(t)], -1
    ).astype("f")
    bones = np.zeros((24, 3), np.float32)
    bones[1:, 2] = 0.075
    packet = invert(root, q, BODY, PARENT, bones, as_rows=True, detail=True)
    replay = compile_program(json.loads(json.dumps(packet)))
    d = {
        "q": q,
        "root": root,
        "parents": np.array(PARENT),
        "names": np.array(BODY),
        "offsets": bones[None],
        "sizes": [len(q)],
        "records": np.frombuffer(
            json.dumps(
                [{"key": "r", "asset": "f", "project": "k", "text": "turn"}]
            ).encode(),
            np.uint8,
        ),
    }
    bank, items = convert_arrays(d, bounded=True)
    np.testing.assert_array_equal(bank["times"][: len(replay.events)], replay.times)
    assert len(replay.events) == items[0]["codec"][0][0]
    np.testing.assert_allclose(
        bank["views"][:, 0, :83].astype("f"),
        condition(replay.execute()),
        atol=1e-3,
        rtol=0.001,
    )
    assert items[0]["codec"][0][2] <= 18.001
    assert items[0]["codec"][1][2] <= 40.001
    source = tmp_path / "clip.npz"
    target = tmp_path / "rows.json"
    np.savez(
        source, root=root, q=q, names=d["names"], parents=d["parents"], offsets=bones
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["program", "invert", str(source), str(target), "--rows", "--detail"],
    )
    cli()
    assert json.loads(target.read_bytes()) == packet


def test_mathematical_minus_is_explicit_and_audited():
    from dataclasses import replace

    from motius.coarse.native import numeric_minus

    raw = phrase()
    raw["rows"][0][1] = '前−3"−9\\−42'
    source = json.dumps(raw, ensure_ascii=False).replace("-", "−")
    normalized, offsets = numeric_minus(source)
    assert len(offsets) == source.count("−") - 3 > 1
    assert all(source[i] == "−" and normalized[i] == "-" for i in offsets)
    assert json.loads(normalized) == raw
    base = Recipe("one", notation="keyframes", repair=True)
    with pytest.raises(json.JSONDecodeError):
        base.compile(source)
    enabled = replace(base, normalize_minus=True)
    out, bracket = enabled.compile(source)
    assert bracket is None and out.to_dict() == base.compile(normalized)[0].to_dict()
    assert "numeric_minus" not in base.identity(author_rig())
    assert enabled.identity(author_rig())["numeric_minus"] == 1
    assert numeric_minus('[1e−3,"−3"]') == ('[1e-3,"−3"]', [3])
    for invalid in ["− 1", "−.9", "—1", "−NaN", "−1.", "−−8", "1−1"]:
        with pytest.raises(json.JSONDecodeError):
            json.loads(numeric_minus("[" + invalid + "]")[0])
