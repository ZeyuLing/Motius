"""Clock selection is decided by the free text and the pose rows."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from motius.coarse.duration import header_frames, set_duration
from motius.coarse.native import Recipe
from motius.coarse.program import Program
from motius.coarse.tempo import instants


@pytest.mark.parametrize(
    "text,count",
    [
        ("约2.43秒，屈膝转身。", 73),
        ("全长约1.17秒。翻身。", 35),
        (" 全程约3秒，第一秒挥手", 90),
        ("时长：２．５秒，末尾落地", 75),
        ("3.05秒。", 92),
        ("动作时长为0.15秒。", 5),
        ("Duration: 1.05s. Move.", 32),
        ("Total duration is 3.25 seconds, then stop.", 98),
        ("about 1.5s; turn", 45),
        (" 2 seconds\nRaise an arm", 60),
        ("1.20s", 36),
    ],
)
def test_read_header(text, count):
    assert header_frames(text) == count


@pytest.mark.parametrize(
    "text",
    [
        "3秒后回身。",
        "在0.4秒达到最高点",
        "0.3秒时左脚落地",
        "约1.2秒内挥三次",
        "足部停3秒，随后向前走",
        "0.3秒至0.9秒",
        "时长1-2秒",
        "5分钟",
        "almost 3s",
        "After 1s, wave.",
        "3s into the jump",
        "duration: three seconds",
        "0.3 seconds before impact",
        "-1s",
        "",
    ],
)
def test_event_or_unrecognized(text):
    assert header_frames(text) is None


def source(palms=None, events=None):
    rows = [
        [
            0,
            "start",
            [0, 88, 0],
            [0, 12, 0, 0, 0, 0],
            [20, 5, 30],
            [-20, 5, 30],
            [10, 8, 0],
            [-10, 8, 0],
        ],
        [10, "turn", [0, 90, 50], [180, 10, 7, 2, 3, 1], "=", "=", "=", "="],
        [20, "finish", [0, 91, 90], [360, 8, 1, 0, 2, 3], "=", "=", "=", "="],
    ]
    doc = {"rows": rows, "palms": palms or []}
    if events is not None:
        doc["events"] = events
    return json.dumps(doc)


def recipe(**kwargs):
    return Recipe("writer-v1", notation="keyframes", **kwargs)


def test_elastic_time_respects_rows_and_unwrapped_rotation():
    a = recipe()
    b = replace(a, duration_header=True)
    caption = "全长约2秒，旋转。"
    assert a.prompt(caption) == b.prompt(caption)
    rig = SimpleNamespace(as_dict=dict)
    base = a.identity(rig)
    assert "duration_header" not in base
    assert b.identity(rig) == dict(base, duration_header=1)
    x = a.compile(source(), caption=caption)[0]
    original = x.to_dict()
    y = b.compile(source(), caption=caption)[0]
    assert x.frames == 31 and y.frames == 60
    assert list(instants(y)) == [0, 20, 59]
    assert all(int(t) in y.events for t in instants(y))
    np.testing.assert_allclose(
        x.execute()[instants(x)], y.execute()[instants(y)], atol=1.0e-5
    )
    assert y.execute()[-1, 3] == pytest.approx(2 * np.pi)
    assert Program.from_dict(y.to_dict()).to_dict() == y.to_dict()
    assert set_duration(x, 31) is x
    assert set_duration(x, 60).to_dict() == y.to_dict()
    assert x.to_dict() == original


def test_clock_is_only_called_for_unmarked_text():
    class Free:
        calls = 0

        def author(self, obj, caption, render):
            self.calls += 1
            return obj

    clock = Free()
    a = recipe(duration_header=True, clock=clock)
    assert a.compile(source(), caption="约1.5秒。向前走")[0].frames == 45
    assert clock.calls == 0
    assert a.compile(source(), caption="1.5秒时抬手")[0].frames == 31
    assert clock.calls == 1


def test_event_edit_conflict():
    a = recipe(duration_header=True)
    with pytest.raises(ValueError, match="explicit event"):
        a.compile(source(events=[10]), caption="约3秒，转")
    p = a.compile(source(events=[10]), caption="约1.03秒，转")[0]
    assert 10 in p.events


def hand():
    p = recipe().compile(source())[0]
    return replace(
        p,
        bindings=[
            {
                "joint": "Lhand",
                "space": "world",
                "start": 0,
                "end": 10,
                "palm_support": "plant",
                "marker": [0.0, 0.04, 0.08],
                "orientation": [[0, 0.0, 0.0, 0.0, 1.0]],
                "track": [[0, 0.3, 0.05, 0.3]],
            }
        ],
    )


def test_hand_target_carried_once():
    p = hand()
    y = set_duration(p, 60)
    q = y.bindings[0]
    r = p.bindings[0]
    assert y.frames == 60
    assert (q["start"], q["end"]) == (0, 20)
    assert (
        q["track"] == r["track"]
        and q["orientation"] == r["orientation"]
        and q["marker"] == r["marker"]
    )
    assert r["end"] == 10
    with pytest.raises(ValueError, match="palm support"):
        set_duration(p, 3)
    with pytest.raises(ValueError, match="distinct poses"):
        set_duration(p, 2)
    del r["palm_support"]
    with pytest.raises(ValueError, match="scene"):
        set_duration(p, 5)


def test_invalid_options():
    with pytest.raises(ValueError):
        Recipe("w", notation="tracks", duration_header=True)
    with pytest.raises(ValueError):
        recipe(duration_header="yes")
    with pytest.raises(ValueError):
        recipe(duration_header=True, annotator="v1")
    assert recipe(duration_header=True).compile(source())[0].frames == 31
    with pytest.raises(TypeError):
        header_frames(None)
    with pytest.raises(ValueError):
        header_frames("时长0秒。")
    with pytest.raises(ValueError):
        set_duration(hand(), True)
