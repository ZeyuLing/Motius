"""Round-trip tests for opt-in lexical repairs of relative pose rows."""

import json

import pytest
from motius.coarse.keyframes import decode
from motius.coarse.row_numbers import normalize_numbers
from motius.coarse.row_recovery import recover


def sample():
    pose = [
        [0, 88, 0],
        [0, 0, 0, 0, 0, 0],
        [24, 1, 12],
        [-24, 1, 12],
        [11, 7, 2],
        [-11, 7, -3],
    ]
    rows = [[0, 'ready, twenty-five] "four"', *pose], [4, "hold, sixty]", *pose]]
    return json.dumps(
        {"rows": rows, "palms": []}, ensure_ascii=False, separators=(",", ":")
    )


@pytest.mark.parametrize(
    "token,n",
    [
        ("Seventy-Five", 75),
        ("eighty-one", 81),
        ("twenty-three", 23),
        ("NINETy-Nine", 99),
        ("zero", 0),
        ("sixteen", 16),
        ("- twenty-six", -26),
        ("-FOUR", -4),
        ("-\n thirty-one", -31),
    ],
)
def test_lexical_numbers_do_not_change_labels(token, n):
    src = sample().replace("[24,1,12]", f"[24, {token},12]")
    restored, actions = normalize_numbers(src)
    assert restored == src.replace(f"[24, {token},12]", f"[24, {n},12]")
    assert len(actions) == 2
    for idx, act in enumerate(actions):
        assert act["row"] == idx and act["column"] == 4 and act["coordinate"] == 1
        assert src[act["at"] : act["at"] + len(token)] == token and act["value"] == n
    assert normalize_numbers(restored) == (restored, [])
    assert decode(json.loads(restored)) == decode(
        json.loads(src.replace(f", {token},12]", f", {n},12]"))
    )


def test_elapsed_word_is_opt_in():
    src = (
        sample()
        .replace('[4,"hold', '[ thirty,"hold')
        .replace("[-24,", "[- twenty-four,")
    )
    with pytest.raises(ValueError):
        normalize_numbers(src)
    with pytest.raises(ValueError):
        recover(src)
    fixed, log = normalize_numbers(src, elapsed=True)
    assert json.loads(fixed)["rows"][1][0] == 30
    assert [e["action"] for e in log] == ["integer", "elapsed_integer", "integer"]
    assert log[1]["coordinate"] is None
    assert normalize_numbers(sample()) == (sample(), [])


@pytest.mark.parametrize("bad", ["- zero", "zero", "one hundred", "4.4", "two times"])
def test_invalid_duration_stays_invalid(bad):
    with pytest.raises((TypeError, ValueError)):
        normalize_numbers(
            sample().replace('[4,"hold', "[" + bad + ',"hold'), elapsed=True
        )


@pytest.mark.parametrize(
    "bad",
    [
        "one-three",
        "twenty-zero",
        "Ten-one",
        "thirty-ten",
        "sixty-seventeen",
        "plus two",
        "+two",
        "1six",
        "Twenty One",
        "fıve",
        "nine point two",
        "two.5",
        "forty-five cm",
        "[twenty]",
        "NaN",
        "null",
        "-Infinity",
        '"seventeen"',
    ],
)
def test_ambiguous_and_typed_values_rejected(bad):
    with pytest.raises((ValueError, TypeError)):
        normalize_numbers(sample().replace("[24,1,12]", f"[24,{bad},12]"), elapsed=True)


@pytest.mark.parametrize(
    "bad",
    [
        '"palms":[["L",zero,1]]',
        '"grips":[four]',
        '"bindings":[{"end":ten}]',
        '"events":[ten]',
        '"keys":[]',
        '"extra":"__motius_spelled_integer__"',
        '"palms":[],"palms":[]',
        '"extra":{"nested":nine}',
    ],
)
def test_never_touch_other_fields(bad):
    with pytest.raises((ValueError, TypeError)):
        normalize_numbers(sample().replace('"palms":[]', bad), elapsed=True)
