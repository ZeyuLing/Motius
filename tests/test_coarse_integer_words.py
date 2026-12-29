"""A bare cardinal word can be case folded only in an elapsed pose coordinate."""

import json

import pytest
from motius.coarse.native import Recipe
from motius.coarse.row_recovery import recover


def text():
    pose = [
        [0, 88, 0],
        [0, 0, 0, 0, 0, 0],
        [25, 4, 13],
        [-25, 4, 13],
        [12, 7, 50],
        [-12, 7, -19],
    ]
    a = [0, 'Fifty "NINETY" and 十', *pose]
    b = [5, "forty", *pose[:-2], [12, 7, 14], [-12, 8, 50]]
    return json.dumps(
        {"rows": [a, b], "palms": []}, ensure_ascii=False, separators=(",", ":")
    )


@pytest.mark.parametrize(
    "word,n",
    [
        ("Fifty", 50),
        ("FIFTY", 50),
        ("FiFTy", 50),
        ("fifty", 50),
        ("NINE", 9),
        ("Seventeen", 17),
        ("Zero", 0),
        ("Ninety", 90),
    ],
)
def test_digit_words_in_pose_vectors_preserve_spelling_and_offsets(word, n):
    data = text().replace(",50]", ", " + word + "]")
    result, offset, edits = recover(data)
    assert result == json.loads(text().replace(",50]", f",{n}]"))
    assert offset is None
    assert edits == [
        {
            "action": "integer",
            "row": i,
            "column": 6 + i,
            "coordinate": 2,
            "at": data.index(
                ", " + word + "]", data.index("],[" + str(i * 5) + ",") if i else 0
            )
            + 2,
            "word": word,
            "value": n,
        }
        for i in range(2)
    ]
    with pytest.raises(json.JSONDecodeError):
        Recipe("example", notation="keyframes").parse(data)
    opt = Recipe("example", notation="keyframes", recover_rows=True)
    assert opt.parse(data) == (result, offset, edits)


@pytest.mark.parametrize(
    "bad",
    [
        "Fourteenish",
        "TEN metres",
        "FiFtY1",
        "Two-Ten",
        "fıfty",
        "١Fifty",
        "+Fifty",
        "-Fifty",
        "Tens",
        "None",
        "One Hundred",
        "Fifty.00",
        "Four five",
    ],
)
def test_malformed_words_do_not_gain_numeric_meaning(bad):
    with pytest.raises((ValueError, TypeError)):
        recover(text().replace(",50]", ", " + bad + "]"))


@pytest.mark.parametrize(
    "before,after",
    [
        ('[5,"forty"', '[Five,"forty"'),
        ('"forty"', "Forty"),
        ('"palms":[]', '"palms":[["L",One,1]]'),
        ('"palms":[]', '"palms":[Fifty]'),
        ('"palms":[]', '"palms":[],"event":One'),
        ('"palms":[]', '"palms":[],"grip":[Four,Five,Three]'),
    ],
)
def test_never_repair_time_labels_and_non_pose_values(before, after):
    t = text().replace(before, after)
    assert t != text()
    with pytest.raises((ValueError, TypeError)):
        recover(t, repair_array=True)


def test_numeric_strings_and_escaped_quoted_text_are_unchanged():
    t = text()
    assert recover(t) == (json.loads(t), None, [])
    with pytest.raises((ValueError, TypeError)):
        recover(t.replace(",50]", ',"Fifty"]'))
