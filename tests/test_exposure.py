import numpy as np
import pytest

from motius.models.flowhmr.streaming.exposure import (
    ExposureCorrector,
    ExposureTracker,
    _detect,
)
from motius.models.flowhmr.streaming.tracker import PersonTrack


def rgb():
    image = np.full((180, 240, 3), 65, np.uint8)
    image[:12] = (57, 73, 50)
    image[30:150, 100:140] = (242, 36, 17)
    image[35:147:7, 108:132] //= 2
    return image


def test_gain_reset_and_prefix():
    frame = rgb()
    dim = frame // 3
    before = dim.copy()
    stream = ExposureCorrector()
    first = stream.step(frame)
    assert first is frame
    corrected = stream.step(dim)
    assert 2.8 < stream.factor < 3.2
    assert np.abs(corrected.astype(float) - frame).mean() < 2
    np.testing.assert_array_equal(dim, before)
    gain = stream.factor
    for color in ((0, 0, 0), (23, 59, 78), (252, 251, 255)):
        blank = np.full_like(dim, color)
        assert stream.step(blank) is blank
        assert stream.factor == 1.0
    np.testing.assert_array_equal(stream.step(dim), corrected)
    assert stream.factor == gain
    assert stream.step(frame) is frame
    assert stream.factor == 1.0
    for _ in range(8):
        stream.step(np.flip(frame, axis=1))
    stream.reset()
    assert stream.factor == 1.0
    assert stream.step(dim) is dim
    stream.reset()
    stream.step(frame)
    np.testing.assert_array_equal(stream.step(dim), corrected)


def test_validation_preserves_state():
    state = ExposureCorrector()
    frame = rgb()
    state.step(frame)
    for bad in [None, frame[..., 0], frame[:1], frame.astype(float), frame[:, :, :2]]:
        with pytest.raises(ValueError, match="uint8"):
            state.step(bad)
    with pytest.raises(ValueError, match="reset"):
        state.step(frame[:90])
    assert state.step(frame // 6).max() <= 4 * (242 // 6)
    assert state.factor == 4.0
    state.reset()
    assert state.step(frame[:90]).shape == (90, 240, 3)


@pytest.mark.parametrize(
    "factor,age,conf,count",
    [
        (1.0, 5, 0.1, 1),
        (4.0, None, 0.1, 1),
        (4.0, 2, 0.45, 1),
        (2.8, 2, 0.44, 2),
        (2.8, 3, 0.91, 2),
        (3.35, 3, 0.91, 3),
        (4.0, 1, 0.40, 3),
    ],
)
def test_extra_views_share_one_frame_and_undo_transform(factor, age, conf, count):
    buffer = np.zeros((1, 8), np.float32)
    patch = np.linspace(0, 255, 3 * 64 * 96, dtype=np.float32).reshape(1, 3, 64, 96)
    data = []

    def detect(x):
        assert x.flags.c_contiguous
        data.append(x.copy())
        cx, cy = [(11, 28), (77, 31), (35, 29)][len(data) - 1]
        buffer[0, :6] = [cx, cy, 38, 69, 1.0, conf]
        return buffer

    previous = None if age is None else PersonTrack(np.zeros(4), 1.0, age, True, False)
    out = _detect(patch, detect, factor, previous)
    assert len(data) == count and out.shape == (count, 6)
    np.testing.assert_array_equal(out[:, :2], [[11, 28], [19, 31], [33, 27]][:count])
    if count > 1:
        np.testing.assert_array_equal(data[1], patch[..., ::-1])
    if count == 3:
        assert (data[2][..., :2, :] == 114).all()
        np.testing.assert_array_equal(data[2][..., 2:, 2:], patch[..., :-2, :-2])
        np.testing.assert_array_equal(buffer[0, :2], [35, 29])


def test_tracker_sparse_outage_reacquisition_and_reset():
    calls = []

    def detect(x):
        calls.append(t)
        if blank:
            return np.empty((0, 6), np.float32)
        return np.array([[208, 156, 69, 208, 1, 0.91]], np.float32)

    stream = ExposureTracker(detect)
    frame = rgb()
    recorded = []
    for _ in range(2):
        stream.reset()
        assert stream.factor == 1.0
        calls.clear()
        for t in range(25):
            blank = 8 <= t < 15
            original = frame if t < 5 else frame // 4
            image, state = stream.step(np.zeros_like(frame) if blank else original)
            if blank:
                assert not state.visible and not image.any()
                assert stream.factor == 1.0
            elif t >= 5:
                assert image.max() > 200 and stream.factor > 3.35
            if t == 15:
                assert state.visible and state.reacquired
            recorded.append((state.age, state.visible, tuple(state.box), stream.factor))
        assert calls[:3] == [0, 3, 6]
        assert calls.count(9) == 1 and calls.count(12) == 1 and calls.count(15) == 3
    assert recorded[:25] == recorded[25:]


def test_invalid_output_and_empty_matrix():
    prior = PersonTrack(np.zeros(4), 0.3, 3, False, False)
    patch = np.zeros((1, 3, 416, 416), np.float32)
    with pytest.raises(ValueError, match="6 columns"):
        _detect(patch, lambda x: np.zeros((1, 4)), 3.8, prior)
    assert _detect(patch, lambda x: np.zeros((0, 7)), 4.0, prior).shape == (0, 6)
