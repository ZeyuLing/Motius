"""Frame-by-frame selected-person tracking without a detector dependency."""

import numpy as np
import pytest

from motius.models.flowhmr.streaming.tracker import StreamingPersonTracker

EMPTY = np.empty((0, 5), dtype=np.float32)


def scene(x=59, y=179):
    image = np.full((180, 240, 3), 65, np.uint8)
    det = []
    for center, rgb, score in ((y, (0, 40, 225), 0.97), (x, (245, 55, 0), 0.91)):
        if center is None:
            continue
        image[25:145, center - 18 : center + 18] = rgb
        image[30:142:7, center - 12 : center + 12] //= 2
        det.append([center - 18, 25, center + 18, 145, score])
    return image, np.asarray(det, dtype=np.float32).reshape(-1, 5)


def center(result):
    return (result.box[0] + result.box[2]) / 2


def test_pause_and_resume_do_not_switch_to_distractor():
    track = StreamingPersonTracker(scene()[1][1, :4])
    for t in range(12):
        result = track.step(*scene(59 + t, 179 - t))
        assert result.visible
        assert abs(center(result) - (59 + t)) < 2
    for t in range(11):
        result = track.step(*scene(None, 168 - t * 7))
        assert result.age == t + 1
        assert result.visible == (t < 5)
        assert not result.reacquired
    result = track.step(*scene(74, 151))
    assert result.visible and result.reacquired
    assert abs(center(result) - 74) < 3
    assert not track.step(*scene(74, 151)).reacquired


def test_cold_start_and_reset():
    track = StreamingPersonTracker()
    for k in range(10):
        result = track.step(*scene(None, None))
        assert result.age == k + 1 and not result.visible
    assert track.step(*scene()).visible
    track.reset(scene()[1][0, :4])
    assert center(track.step(*scene())) == pytest.approx(179, abs=1)
    track.reset()
    assert not track.step(*scene(None, None)).visible


def test_sparse_detection_and_causal_replay():
    calls = []

    def detector(patch):
        assert patch.shape == (1, 3, 416, 416)
        assert patch.dtype == np.float32
        calls.append(patch.sum())
        return np.array([[208, 156, 60, 208, 1, 0.91]], np.float32)

    tracker = StreamingPersonTracker()
    first = [tracker.step(scene()[0], detector) for _ in range(11)]
    assert len(calls) == 4
    assert [x.age for x in first] == [i % 3 for i in range(11)]
    tracker.reset()
    for t in range(8):
        np.testing.assert_array_equal(
            tracker.step(scene()[0], detector).box, first[t].box
        )


def test_reject_invalid_input():
    with pytest.raises(ValueError):
        StreamingPersonTracker([0, 0, -1, 40])
    tracker = StreamingPersonTracker()
    with pytest.raises(ValueError):
        tracker.step(scene()[0].astype(float), EMPTY)
    with pytest.raises(ValueError):
        tracker.step(scene()[0], EMPTY[:, :4])
    result = tracker.step(scene()[0], np.array([[0, 1, np.nan, 20, 0.99]]))
    assert not result.visible and np.isfinite(result.box).all()
    with pytest.raises(ValueError):
        tracker.step(scene()[0][::2], EMPTY)
