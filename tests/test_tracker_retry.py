import numpy as np
import pytest

from motius.models.flowhmr.streaming.tracker import StreamingPersonTracker


def frame(rgb):
    image = np.full((180, 240, 3), 65, np.uint8)
    image[:12] = (57, 73, 50)
    if rgb is not None:
        image[30:150, 100:140] = rgb
        image[35:147:7, 108:132] //= 2
    return image


@pytest.mark.parametrize("recover", [4, 5, 9, 12, 99])
@pytest.mark.parametrize("other", [False, True])
def test_recheck_keeps_miss_clock(recover, other):
    tracker = StreamingPersonTracker()
    calls = []
    person = (242, 36, 0)
    impostor = (0, 39, 220)

    def detector(crop):
        calls.append(t)
        if gone and not other:
            return np.empty((0, 6), np.float32)
        return np.array([[208, 156, 69, 208, 1, 0.91]], np.float32)

    for t in range(16):
        gone = 3 <= t < recover
        px = (impostor if other else None) if gone else person
        state = tracker.step(frame(px), detector)
        if gone and t < 6:
            assert state.age == t
            assert tracker._tracker.miss == 1
        if gone:
            assert state.visible == (t < 6)
            assert state.age == t
            assert not state.reacquired
        if t == recover:
            assert state.visible and state.age == 0
            assert state.reacquired == (t >= 6)
    assert calls[:3] == [0, 3, 4]
    if recover > 5:
        assert all(i % 3 == 0 or i in (4, 5) for i in calls)


def test_blank_input_blocks_until_a_person_is_measured():
    tracker = StreamingPersonTracker()
    for t in range(48):
        blank = 8 <= t < 26
        im = frame((232, 71, 25))
        if t == 0:
            im //= 7
        if blank:
            im[:] = (31, 55, 92)

        def detect(crop, blank=blank, t=t):
            if blank:
                return np.empty((0, 6), np.float32)
            return np.array(
                [[208, 156, 69, 208, 1, 0.54 if t == 0 else 0.94]], np.float32
            )

        state = tracker.step(im, detect)
        assert state.visible == (t < 8 or t >= 27)
        assert state.reacquired == (t == 27)


def test_missed_compact_detection_is_not_a_far_bystander():
    tracker = StreamingPersonTracker()
    for t in range(30):

        def detect(crop, t=t):
            height = 208 if t < 21 else 91
            return np.array([[208, 156, height * 0.35, height, 1, 0.90]], np.float32)

        r = tracker.step(frame((242, 36, 0)), detect)
        assert r.visible == (t < 24)
