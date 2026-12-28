import numpy as np

from motius.models.flowhmr.streaming.tracker import CropMargin, StreamingPersonTracker


def test_margin_does_not_bias_detection():
    m = CropMargin()
    big = np.array([10.0, 20.0, 210.0, 220.0], np.float32)
    small = np.array([50.0, 60.0, 170.0, 180.0], np.float32)
    for i in range(24):
        saved = big.copy()
        assert np.array_equal(m.crop(i, saved, True, False), big)
    m.crop(24, big, False, False)
    for i in range(25, 34):
        a = m.crop(i, small, True, i == 25)
        assert np.allclose(a, small)
    b = np.array([70.0, 80.0, 150.0, 160.0], np.float32)
    z = m.crop(34, b, True, False)
    assert np.allclose((b[:2] + b[2:]), (z[:2] + z[2:])) and z[2] - z[0] > b[2] - b[0]
    assert np.array_equal(b, m.crop(506, b, True, False))


def test_pair_seed_stays_on_same_actor():
    def observe(t):
        center = np.array([[80 - t, 86], [131 + t, 86]])
        im = np.full((210, 230, 3), 80, np.uint8)
        boxes = []
        for i, (x, y) in enumerate(center):
            im[y - 55 : y + 55, x - 21 : x + 21] = (
                120 + t * 2,
                102 + t * 2,
                90 + t * 2,
            )
            boxes.append(
                (x - 21, y - 55, x + 21, y + 55, 0.78 + (0.16 if (t + i) % 2 else 0.0))
            )
        return im, np.array(boxes[::-1], np.float32)

    a = StreamingPersonTracker(observe(0)[1][1, :4])
    b = StreamingPersonTracker(observe(0)[1][0, :4])
    for t in range(24):
        left = a.step(*observe(t))
        right = b.step(*observe(t))
        assert left.visible and right.visible
        assert abs((left.box[0] + left.box[2]) / 2 - 80 + t) < 3
        assert abs((right.box[0] + right.box[2]) / 2 - 131 - t) < 3


def test_foreground_order_does_not_bind_to_distant_bystander():
    t = StreamingPersonTracker(np.array([92.0, 40.0, 140.0, 162.0]))
    for k in range(24):
        dx = 3 * k
        im = np.zeros((210, 232, 3), np.uint8)
        im[55:116, 59:84] = [123, 95, 93]
        im[40:162, 92 - dx : 140 - dx] = [123, 95, 93]
        items = np.array(
            [[59, 55, 84, 116, 0.88], [92 - dx, 40, 140 - dx, 162, 0.89]], np.float32
        )
        track = t.step(im, items)
        assert t._tracker.neighbor is None
        assert track.visible and (track.box[2] - track.box[0]) > 133
