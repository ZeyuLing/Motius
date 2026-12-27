import threading

import numpy as np
import pytest

from motius.models.flowhmr.streaming.rgb import FrameCounts, LiveRGB

RGB = np.zeros((4, 5, 3), np.uint8)


def test_latest_and_monotone_indices():
    t = [6200.0]
    q = LiveRGB(t[0], clock=lambda: t[0])
    assert not q.publish(RGB)
    for i in (1, 2, 7):
        t[0] = q.origin + i / 30
        assert q.publish(np.full_like(RGB, i))
    f = q.take(0)
    assert f.index == 7 and np.all(f.rgb == 7)
    assert not q.publish(RGB)
    assert q.take(0) is None
    q.close()
    assert q.finished and q.counts == FrameCounts(5, 1, 2, 0, 2)


def test_source_buffer_reuse_and_drain():
    t = [4000.04]
    q = LiveRGB(4000.0, clock=lambda: t[0])
    b = RGB.copy()
    assert q.publish(b)
    b.fill(55)
    t[0] += 0.01
    assert q.publish(b)
    b.fill(66)
    q.close()
    assert not q.finished
    f = q.take()
    assert f.index == 1 and np.all(f.rgb == 55)
    assert q.finished and q.take() is None
    with pytest.raises(RuntimeError):
        q.publish(RGB)


def test_age_at_both_boundaries_and_reset():
    t = [2.0]
    q = LiveRGB(0.0, clock=lambda: t[0])
    assert not q.publish(RGB, captured=1.0)
    assert q.publish(RGB)
    t[0] = 2.101
    assert q.take(0) is None
    assert q.counts.expired == 2
    assert q.publish(RGB)
    assert q.take().index == 63
    restart = LiveRGB(2.06, clock=lambda: t[0])
    assert restart.publish(RGB)
    assert restart.take().index == 1


def test_device_failure_wakes_and_cancels():
    q = LiveRGB(0.0, clock=lambda: 1.0)
    error = OSError("camera disconnected")
    result = []

    def consume():
        try:
            q.take()
        except OSError as cause:
            result.append(cause)

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()
    q.close(error)
    thread.join(1)
    assert result == [error] and not thread.is_alive()
    q = LiveRGB(0.0, clock=lambda: 1.0)
    q.publish(RGB)
    q.close(error)
    with pytest.raises(OSError):
        q.take()
    assert q.counts.expired == 1


def test_reject_timestamps_and_invalid_inputs():
    q = LiveRGB(0.0, clock=lambda: 2.0)
    assert q.publish(RGB, captured=1.96)
    for bad in [np.nan, 2.03, 1.91]:
        with pytest.raises(ValueError):
            q.publish(RGB, captured=bad)
    for bad in [RGB[:0], RGB[1:], RGB[:, :, 0], RGB.astype("f")]:
        with pytest.raises(ValueError):
            q.publish(bad)
    with pytest.raises(ValueError):
        q.take(-1)
    assert q.take().index == 58


def test_regular_camera_has_no_drift_or_duplicates():
    for origin in [0.0, 1.0e6, 1.0e8]:
        t = [origin]
        q = LiveRGB(origin, clock=lambda t=t: t[0])
        for i in range(1, 3602):
            t[0] = origin + i / 30
            assert q.publish(RGB)
            assert q.take().index == i


def test_tick_quantization_never_advances_the_source():
    t = [1.0e6]
    q = LiveRGB(t[0], clock=lambda: t[0])
    for k in range(2, 512, 2):
        boundary = q.origin + k / 30
        t[0] = np.nextafter(boundary, -np.inf)
        assert q.publish(RGB)
        assert q.take().index == k - 1
        t[0] = boundary
        assert q.publish(RGB)
        assert q.take().index == k
