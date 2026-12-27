"""Camera-motion tests use only past RGB and an analytic pinhole projection."""

import cv2
import numpy as np
import pytest

from motius.models.flowhmr.streaming.camera_motion import (
    CameraRotation,
    HeadingTransport,
)


def texture():
    rng = np.random.default_rng(714)
    image = rng.integers(0, 256, (270, 480, 3), dtype=np.uint8)
    return cv2.GaussianBlur(image, (5, 5), 1.1)


def spin(rgb, theta):
    K = np.array([[384.0, 0, 239.5], [0, 384.0, 134.5], [0, 0, 1.0]])
    turn = cv2.Rodrigues(np.array([0.0, theta, 0.0]))[0]
    warp = K @ turn @ np.linalg.inv(K)
    return cv2.warpPerspective(rgb, warp, (480, 270), borderMode=cv2.BORDER_REFLECT)


def test_static_and_reset():
    c = CameraRotation()
    image = texture()
    np.testing.assert_array_equal(c.step(image), np.eye(3))
    for x in range(80, 160, 8):
        moved = image.copy()
        moved[90:220, x : x + 64] = 0
        uv = np.array([[x, 90], [x + 64, 90], [x + 64, 220], [x, 220]])
        np.testing.assert_array_equal(
            c.step(moved, uv, [x, 90, x + 64, 220]), np.eye(3)
        )
    c.reset()
    for _ in range(10):
        np.testing.assert_array_equal(c.step(np.zeros((224, 224, 3), "u1")), np.eye(3))


def test_yaw_and_independent_streams():
    image = texture()
    c = CameraRotation()
    a = CameraRotation()
    q = []
    z = []
    for i in range(24):
        q.append(c.step(spin(image, i * 0.005)))
        z.append(a.step(spin(image, -i * 0.005)))
    np.testing.assert_allclose(
        q[-1], cv2.Rodrigues(np.array([0.0, 0.115, 0.0]))[0], atol=0.003
    )
    np.testing.assert_allclose(z[-1], q[-1].T, atol=0.005)
    np.testing.assert_allclose(np.linalg.det(q), 1.0, atol=1e-9)
    # A different suffix must not change any earlier output.
    c.reset()
    replay = []
    for i in range(18):
        replay.append(c.step(spin(image, i * 0.005) if i < 14 else image))
    np.testing.assert_array_equal(q[:14], replay[:14])


def test_reject_changes():
    c = CameraRotation()
    rgb = texture()
    r = c.step(rgb)
    r[:] = np.nan
    with pytest.raises(ValueError):
        c.step(rgb[::2])
    with pytest.raises(ValueError):
        c.step(rgb.astype("f"))
    with pytest.raises(ValueError):
        c.step(rgb, np.zeros((8, 3)))
    with pytest.raises(ValueError):
        c.step(rgb, box=[0, 0, 4, -1])
    np.testing.assert_array_equal(c.step(rgb), np.eye(3))


def test_transport_integrates_velocity_not_positions():
    u = HeadingTransport()
    e = np.eye(3)
    y = cv2.Rodrigues(np.array([0.0, np.pi / 2, 0.0]))[0]
    a = np.array([0.45, 0.95, -0.3])
    _, pos = u.step(e, e, a)
    pos[:] = np.nan
    a[0] += 1
    root, pos = u.step(y, e, a)
    np.testing.assert_allclose(root, y, atol=1.0e-9)
    np.testing.assert_allclose(pos, [0.45, 0.95, -1.3])
    _, moved = u.step(e, e, a + [0.2, 0.1, 0])
    np.testing.assert_allclose(moved, [0.65, 1.05, -1.3])
    with pytest.raises(ValueError):
        u.step(y, e, [0.0, np.inf, 0.5])
    u.reset()
    np.testing.assert_array_equal(u.step(y, e, a)[1], a)
