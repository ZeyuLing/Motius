"""Online camera rotation for camera-relative monocular human motion.

The image coordinate convention is x right, y down. The initial camera is
the reference. Only the relative orientation is observable here, not a metric
camera path. Each stream owns its own estimate and eight-frame history.
"""

from collections import deque
from typing import NamedTuple

import cv2
import numpy as np


def _exp(vector):
    return cv2.Rodrigues(vector)[0]


def _log(matrix):
    return cv2.Rodrigues(matrix)[0].ravel()


class _Image(NamedTuple):
    gray: np.ndarray
    foreground: np.ndarray
    size: np.ndarray


def _image(rgb, landmarks, box, source_size, pixels):
    size = np.rint(source_size * (pixels / max(source_size))).astype(int)
    w, h = size
    small = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    foreground = np.zeros((h, w), np.uint8)
    if len(landmarks):
        # The actor can move against a stationary background. Mask the same
        # person at both ends of the optical flow, including fast gestures.
        scale = size / source_size
        points = np.rint((landmarks * scale).clip(-5000, 5000)).astype(np.int32)
        hull = cv2.convexHull(points)
        cv2.fillConvexPoly(foreground, hull, 1)
        radius = int(np.clip(max((box[2:] - box[:2]) * scale) * 0.047, 4, 32))
        kernel = np.ones((radius * 2 + 1, radius * 2 + 1), np.uint8)
        foreground = cv2.dilate(foreground, kernel)
    return _Image(gray, foreground, size)


class _Motion(NamedTuple):
    pixels: np.ndarray
    displacement: np.ndarray
    weights: np.ndarray
    focal: float


def _tracks(previous, current, window):
    """Filter inconsistent matches before fitting either rotation estimate."""
    a, b = previous.gray, current.gray
    h, w = a.shape
    features = []
    # Spatial quotas keep a highly textured moving patch from dominating.
    for i in range(0, h, 72):
        for j in range(0, w, 72):
            points = cv2.goodFeaturesToTrack(a[i : i + 72, j : j + 72], 10, 0.015, 6.0)
            if points is not None:
                points[:, :, 0] += j
                points[:, :, 1] += i
                features.append(points)
    if not features:
        return None
    u = np.concatenate(features)
    v, ok, error = cv2.calcOpticalFlowPyrLK(
        a, b, u, None, winSize=(window, window), maxLevel=3
    )
    z, back, _ = cv2.calcOpticalFlowPyrLK(
        b, a, v, None, winSize=(window, window), maxLevel=3
    )
    cycle = np.linalg.norm((z - u)[:, 0], axis=-1)
    x, y = v[:, 0].T
    good = (
        (ok[:, 0] != 0)
        & (back[:, 0] != 0)
        & (cycle < 0.8)
        & (error[:, 0] < 32.0)
        & (x > 0)
        & (y > 0)
        & (x < w - 1)
        & (y < h - 1)
    )
    if good.sum() < 15:
        return None
    p, q = u[good, 0], v[good, 0]

    def mask(image, pts):
        x, y = pts.round().astype(int).T
        return image[y, x]

    fg = mask(previous.foreground, p) | mask(current.foreground, q)
    keep = fg == 0 if (fg == 0).sum() > 22 else np.ones(len(fg), bool)
    displacement = (q[keep] - p[keep]).astype(float)
    if np.median((displacement * displacement).sum(1)) < 0.04:
        return None
    weights = 1 / (
        1
        + np.square(error[good, 0][keep] / 12)
        + np.square(cycle[good][keep] / 0.45)
        + 15 * fg[keep].astype(np.float32)
    )
    return _Motion(
        p[keep] - (current.size - 1) * 0.5,
        displacement,
        weights.astype(float),
        float(max(current.size)) * 0.8,
    )


def _increment(tracks):
    """One small rotation step, robustly linearized at mid-exposure."""
    if tracks is None:
        return np.eye(3)
    p, d, w, f = tracks
    x, y = ((p + 0.5 * d) / f).T
    field = np.stack((-x * y, 1 + x * x, -y, -1 - y * y, x * y, x), 1).reshape(-1, 2, 3)
    jacobian = field.reshape(-1, 3)
    weights = w
    for _ in range(3):
        left = jacobian.T * weights.repeat(2)
        normal = left @ jacobian
        delta = np.linalg.solve(normal + np.eye(3) * 1.0e-6, left @ d.reshape(-1))
        residual = d - field @ delta
        cost = (residual * residual).sum(1)
        scale = max(0.25, float(np.median(cost)) * 1.9)
        weights = w * scale / (scale + cost)
    step = _exp(delta / f)
    if np.trace(step) < 1 + 2 * np.cos(np.pi / 30):
        return np.eye(3)
    return step


def _long_rotation(tracks):
    """Separate rotation from parallax using a past view as a second camera."""
    if tracks is None:
        return None
    p, d, w, f = tracks
    a, b = p / f, (p + d) / f

    def unit(v):
        x = np.column_stack([v, np.ones(len(v))])
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    first, second = unit(a), unit(b)
    weights = w
    # Fit an attitude from unit rays. It provides the prior for resolving
    # the two possible rotations of an essential matrix, and the fallback
    # when translation is too small to be identifiable.
    for _ in range(3):
        u, _, vt = np.linalg.svd(second.T @ (first * weights[:, None]))
        if np.linalg.det(u @ vt) < 0:
            u[:, 2] *= -1
        estimate = u @ vt
        cost = ((first @ estimate.T - second) ** 2).sum(1)
        scale = max(0.0008**2, np.median(cost))
        weights = w / (1.0 + cost / scale)
    if np.trace(estimate) < 2.6:
        return None
    tolerance = max(0.03, 9 * float(np.median(np.sqrt(cost))))
    try:
        essential, mask = cv2.findEssentialMat(
            a, b, np.eye(3), cv2.RANSAC, 0.997, 0.65 / f, maxIters=120
        )
        if (
            essential is None
            or essential.shape != (3, 3)
            or mask is None
            or mask.sum() < 14
            or mask.mean() < 0.3
        ):
            return estimate
        x, y, _ = cv2.decomposeEssentialMat(essential)
        rotation = x if np.trace(x) > np.trace(y) else y
        if (
            np.isfinite(rotation).all()
            and np.linalg.norm(_log(rotation @ estimate.T)) <= tolerance
        ):
            return rotation
    except cv2.error:
        pass
    return estimate


class CameraRotation:
    """Estimate rotation from the first to the latest camera at video rate.

    Call step once per observed frame, in sequence. The short-baseline
    estimate and the eight-frame correction are both one-sided. No prior
    outputs are changed when a correction becomes available.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Start a new video without carrying over images or orientation."""
        self._previous = None
        self._history = deque(maxlen=8)
        self._source_size = None
        self._short = np.eye(3)
        self._rotation = np.eye(3)

    def step(
        self,
        rgb: np.ndarray,
        landmarks: np.ndarray | None = None,
        box: np.ndarray | None = None,
    ) -> np.ndarray:
        """Consume uint8 RGB and optional actor landmarks in source pixels.

        The xyxy crop can extend beyond the sensor. Omit landmarks during a
        detection gap. Absent measurable motion, the rotation stays fixed.
        """
        if (
            rgb.ndim != 3
            or rgb.shape[2] != 3
            or rgb.dtype != np.uint8
            or min(rgb.shape[:2]) < 16
            or max(rgb.shape[:2]) > 32 * min(rgb.shape[:2])
        ):
            raise ValueError("expected an H x W x 3 uint8 RGB frame")
        size = np.array(rgb.shape[:2][::-1])
        if self._source_size is not None and not np.array_equal(
            size, self._source_size
        ):
            raise ValueError("reset before changing resolution")
        points = np.empty((0, 2)) if landmarks is None else np.asarray(landmarks)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("expected finite image coordinates of shape (N,2)")
        if box is None:
            rect = np.r_[points.min(0), points.max(0)] if len(points) else np.zeros(4)
        else:
            rect = np.asarray(box, dtype=float)
            if (
                rect.shape != (4,)
                or not np.isfinite(rect).all()
                or (rect[2:] <= rect[:2]).any()
            ):
                raise ValueError("expected an xyxy crop")
        short = _image(rgb, points, rect, size, 480)
        long = _image(rgb, points, rect, size, 544)
        if self._previous is not None:
            current = _increment(_tracks(self._previous, short, 17)) @ self._short
            previous, origin = self._history[0]
            step = current @ self._short.T
            estimate = _long_rotation(_tracks(previous, long, 21))
            updated = step @ self._rotation
            if estimate is not None:
                total = current @ origin.T
                residual = _log(estimate @ total.T) / len(self._history)
                updated = _exp(residual) @ updated
            self._rotation = updated
            self._short = current
        self._previous = short
        self._history.append((long, self._short))
        self._source_size = size
        return self._rotation.copy()


class HeadingTransport:
    """Apply instantaneous camera heading to a Y-up body and its root increments.

    Predict camera-relative pose using an identity camera conditioning input.
    Transport that pose separately from the cached body model, so camera
    errors cannot perturb joint articulation or accumulate in its attention.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._previous = None
        self._position = None

    def step(self, camera: np.ndarray, root: np.ndarray, pelvis: np.ndarray):
        """Return a world root matrix and pelvis. Translation is in metres."""
        rotation = np.asarray(camera, dtype=float)
        root = np.asarray(root, dtype=float)
        pelvis = np.asarray(pelvis, dtype=float)
        if (
            rotation.shape != (3, 3)
            or root.shape != (3, 3)
            or pelvis.shape != (3,)
            or not np.isfinite(rotation).all()
            or not np.isfinite(root).all()
            or not np.isfinite(pelvis).all()
        ):
            raise ValueError("expected two finite 3 x 3 rotations and a 3-vector")
        theta = np.arctan2(
            rotation[0, 2] - rotation[2, 0], rotation[0, 0] + rotation[2, 2]
        )
        c, s = np.cos(theta), np.sin(theta)
        yaw = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        if self._previous is None:
            position = pelvis.copy()
        else:
            position = self._position + yaw @ (pelvis - self._previous)
        self._previous = pelvis.copy()
        self._position = position
        return yaw @ root, position.copy()
