"""Single-frame exposure recovery for a live RGB stream."""

from collections.abc import Callable

import cv2
import numpy as np

from .tracker import PersonTrack, StreamingPersonTracker

Detector = Callable[[np.ndarray], np.ndarray]


class ExposureCorrector:
    """Restore sudden dimming relative to previously observed well-lit frames.

    Call once per input frame, sharing the output across all visual branches.
    The input can be returned by reference. Treat both arrays as read-only.
    Reset between cameras or when the image resolution changes.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._shape: tuple[int, ...] | None = None
        self._reference: np.ndarray | None = None
        self._lut: np.ndarray | None = None
        self._gain = 1.0
        self.factor = 1.0

    @staticmethod
    def _signature(image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        thumb = image[:: max(1, h // 48), :: max(1, w // 64)]
        hist = np.bincount(thumb.reshape(-1), minlength=256)
        quantiles = np.searchsorted(
            hist.cumsum(), np.array([0.1, 0.6, 0.8, 0.94, 0.99]) * thumb.size
        )
        return quantiles.astype(np.float32)

    def step(self, rgb: np.ndarray) -> np.ndarray:
        """Return a corrected uint8 RGB image and expose its gain as factor."""
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.ndim != 3
            or rgb.shape[-1] != 3
            or rgb.dtype != np.uint8
            or min(rgb.shape[:2]) < 16
            or max(rgb.shape[:2]) > 64 * min(rgb.shape[:2])
        ):
            raise ValueError("expected an H x W x 3 uint8 RGB frame")
        if self._shape is not None and rgb.shape != self._shape:
            raise ValueError("reset before changing resolution")
        self._shape = rgb.shape
        v = self._signature(rgb)
        self.factor = 1.0
        # Keep the prior gain across an outage. A monochrome or solid-colour
        # placeholder cannot establish a lighting reference.
        if v[-1] - v[0] < 8 or not np.ptp(rgb[::16, ::16], axis=(0, 1)).any():
            return rgb
        if self._reference is None:
            self._reference = v.copy()
        ref = self._reference
        bright = v[-1]
        ratio = np.median((ref[1:] + 0.5) / (v[1:] + 0.5))
        active = self._gain > 1.01
        if bright < (150 if active else 119) and ratio > (1.23 if active else 1.58):
            gain = np.clip(
                0.65 * ratio + 0.35 * (ref[-1] + 0.5) / (bright + 0.5), 1.0, 4.0
            )
            if active and abs(gain - self._gain) < 0.42:
                gain = self._gain * 0.87 + gain * 0.13
            if self._lut is None or abs(self._gain - gain) > 0.011:
                self._gain = float(gain)
                self._lut = np.rint(np.minimum(255.0, np.arange(256) * gain)).astype(
                    np.uint8
                )
            self.factor = self._gain
            return cv2.LUT(rgb, self._lut)
        self._gain = 1.0
        self._lut = None
        self._reference += 0.15 * (v - self._reference)
        return rgb


def _detect(
    patch: np.ndarray, detector: Detector, gain: float, previous: PersonTrack | None
) -> np.ndarray:
    def run(image):
        boxes = np.asarray(detector(image), dtype=np.float32)
        if boxes.ndim != 2 or boxes.shape[1] < 6:
            raise ValueError("expected detector output with at least 6 columns")
        return boxes[:, :6]

    original = run(patch)
    if gain <= 1.01 or previous is None:
        return original
    confidence = np.max(original[:, 4] * original[:, 5], initial=0.0)
    if previous.age < 3 and confidence >= 0.45:
        return original

    # The detector may reuse output buffers. Copy before the next invocation.
    h, w = patch.shape[-2:]
    result = original.copy()
    mirrored = run(np.ascontiguousarray(patch[..., ::-1])).copy()
    mirrored[:, 0] = w - mirrored[:, 0]
    if gain < 3.35:
        return np.concatenate([result, mirrored])
    dx, dy = max(1, round(w * 0.022)), max(1, round(h / 32))
    offset = np.full_like(patch, 114)
    offset[..., dy:, dx:] = patch[..., :-dy, :-dx]
    shifted = run(offset).copy()
    shifted[:, :2] -= [dx, dy]
    return np.concatenate([result, mirrored, shifted])


class ExposureTracker:
    """Select one person and share the corrected image with body and hand models.

    The detector accepts the same crop and output format as StreamingPersonTracker.
    Additional views are sampled only on uncertain detection frames during
    dimming. One call advances all tracking state by one frame.
    """

    def __init__(self, detector: Detector, selection: np.ndarray | None = None) -> None:
        self._detector = detector
        self._person = StreamingPersonTracker(selection)
        self._exposure = ExposureCorrector()
        self._previous: PersonTrack | None = None

    def reset(self, selection: np.ndarray | None = None) -> None:
        self._person.reset(selection)
        self._exposure.reset()
        self._previous = None

    @property
    def factor(self) -> float:
        return self._exposure.factor

    def step(self, rgb: np.ndarray) -> tuple[np.ndarray, PersonTrack]:
        image = self._exposure.step(rgb)
        self._previous = self._person.step(
            image,
            lambda patch: _detect(patch, self._detector, self.factor, self._previous),
        )
        return image, self._previous
