"""Latest-frame input for a causal 30 Hz motion stream.

The camera owns capture. One consumer owns model state and the simulator
has its own physics clock. No model work executes under the frame lock.
All timestamps use the same monotonic clock in seconds.
"""

from dataclasses import dataclass
from math import floor, isfinite
from threading import Condition
from time import monotonic

import numpy as np


@dataclass(frozen=True)
class RGBFrame:
    index: int
    captured: float
    received: float
    rgb: np.ndarray


@dataclass(frozen=True)
class FrameCounts:
    received: int
    delivered: int
    superseded: int
    expired: int
    resampled: int


class LiveRGB:
    """Thread-safe single-producer, single-consumer RGB handoff.

    The simulation starts on a prepared pose at index zero. During capture
    assign each sample to its most recent tick. A dropped frame leaves a gap
    in the indices, so the controller can time out without a new camera sample.
    """

    def __init__(
        self, origin: float, *, fps: float = 30.0, max_age: float = 0.1, clock=monotonic
    ):
        if (
            not all(isfinite(t) for t in (origin, fps, max_age))
            or fps <= 0
            or max_age <= 0
        ):
            raise ValueError(
                "Expected a finite origin, positive frame rate and positive maximum age"
            )
        self.origin = origin
        self.fps = fps
        self.max_age = max_age
        self.clock = clock
        self._gate = Condition()
        self._frame = None
        self._error = None
        self._shape = None
        self._closed = False
        self._last_index = 0
        self._last_capture = -float("inf")
        self._received = self._delivered = self._superseded = 0
        self._expired = self._resampled = 0

    @property
    def counts(self) -> FrameCounts:
        with self._gate:
            return FrameCounts(
                self._received,
                self._delivered,
                self._superseded,
                self._expired,
                self._resampled,
            )

    @property
    def finished(self) -> bool:
        with self._gate:
            return self._closed and self._frame is None

    def publish(self, rgb: np.ndarray, *, captured: float | None = None) -> bool:
        """Take a snapshot of a live RGB buffer. Accept a trusted device time if available."""
        received = self.clock()
        stamp = received if captured is None else captured
        if not isfinite(stamp) or not isfinite(received) or stamp > received:
            raise ValueError("A frame cannot come from the future")
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size or rgb.dtype != np.uint8:
            raise ValueError("Expected a nonempty HWC uint8 RGB frame")
        # Subtraction of large monotonic timestamps can round an exact tick down.
        index = floor((stamp - self.origin) * self.fps)
        if self.origin + (index + 1) / self.fps <= stamp:
            index += 1
        elif self.origin + index / self.fps > stamp:
            index -= 1
        with self._gate:
            if self._closed:
                raise RuntimeError("Capture already closed")
            if stamp < self._last_capture:
                raise ValueError("Capture time regressed")
            if self._shape is not None and rgb.shape != self._shape:
                raise ValueError("Resolution changed in an active stream")
            self._shape = rgb.shape
            self._last_capture = stamp
            self._received += 1
            if index <= self._last_index:
                self._resampled += 1
                return False
            if received - stamp > self.max_age:
                self._expired += 1
                return False
            frame = RGBFrame(index, stamp, received, rgb.copy(order="C"))
            if self._frame is not None:
                self._superseded += 1
            self._frame = frame
            self._gate.notify()
            return True

    def close(self, error: Exception | None = None) -> None:
        """Wake the consumer. On camera failure discard outstanding work."""
        with self._gate:
            if self._closed:
                return
            self._error = error
            self._closed = True
            if error is not None:
                if self._frame is not None:
                    self._expired += 1
                self._frame = None
            self._gate.notify_all()

    def take(self, timeout: float | None = None) -> RGBFrame | None:
        """Return the newest fresh frame, or None on timeout or end of input."""
        if timeout is not None and (not isfinite(timeout) or timeout < 0):
            raise ValueError("Timeout must be nonnegative and finite")
        with self._gate:
            self._gate.wait_for(
                lambda: self._frame is not None or self._closed, timeout
            )
            if self._error is not None:
                raise self._error
            frame, self._frame = self._frame, None
            if frame is None:
                return None
            now = self.clock()
            if not isfinite(now) or now < frame.received:
                raise ValueError("Consumer clock regressed")
            if now - frame.captured > self.max_age:
                self._expired += 1
                return None
            self._last_index = frame.index
            self._delivered += 1
            return frame
