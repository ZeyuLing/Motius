"""Duration and movement estimates from a training split of captioned clips."""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .dynamics import FIELDS


def features(captions, vectors):
    """Combine frozen text embeddings with length and punctuation counts."""

    def counts(s):
        if not isinstance(s, str) or not s.strip():
            raise ValueError("Empty caption")
        return [
            len(s),
            len(s.split()),
            len(re.findall(r"[，。？！.,/、;；！!:\s]", s)),
            len(re.findall(r"[0-9一二三四五六七八九十两]", s)),
            len(set(s)),
        ]

    x = np.asarray(vectors, np.float32)
    if (
        x.ndim != 2
        or len(x) != len(captions)
        or not len(x)
        or not x.shape[1]
        or not np.isfinite(x).all()
    ):
        raise ValueError("Supply one embedding per caption")
    a = np.log1p(np.array([counts(s) for s in captions], np.float32))
    return np.column_stack(
        [x * 0.99, a * 0.08, a * a * 0.08, np.full(len(a), 0.08, np.float32)]
    )


@dataclass(frozen=True)
class TimingPrior:
    """Fit once on real training clips. Store only regression coefficients and bounds."""

    coef: np.ndarray
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self):
        d = len(FIELDS)
        for k in ("coef", "mean", "lower", "upper"):
            v = np.array(getattr(self, k), dtype=float, copy=True)
            if not np.isfinite(v).all() or (
                v.ndim != 2 or v.shape[1] != d or len(v) <= 11
                if k == "coef"
                else v.shape != (d,)
            ):
                raise ValueError("Invalid parameter " + k)
            v.flags.writeable = False
            object.__setattr__(self, k, v)
        if (self.lower <= 0).any() or np.any(self.lower > self.upper):
            raise ValueError("Invalid clamp")

    def fingerprint(self):
        h = sha256()
        for a in (self.coef, self.mean, self.lower, self.upper):
            h.update(a.astype("<f8", copy=False).tobytes())
        return h.hexdigest()

    def save(self, path):
        with open(path, "wb") as f:
            np.savez(
                f,
                coef=self.coef,
                mean=self.mean,
                lower=self.lower,
                upper=self.upper,
                fields=FIELDS,
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            if tuple(a["fields"]) != FIELDS:
                raise ValueError("Different motion targets")
            return cls(*(a[k] for k in ("coef", "mean", "lower", "upper")))

    def predict(self, captions, vectors):
        y = features(captions, vectors) @ self.coef + self.mean
        return np.exp(np.clip(y, np.log(self.lower), np.log(self.upper)))

    @classmethod
    def fit(cls, targets, batches, penalty=1.0):
        """Stream (labels, embeddings, row indices) over one or more phrasings.

        Give every measured clip one row of motion_stats. Exclude held-out
        assets and captions before this call. The index vector lets multiple
        labels point to the same recording without duplicating target rows.
        """
        target = np.asarray(targets, float)
        if (
            target.ndim != 2
            or target.shape[1] != len(FIELDS)
            or not len(target)
            or np.any(target < 0)
            or not np.isfinite(target).all()
            or not np.isfinite(penalty)
            or penalty <= 0
        ):
            raise ValueError("Invalid training targets or ridge penalty")
        lo, hi = np.maximum(np.quantile(target, [0.01, 0.99], axis=0), 0.001)
        y = np.log(np.clip(target, lo, hi))
        mean = y.mean(0)
        y -= mean
        gram = cross = None
        used = np.zeros(len(y), bool)
        for labels, vectors, indices in batches:
            x = features(labels, vectors)
            j = np.asarray(indices)
            if (
                j.shape != (len(x),)
                or not np.issubdtype(j.dtype, np.integer)
                or (j < 0).any()
                or (j >= len(y)).any()
            ):
                raise ValueError("Invalid training index")
            if gram is None:
                gram = np.zeros((x.shape[1], x.shape[1]))
                cross = np.zeros((x.shape[1], len(FIELDS)))
            if len(gram) != x.shape[1]:
                raise ValueError("Inconsistent embedding dimensions")
            gram += x.T @ x
            cross += x.T @ y[j]
            used[j] = True
        if not used.all():
            raise ValueError("Every training target needs a caption")
        coef = np.linalg.solve(gram + np.eye(len(gram)) * penalty, cross)
        return cls(coef, mean, lo, hi)

    def clock(self, encoder_id, embed, proxy):
        """Bind a frozen batch encoder to a calibrated free clock.

        The author and sampler receive no text embeddings. Identify the exact
        encoder, preprocessing, numeric precision and reference corpus. A
        lookup in an immutable embedding cache is also a valid callable.
        """
        from .dynamics import MotionClock

        if (
            not isinstance(encoder_id, str)
            or not encoder_id.strip()
            or not callable(embed)
        ):
            raise ValueError("Missing encoder identity or embedding function")

        def lookup(caption):
            return self.predict([caption], embed([caption]))[0]

        return MotionClock(encoder_id + "/" + self.fingerprint(), lookup, proxy)
