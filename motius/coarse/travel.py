"""A frozen caption prior for the writer. No extra conditioning in MotionFlow."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy import linalg
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .kinematics import norm
from .program import positions
from .project import runs
from .timing import features

FIELDS = [
    "reach",
    "lift",
    "foot_path",
    "arrivals",
    "mean_step",
    "max_step",
    "root_path",
    "net",
    "speed",
    "flight",
    "duration",
    "lift_count",
    "still",
    "turn",
    "ankle_y",
    "nominal_stride",
    "max_wrist",
]


def measure(c):
    """Measure a reference clip on the 30 Hz program grid, in metres."""
    c = np.asarray(c)
    if (
        c.ndim != 2
        or len(c) < 2
        or c.shape[1] not in (21, 63)
        or not np.isfinite(c).all()
    ):
        raise ValueError("Expected a finite track of at least two frames")
    n = len(c)
    feet = positions(c)[:, 2:].astype(float)
    x = feet[:, :, [0, 2]]
    h = feet[:, :, 1]
    dx = norm(x - x[:1]).max()
    dy = np.ptp(h, axis=0).max()
    u = norm(np.diff(x, axis=0)) * 30.0
    valid = np.zeros_like(h, bool)
    valid[:-1] = (h[:-1] < 0.135) & (u < 0.25)
    valid[1:] |= (h[1:] < 0.135) & (u < 0.25)
    shifts = []
    for j in range(2):
        rr = [(a, b) for a, b in runs(valid[:, j]) if b - a >= 3]
        for (a, b), (e, f) in itertools.pairwise(rr):
            if e - b < 2:
                continue
            d = norm(np.median(x[e:f, j], axis=0) - np.median(x[a:b, j], axis=0))
            lift = h[b - 1 : e + 1, j].max() - 0.5 * (h[b - 1, j] + h[e, j])
            if d >= 0.08 or lift >= 0.055:
                shifts.append(d)
    root = c[:, [0, 2]].astype(float)
    step = norm(np.diff(root, axis=0))
    peaks = sum(
        len(find_peaks(p, distance=5, prominence=0.035)[0])
        for p in gaussian_filter1d(h, 0.75, axis=0).T
    )
    speed = step.mean() * 30.0
    wrist = norm(np.diff(c[:, 9:15].reshape(n, 2, 3), axis=0)).max() * 30
    return np.asarray(
        [
            dx,
            dy,
            u.sum(0).mean() / 30,
            len(shifts),
            np.mean(shifts) if shifts else 0,
            max(shifts, default=0),
            step.sum(),
            norm(root[0] - root[-1]),
            speed,
            np.all(h > 0.15, axis=1).mean(),
            n / 30.0,
            peaks,
            valid.all(-1).mean(),
            np.ptp(np.unwrap(c[:, 3])),
            h.max(),
            (u.sum(0).mean() / 30) / max(len(shifts), 1),
            wrist,
        ],
        dtype="f",
    )


BINS = {
    "reach": [0.035, 0.08, 0.12, 0.25, 0.45, 0.75, 1.2, 1.8, 2.6, 4, 7, 12],
    "lift": [0.025, 0.06, 0.10, 0.15, 0.25, 0.4, 0.65, 0.9, 1.25],
    "foot_path": [0.06, 0.2, 0.45, 0.8, 1.2, 2, 3.2, 5, 8, 13],
    "arrivals": [1, 2, 3, 4, 5, 7, 10, 15],
    "max_step": [0.075, 0.15, 0.3, 0.5, 0.75, 1.1, 1.5],
    "root_path": [0.10, 0.2, 0.35, 0.6, 1, 1.6, 2.4, 3.5, 5.5, 8, 12],
    "net": [0.05, 0.14, 0.3, 0.6, 1, 1.6, 2.5, 4, 7],
    "speed": [0.05, 0.1, 0.2, 0.35, 0.55, 0.8, 1.1, 1.5, 2.1, 3.0, 4.5],
    "flight": [0.025, 0.07, 0.14, 0.25],
    "duration": [1, 1.5, 2, 3, 4, 6, 8, 10, 14],
    "lift_count": [1, 2, 3, 4, 6, 8, 12, 18],
    "still": [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95],
    "turn": [0.25, 0.5, 0.9, 1.4, 1.9, 2.7, 3.7, 5, 6.5],
    "max_wrist": [1, 2, 3, 4, 6, 8, 12],
}


def slices():
    a = 0
    for name, edges in BINS.items():
        yield name, slice(a, a + len(edges))
        a += len(edges)


def response(y, fields):
    cols = list(fields)
    return np.concatenate(
        [y[:, cols.index(k), None] >= np.array(z, dtype="f") for k, z in BINS.items()],
        axis=1,
    ).astype("f")


def mono(y, w):
    # Weighted least-squares monotone calibration on equal frequency groups.
    stack = []
    for i, (v, c) in enumerate(zip(y, w, strict=True)):
        stack.append((i, v, c))
        while len(stack) > 1 and stack[-1][1] < stack[-2][1]:
            _, b, vb = stack.pop()
            j, a, va = stack.pop()
            stack.append((j, (a * va + b * vb) / (va + vb), va + vb))
    z = np.empty_like(y)
    for j, v, _ in stack:
        z[j:] = v
    return z


def calibrate(x, y, groups=32):
    out = []
    for s, t in zip(x.T, y.T, strict=True):
        batches = np.array_split(np.argsort(s), groups)
        centers = np.array([s[j].mean() for j in batches])
        counts = np.array([len(j) for j in batches])
        # Weak regularisation of sparse tails.
        ratio = np.array([t[j].sum() for j in batches])
        p = mono((ratio + 5 * centers.clip(0, 1)) / (counts + 5), counts + 5)
        out.append(np.stack((centers, p)))
    return np.array(out)


def decode(v, map_):
    c = np.column_stack(
        [np.interp(row, *line) for row, line in zip(v.T, map_, strict=True)]
    )
    for _, s in slices():
        c[:, s] = np.sort(c[:, s], axis=1)[:, ::-1]
    if not np.isfinite(c).all():
        raise ValueError("Invalid probabilities")
    return c


def median(post, key, q=0.5):
    grid = np.asarray(BINS[key])
    return float(
        np.interp(q, np.r_[0.0, 1 - post[key], 1.0], np.r_[0.0, grid, grid[-1] * 1.5])
    )


def band(p, k):
    # Give a coarse order of magnitude without requesting a match.
    lo = median(p, k, 0.34) * 100
    hi = median(p, k, 0.66) * 100
    step = 5 if hi < 100 else (20 if hi < 300 else 50)
    lo = max(5, step * int(np.floor(lo / step)))
    hi = max(lo + step, step * int(np.ceil(hi / step)))
    return f"{lo}-{hi} cm"


def hint(p):
    score = float(p["reach"][2])
    arrive = float(p["arrivals"][0])
    strong = p["reach"][7] > 0.68
    if score >= 0.7:
        h = (
            "Include distinct foot displacement. A plausible maximum horizontal distance of an ankle from its own starting point is roughly "
            + band(p, "reach")
            + " over the whole action."
        )
        if arrive > 0.65 and not strong:
            h += " Consider a weight transfer followed by a new support, even if the caption focuses on the arms."
        if strong:
            h += " Give the pelvis enough ground travel. Break travel into successive push-offs and landings when appropriate."
        if p["net"][4] > 0.77 and p["net"][5] > 0.5:
            h += (
                " Plausible distance between starting and ending hip points on the ground is "
                + band(p, "net")
                + "."
            )
    elif score <= 0.28:
        h = "The feet likely hold their ground. Keep supports steady during upper-body acting unless the action requires a step."
    elif arrive > 0.50:
        h = "Allow small changes of support when weight shifts. For an actual step, show the lift, transfer and a new planted position."
    else:
        h = "Decide where weight is supported during the gesture. Preserve quiet holds, using only the steps implied by balance or travel."
    if p["turn"][3] >= 0.84:
        h += " Consider a substantial change of facing if consistent with the action."
    return (
        "Soft motion estimate from the wording alone. Follow the caption over this estimate. "
        + h
    )


@dataclass(frozen=True)
class TravelPrior:
    """Ridge estimates with monotone calibration on separate training assets."""

    weights: np.ndarray
    mapping: np.ndarray

    def __post_init__(self):
        n = sum(map(len, BINS.values()))
        w = np.array(self.weights, copy=True, dtype=np.float64)
        m = np.array(self.mapping, copy=True, dtype=np.float64)
        if (
            w.ndim != 2
            or w.shape[0] <= 11
            or w.shape[1] != n
            or m.ndim != 3
            or m.shape[:2] != (n, 2)
            or m.shape[2] < 2
            or not np.isfinite(w).all()
            or not np.isfinite(m).all()
            or (np.diff(m, axis=-1) < 0).any()
            or m[:, 1].min() < 0.0
            or m[:, 1].max() > 1.0
        ):
            raise ValueError("Inconsistent prior dimensions or calibration curves")
        for name, arr in [("weights", w), ("mapping", m)]:
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)

    def save(self, path):
        np.savez_compressed(
            path, weights=self.weights, map=self.mapping, bins=json.dumps(BINS)
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if list(json.loads(str(z["bins"])).items()) != list(BINS.items()):
                raise ValueError("Bin order differs from the fitted prior")
            return cls(z["weights"], z["map"])

    def fingerprint(self):
        h = sha256(json.dumps(BINS, separators=(",", ":")).encode())
        for a in (self.weights, self.mapping):
            h.update(str(a.shape).encode())
            h.update(a.astype("<f8", copy=False).tobytes())
        return h.hexdigest()

    def predict(self, captions, vectors):
        x = features(captions, vectors)
        if x.shape[1] != len(self.weights):
            raise ValueError("Mismatched text encoder dimension")
        prob = decode(x @ self.weights, self.mapping)
        return [{k: p[s] for k, s in slices()} for p in prob]

    @classmethod
    def fit(
        cls,
        measurements,
        assets,
        calibration,
        batches,
        *,
        penalties=(0.25, 1.0, 4.0, 16.0),
        groups=32,
    ):
        """Learn on training clips only.

        A batch is (captions, embeddings, integer row indices). Multiple
        phrasings may refer to one row of measurements. Keep a separate test
        fold out of all arguments, including the calibration mask.
        """
        y = np.asarray(measurements, float)
        ids = list(assets)
        mask = np.asarray(calibration)
        penalties = np.asarray(penalties, float)
        if (
            y.shape != (len(ids), len(FIELDS))
            or not len(y)
            or not np.isfinite(y).all()
            or np.any(y < 0)
            or mask.shape != (len(y),)
            or mask.dtype != np.bool_
            or mask.all()
            or not mask.any()
            or not all(isinstance(x, str) and x.strip() for x in ids)
            or type(groups) is not int
            or groups < 2
            or not penalties.size
            or penalties.ndim != 1
            or (penalties <= 0).any()
            or not np.isfinite(penalties).all()
        ):
            raise ValueError("Invalid training examples, split or ridge parameters")
        if {k for i, k in enumerate(ids) if mask[i]} & {
            k for i, k in enumerate(ids) if not mask[i]
        }:
            raise ValueError("Split calibration by asset")
        targets = response(y, FIELDS)
        seen = np.zeros(len(y), bool)
        gram = cross = None
        inputs = []
        output = []
        for captions, vectors, index in batches:
            index = np.asarray(index)
            if (
                index.shape != (len(captions),)
                or index.dtype.kind not in "iu"
                or np.any(index < 0)
                or np.any(index >= len(y))
            ):
                raise ValueError("Invalid caption indices")
            x = features(captions, vectors)
            if gram is None:
                gram = np.zeros((x.shape[1], x.shape[1]), np.float64)
                cross = np.zeros((x.shape[1], targets.shape[1]), np.float64)
            if x.shape[1] != len(gram):
                raise ValueError("Inconsistent embedding widths")
            seen[index] = True
            val = mask[index]
            if val.any():
                inputs.append(x[val])
                output.append(targets[index[val]])
            if not val.all():
                a = x[~val]
                # Accumulate the low dimensional count block in float64.
                dot = a.T @ a
                gram[:-11] += dot[:-11]
                gram[-11:, :-11] += dot[-11:, :-11]
                tail = a[:, -11:].astype(float)
                gram[-11:, -11:] += tail.T @ tail
                cross += a.T @ targets[index[~val]]
        if not seen.all():
            raise ValueError("Missing references in batches")
        x = np.concatenate(inputs)
        z = np.concatenate(output)
        if len(x) < groups:
            raise ValueError("Need at least one observation per calibration bin")
        best = None
        for r in penalties:
            w = linalg.solve(gram + np.eye(len(gram)) * r, cross, assume_a="pos")
            s = x @ w
            cost = np.square(s.clip(0.0, 1.0) - z).mean()
            if best is None or cost < best[0]:
                best = (cost, w, s)
        return cls(best[1], calibrate(best[2], z, groups=groups))

    def bind(self, encoder_id, embed):
        """Bind a fixed encoder or immutable caption feature cache before generation."""
        if (
            not isinstance(encoder_id, str)
            or not encoder_id.strip()
            or not callable(embed)
        ):
            raise ValueError("Need an encoder identity and a batch embedding function")
        return TravelPrompt(self, encoder_id, embed)


@dataclass(frozen=True)
class TravelPrompt:
    prior: TravelPrior
    encoder_id: str
    embed: object

    def __call__(self, caption):
        estimate = self.prior.predict([caption], self.embed([caption]))[0]
        return hint(estimate)

    def identity(self):
        return {
            "revision": 1,
            "encoder": self.encoder_id,
            "prior": self.prior.fingerprint(),
        }
