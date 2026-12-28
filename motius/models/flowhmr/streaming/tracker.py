"""Selected-person tracking with sparse detection and bounded appearance history.

Coordinates are in RGB input pixels. Frame indices advance one step per call.
An expired track retains its crop for reacquisition only. Consumers should
hold the last valid command when visible is false.
"""

from collections import deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

import cv2
import numpy as np


class _Region:
    def __init__(self, size=416):
        self.side = size
        self.reset()

    def reset(self):
        self.p = None
        self.v = np.zeros(3)
        self.miss = 0
        self.prev = None

    def search(self, t, im):
        h, w = im.shape[:2]
        self.wh = np.array([w, h], float)
        wh = self.wh
        f = self.side
        p = self.predict(t)
        if p is None or self.miss >= 4 or p[2] * 2.25 > max(wh):
            self.lo = np.zeros(2)
            self.r = f / max(w, h)
            a = np.full((f, f, 3), 114, np.uint8)
            a[: int(h * self.r), : int(w * self.r)] = cv2.resize(
                im, (int(w * self.r), int(h * self.r))
            )
        else:
            side = round(max(p[2] * (2.25 + self.miss * 0.5), min(wh) * 0.20))
            self.lo = np.maximum(0, np.minimum(wh - side, np.round(p[:2] - 0.5 * side)))
            rect = np.minimum(self.lo + side, wh)
            x, y = self.lo.astype(int)
            x1, y1 = rect.astype(int)
            self.r = f / side
            a = np.full((f, f, 3), 114, np.uint8)
            a[: round((y1 - y) * self.r), : round((x1 - x) * self.r)] = cv2.resize(
                im[y:y1, x:x1], (round((x1 - x) * self.r), round((y1 - y) * self.r))
            )
        return np.ascontiguousarray(a[:, :, ::-1].transpose(2, 0, 1)[None], np.float32)

    def predict(self, t):
        if self.p is None:
            return None
        p = self.p.copy()
        p[:2] += self.v[:2] * min(max(0, t - self.last), 5)
        return p

    def box(self, t):
        p = self.predict(t)
        if p is None:
            return np.array([0, 0, *self.wh], np.float32)
        h = p[2] * 0.60
        return np.concatenate([p[:2] - h, p[:2] + h]).astype("f")


def clip_norm(v, lim):
    return v * min(lim / max(np.linalg.norm(v), 1e-7), 1.0)


def points(img, cent, wh):
    # Only structure inside the torso and legs votes on motion.
    mask = np.zeros_like(img)
    pt = np.int32(np.round(cent))
    axes = np.int32(wh * np.array([0.37, 0.41]))
    cv2.ellipse(mask, pt, axes, 0, 0, 360, 255, -1)
    return cv2.goodFeaturesToTrack(
        img, 42, 0.016, minDistance=max(3.0, wh.max() * 0.025), mask=mask, blockSize=5
    )


def feature(frame, x, y, w, h):
    # Map the central 62% of a person's rectangle to a fixed grid.
    crop = cv2.warpAffine(
        frame,
        np.array(
            [[w * 0.62 / 22, 0, x - w * 0.31], [0, h * 0.74 / 44, y - h * 0.37]], "f"
        ),
        (22, 44),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2YCrCb)

    def features(lo, hi):
        p = lab[lo:hi].reshape(-1, 3).astype("i")
        light = p[:, 0] // 25
        a = np.clip((p[:, 1] - 89) // 11, 0, 6)
        b = np.clip((p[:, 2] - 89) // 11, 0, 6)
        c = np.bincount(light, minlength=11)
        chroma = np.bincount(7 * a + b, minlength=49)
        return np.sqrt(np.r_[0.58 * c, 0.42 * chroma] / len(p))

    return np.concatenate([features(0, 20), features(22, 44)]) / np.sqrt(2)


class _Spatial(_Region):
    def __init__(self, size=416):
        super().__init__(size)

    def reset(self):
        super().reset()
        self.template = None
        self.anchor = None
        self.klt = None
        self.prevbox = None
        self.reacquire = False
        self.held = None
        self.maturity = 0

    def start(self, box):
        self.reset()
        if box is None:
            return
        box = np.asarray(box, dtype=float)
        side = (box[2:] - box[:2]).max() / 1.2
        assert box.shape == (4,) and np.isfinite(box).all() and side >= 10
        self.p = np.r_[(box[:2] + box[2:]) * 0.5, side]
        self.last = 0

    def search(self, t, im):
        h, w = im.shape[:2]
        p = self.p
        self.prior = self.predict(t)
        self.flow = 0.0
        self.edges = False
        if p is not None:
            margin = np.minimum(p[:2], np.array([w, h]) - p[:2])
            self.edges = float(margin.min() / p[2]) < 0.22
            if self.miss > 1 or self.edges:
                self.prior[:2] = np.clip(
                    self.prior[:2], 0.04 * p[2], [w - 0.04 * p[2], h - 0.04 * p[2]]
                )

        size = 512 / max(w, h)
        # Use one small optical-flow update on detection frames only.
        view = cv2.resize(
            im, (round(w * size), round(h * size)), interpolation=cv2.INTER_LINEAR
        )
        frame = cv2.cvtColor(view, cv2.COLOR_RGB2GRAY)
        if self.klt is not None and p is not None:
            pts = self.klt.reshape(-1, 2)
            new, ok, err = cv2.calcOpticalFlowPyrLK(
                self.prev,
                frame,
                pts,
                None,
                winSize=(13, 13),
                maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 9, 0.05),
            )
            valid = (ok.flatten() != 0) & (err.flatten() < 18.0)
            if valid.sum() >= 5:
                delta = (new - pts)[valid] / size
                d = np.median(delta, axis=0)
                inside = np.linalg.norm(delta - d, axis=1) < max(3.0, 0.055 * p[2])
                self.flow = float(min(1.0, inside.sum() / 14.0)) * inside.mean()
                prior = clip_norm(d, 0.34 * p[2]) + p[:2]
                alpha = 0.9 * self.flow
                self.prior[:2] = alpha * prior + (1.0 - alpha) * self.prior[:2]
        self.prev = frame
        self.size = size
        self.view = view
        self.reacquire = p is not None and (
            self.miss >= 3 or self.edges and self.miss >= 1
        )
        if self.reacquire:
            self.prior[:2] = np.clip(
                self.prior[:2], 0.04 * p[2], [w - 0.04 * p[2], h - 0.04 * p[2]]
            )
        if self.p is not None and self.miss >= 4 and self.miss % 3 and not self.edges:
            m = self.miss
            self.miss = 2
            patch = super().search(t, im)
            self.miss = m
            return patch
        return super().search(t, im)

    def select(self, t, z):
        prior = self.prior
        conf = z[:, 4] * z[:, 5]
        n = np.flatnonzero(conf > (0.16 if prior is None else 0.083))
        n = n[np.argsort(conf[n])[::-1][:68]]
        if len(n):
            cx = z[n, :2] / self.r + self.lo
            wh = z[n, 2:4] / self.r
            lo, hi = np.maximum(cx - 0.5 * wh, 0), np.minimum(cx + 0.5 * wh, self.wh)
            wh = hi - lo
            cx = 0.5 * (hi + lo)
            side = wh.max(1)
            keep = (wh.min(1) > 10) & (side > 16)
            nms = cv2.dnn.NMSBoxes(
                np.column_stack([lo, wh]).tolist(), conf[n].tolist(), 0.074, 0.54
            )
        else:
            nms = []
        choice = None
        score = -1e6
        for m in np.asarray(nms).reshape(-1)[:8]:
            if not keep[m]:
                continue
            p = np.r_[cx[m], side[m]]
            c = float(conf[n[m]])
            dis = 0.0
            gap = 0.0
            if prior is not None:
                dis = np.linalg.norm(prior[:2] - cx[m]) / max(prior[2], 32)
                gap = abs(np.log(side[m] / max(prior[2], 1)))
                if self.reacquire:
                    if dis > min(0.66 + 0.12 * self.miss, 3.8) or gap > 1.43:
                        continue
                elif dis > 0.31 + 0.035 * self.miss or gap > 0.40 + 0.058 * self.miss:
                    continue
            f = feature(self.view, *(cx[m] * self.size), *(wh[m] * self.size))
            sim = 1.0 if self.template is None else float(f @ self.template)
            anchor = 1.0 if self.anchor is None else float(f @ self.anchor)
            if prior is None:
                rank = (
                    1.4 * np.log(c)
                    + np.log(side[m])
                    - 2.75 * np.square(cx[m] / self.wh - 0.5).sum()
                )
            else:
                w = (
                    1.0 / (1.0 + self.miss * 0.11)
                    if not self.reacquire
                    else 1.0 / (1.0 + self.miss * 0.54) ** 2
                )
                appearance = 0.61 * sim + 0.39 * anchor
                rank = (
                    0.51 * np.log(c)
                    - w * ((14.0 + 5 * self.flow) * dis**2 + 4.1 * gap**2)
                    + 6.8 * (appearance - 1.0)
                )
                if self.reacquire:
                    rank += (
                        0.75 * np.log(side[m] / prior[2])
                        - 1.7 * np.square(cx[m] / self.wh - 0.5).sum()
                    )
                    if self.maturity >= 6 and appearance < 0.53:
                        continue
                elif self.maturity >= 8:
                    if (
                        sim < 0.59
                        and dis > 0.09
                        or sim < 0.72
                        and dis > 0.175
                        and c < 0.76
                    ):
                        continue
                    if c < 0.45 and gap > 0.34 and dis > 0.12:
                        continue
                    if self.held is not None:
                        oldsize = self.held[2]
                        separation = np.linalg.norm(cx[m] - self.held[:2]) / max(
                            1, oldsize
                        )
                        if side[m] < 0.64 * oldsize and c < 0.84 and separation > 0.26:
                            continue
                if self.edges and c < 0.22 and gap > 0.22:
                    continue
                if (
                    self.maturity > 5
                    and self.miss >= 2
                    and appearance < 0.6
                    and dis > 0.32
                ):
                    continue
            if rank > score:
                choice = (p, wh[m], c, f, sim, anchor, dis)
                score = rank
        self.klt = None
        if choice is None:
            self.miss += 1
            if self.p is not None:
                if self.flow > 0.34 or self.miss <= 4:
                    self.p[:2] = prior[:2]
                self.v *= 0.41
                self.last = t
                self.p[:2] = np.clip(
                    self.p[:2], 0.055 * self.p[2], self.wh - 0.055 * self.p[2]
                )
                if self.prevbox is not None and self.miss <= 8:
                    self.klt = points(
                        self.prev, self.p[:2] * self.size, self.prevbox * self.size
                    )
            return self.box(t), 0.0
        obs, wh, c, f, sim, anchor, dis = choice
        if self.p is None:
            self.p = obs.copy()
            self.last = t
        if self.reacquire and dis > 0.5:
            self.v.fill(0.0)
            self.prior = obs.copy()
            self.p = obs.copy()
            if self.maturity < 4:
                self.template = None
        if c > 0.72:
            self.held = obs.copy()
            self.maturity += 1
        if self.template is None and (c > 0.72 or self.view[::8, ::8].mean() > 24.0):
            self.anchor = f.copy()
            self.template = f.copy()
        elif (
            self.template is not None
            and c > 0.30
            and sim > 0.65
            and dis < 0.20
            and self.miss < 3
        ):
            m = 0.89 * self.template + 0.11 * f
            self.template = m / np.linalg.norm(m)
        dt = max(1, t - self.last)
        prior = self.prior if self.prior is not None else self.p
        center = prior[:2] + (0.82 if c > 0.42 else 0.52) * (obs[:2] - prior[:2])
        side = np.clip(
            0.39 * self.p[2] + 0.61 * obs[2], 0.88 * self.p[2], 1.19 * self.p[2]
        )
        vel = clip_norm((center - self.p[:2]) / dt, 0.091 * self.p[2])
        self.v[:2] = 0.44 * self.v[:2] + 0.56 * vel
        self.p = np.r_[center, side]
        self.miss = 0
        self.last = t
        self.klt = points(self.prev, obs[:2] * self.size, wh * self.size)
        self.prevbox = wh
        return self.box(t), c


def describe(image, center, wh):
    x, y = center
    w, h = wh
    # A multi-part joint histogram distinguishes clothing of equal brightness.
    crop = cv2.warpAffine(
        image,
        np.array(
            [[w * 0.65 / 32, 0, x - w * 0.325], [0, h * 0.82 / 60, y - h * 0.41]], "f"
        ),
        (32, 60),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    ycc = cv2.cvtColor(crop, cv2.COLOR_RGB2YCrCb)
    light, a, b = ycc.astype("i").transpose(2, 0, 1)
    a = ((a - 92) // 9).clip(0, 7)
    b = ((b - 92) // 9).clip(0, 7)
    color = 8 * a + b
    deriv = np.abs(cv2.Laplacian(ycc[:, :, 0], cv2.CV_16S))
    edge = np.minimum((np.log2(deriv.astype("f") + 1.0) * 1.25).astype("i"), 9)

    def block(i, j):
        C = color[i:j].ravel()
        v = light[i:j].ravel() // 27
        return np.concatenate(
            (
                0.53 * np.bincount(C, minlength=64),
                0.19 * np.bincount(v, minlength=10),
                0.16 * np.bincount(edge[i:j].ravel(), minlength=10),
                0.12 * np.bincount((C // 8) * 4 + v // 3, minlength=32),
            )
        ) / len(C)

    return np.sqrt(
        np.concatenate([block(0, 60) * 0.36, block(3, 27) * 0.38, block(29, 59) * 0.26])
    ).astype("f")


class _Identity(_Spatial):
    def reset(self):
        super().reset()
        self.neighbor = None
        self.recent_pair = None
        self.matches = deque(maxlen=20)
        self.distractors = deque(maxlen=24)
        self.fixed = None
        self.sizes = deque(maxlen=11)
        self.last_seen = None
        self.last_reliable = None
        self.compact = False
        self.just_found = False
        self.uncertain = 0
        self.released = False

    def unseen_for(self, t):
        return t + 1 if self.last_seen is None else t - self.last_seen

    def visible(self, t):
        return self.last_seen is not None and self.unseen_for(t) < 6

    def _id(self, f):
        if self.fixed is None:
            return 1.0, 0.0
        seed = f @ self.fixed
        own = max((v @ f for v in self.matches), default=seed)
        alt = max((v @ f for v in self.distractors), default=0.0)
        return 0.44 * seed + 0.56 * own, alt

    def select(self, t, z):
        prior = self.prior
        self.just_found = False
        # The operator cannot shrink to a distant bystander within a few frames.
        # Clip to the sensor before measuring scale. A detector can extrapolate
        # far beyond a screen border when following a departing person.
        compact = self.compact
        if self.last_reliable is not None and len(self.sizes) >= 4:
            elapsed = max(0, t - self.last_reliable)
            floor = np.interp(elapsed, [0, 14, 85, 240], [0.55, 0.48, 0.39, 0.20])
            low = float(np.median(self.sizes)) * floor
            idx = np.flatnonzero(z[:, 4] * z[:, 5] > 0.06)
            wh = z[idx, 2:4] / self.r
            center = z[idx, :2] / self.r + self.lo
            lo, hi = (
                np.maximum(0, center - 0.5 * wh),
                np.minimum(self.wh, center + 0.5 * wh),
            )
            side = (hi - lo).max(1)
            keep = side >= low
            early = np.zeros(len(idx), dtype=bool)
            if prior is not None:
                # Foreshortening changes scale quickly as a person gets down on
                # the floor. A nearby, overlapping box can still be reliable.
                inc = np.abs((lo + hi) * 0.5 - prior[:2]) / max(prior[2], 32.0)
                tight = (
                    (inc[:, 0] < 0.18) & (inc[:, 1] < 0.24) & (side > 0.52 * prior[2])
                )
                tight &= (z[idx, 4] * z[idx, 5] > 0.74) & (
                    side > 0.265 * np.median(self.sizes)
                )
                if self.unseen_for(t) <= 6 and not self.compact:
                    # When crouching the footprint can change in a few frames.
                    # Compare to the most recent high-confidence track as well
                    # as the longer scale history, then verify identity below.
                    early = (
                        tight & ~keep & (side >= 0.78 * min(prior[2], self.sizes[-1]))
                    )
                    early &= (inc[:, 0] < 0.13) & (inc[:, 1] < 0.16)
                    tight = early
                keep |= tight
                compact = bool(np.any(tight & (side <= low * 1.17)))
            z = z[idx[keep]]
            early = early[keep]
        else:
            early = np.zeros(len(z), dtype=bool)
        conf = z[:, 4] * z[:, 5]
        keep = np.flatnonzero(conf > 0.073)
        keep = keep[np.argsort(conf[keep])[::-1][:88]]
        pool = []
        rejected = False
        if keep.size:
            wh = z[keep, 2:4] / self.r
            center = z[keep, :2] / self.r + self.lo
            lo, hi = (
                np.maximum(0, center - 0.5 * wh),
                np.minimum(self.wh, center + 0.5 * wh),
            )
            wh = hi - lo
            center = 0.5 * (lo + hi)
            nms = cv2.dnn.NMSBoxes(
                np.column_stack([lo, wh]).tolist(), conf[keep].tolist(), 0.07, 0.52
            )
            for j in np.asarray(nms).ravel()[:8]:
                if wh[j].min() < 9 or wh[j].max() < 22:
                    continue
                cx = center[j]
                side = max(wh[j])
                p = np.r_[cx, side]
                c = float(conf[keep[j]])
                f = describe(self.view, cx * self.size, wh[j] * self.size)
                own, alt = self._id(f)
                # Even the first stranger to enter can occupy a vacated box.
                # Reject clear appearance contradictions before association.
                conflict = self.fixed is not None and own < 0.36
                if conflict or (early[keep[j]] and own < max(0.75, alt + 0.04)):
                    rejected = True
                    continue
                pool.append((keep[j], p, c, f, own, alt, wh[j]))
        # Two adjacent silhouettes can share the same descriptor for many
        # frames. Preserve their relative order until motion separates them.
        leader = None
        if prior is not None:
            stable = [i for i in pool if i[2] > 0.49 and i[1][2] > 0.27 * prior[2]]
            if t < 9 and len(stable) == 2 and self.neighbor is None:
                lhs, rhs = sorted(stable, key=lambda p: p[1][0])
                dx = rhs[1][0] - lhs[1][0]
                side = max(lhs[1][2], rhs[1][2])
                # A distant bystander can be almost identical in colour. Bind
                # order only when both boxes plausibly share a depth plane.
                scale = min(lhs[1][2], rhs[1][2]) / side
                feet = abs(
                    (lhs[1][1] + lhs[6][1] * 0.5) - (rhs[1][1] + rhs[6][1] * 0.5)
                )
                if (
                    0.116 * side < dx < 0.88 * side
                    and scale >= 0.75
                    and feet <= 0.24 * side
                    and lhs[3] @ rhs[3] > 0.92
                ):
                    mid = 0.5 * (lhs[1][0] + rhs[1][0])
                    if abs(mid - prior[0]) > 0.12 * dx:
                        self.neighbor = 1 if prior[0] > mid else -1
                        self.recent_pair = t
            if self.neighbor is not None and len(stable) >= 2:
                a, b = sorted(stable[:2], key=lambda p: p[1][0])
                item = b if self.neighbor == 1 else a
                dis = np.linalg.norm(item[1][:2] - prior[:2]) / prior[2]
                if (
                    t - self.recent_pair <= 90
                    and dis < 0.56
                    and 0.34 < item[1][2] / prior[2] < 2.08
                    and item[4] > 0.57
                ):
                    self.recent_pair = t
                    leader = item
        if leader is not None:
            idx, pos, c, _, own, _, wh = leader
            if (
                self.miss >= 2
                or abs(np.log(pos[2] / prior[2])) > 0.37
                or np.linalg.norm(pos[:2] - prior[:2]) > 0.23 * prior[2]
            ):
                self.p = pos.copy()
                self.prior = pos.copy()
                self.v.fill(0.0)
                self.template = feature(
                    self.view, *(pos[:2] * self.size), *(wh * self.size)
                )
                self.miss = 0
                self.reacquire = False
            ans = super().select(t, z[idx : idx + 1])
        elif prior is None or self.fixed is None or not self.distractors:
            if rejected:
                # Suppressed duplicates of a rejected proposal must not be
                # allowed back into the spatial selector by a second NMS.
                z = z[[row[0] for row in pool]]
            ans = super().select(t, z)
        else:
            best = -np.inf
            chosen = None
            opp = False
            lost = self.miss >= 2 or self.uncertain > 1
            for idx, p, c, f, own, alt, wh in pool:
                d = np.linalg.norm(prior[:2] - p[:2]) / max(prior[2], 32.0)
                gap = abs(np.log(p[2] / max(prior[2], 1.0)))
                diff = own - alt
                # Distractor votes only count when it strongly matches a seen actor.
                if alt > 0.70 and diff < -0.066 and (lost or diff < -0.12 or d > 0.07):
                    if d < 0.42:
                        opp = True
                    continue
                if self.maturity >= 4 and own < 0.56 and (d > 0.15 or lost):
                    continue
                if lost:
                    if (
                        gap > 1.36
                        or (own < 0.64 and d > 0.29)
                        or (diff < -0.025 and d > 0.34)
                    ):
                        continue
                    if d > min(3.2, 0.68 + 0.20 * self.miss) and not (
                        diff > 0.135 and own > 0.73
                    ):
                        continue
                elif (d > 0.40 or gap > 0.59) and not (
                    diff > 0.11 and own > 0.70 and d < 0.81
                ):
                    continue
                score = (
                    0.53 * np.log(max(1.0e-3, c))
                    + 4.4 * (own - 1)
                    + 5.3 * np.clip(diff, -0.23, 0.23)
                )
                score -= (
                    (1.6 * min(d, 0.70) ** 2 + gap**2)
                    if lost
                    else (10.0 * min(0.6, d) ** 2 + 2.8 * gap**2)
                )
                if score > best:
                    best = score
                    chosen = (idx, p, c, f, own, alt, wh)
            if chosen is not None:
                idx, p, c, f, own, alt, wh = chosen
                dist = np.linalg.norm(prior[:2] - p[:2]) / max(prior[2], 32.0)
                # Identity evidence after crossing overrides an incorrect motion prior.
                if (
                    own > 0.635
                    and own > alt + 0.045
                    and c > 0.22
                    and (dist > 0.19 or self.miss >= 2)
                ):
                    self.v.fill(0.0)
                    self.p = p.copy()
                    self.prior = p.copy()
                    self.template = feature(
                        self.view, *(p[:2] * self.size), *(wh * self.size)
                    )
                    self.miss = 0
                    self.reacquire = False
                ans = super().select(t, z[idx : idx + 1])
            else:
                if opp:
                    self.prior[:2] = self.p[:2] + clip_norm(
                        self.v[:2] * min(3, t - self.last), 0.1 * self.p[2]
                    )
                    self.flow = 0.0
                    self.klt = None
                ans = super().select(t, z[:0])
                if opp or self.released:
                    self.klt = None
                    self.released = True
                    if self.miss > 3:
                        self.v.fill(0.0)
        _, c = ans
        if not c or self.p is None or not pool:
            self.uncertain += 1
            return ans
        self.released = False
        self.uncertain = 0
        chosen = min(
            pool,
            key=lambda a: (
                np.linalg.norm(a[1][:2] - self.p[:2]) + 0.12 * abs(a[1][2] - self.p[2])
            ),
        )
        _, p, _, f, own, alt, _ = chosen
        self._evidence = (p, own, alt)
        if c > 0.27:
            self.compact = compact
            self.just_found = self.last_seen is not None and self.unseen_for(t) >= 6
            self.last_seen = t
            if c > 0.76 and (self.last_reliable is None or own >= 0.58):
                self.sizes.append(float(p[2]))
                self.last_reliable = t
        # The first RGB frame can be nearly black before auto-exposure
        # converges. Keep the crop, defer registering the appearance.
        if (
            self.fixed is None
            and c > 0.25
            and (c > 0.72 or self.view[::8, ::8].mean() > 24.0)
        ):
            self.fixed = f.copy()
        if self.fixed is not None:
            if (
                c > 0.69
                and own > max(0.65, alt + 0.055)
                and (len(self.matches) < 5 or t % 12 == 0)
            ):
                self.matches.append(f.copy())
            for _, other, r, v, _, _, wh in pool:
                if r < 0.56 or np.linalg.norm(other[:2] - p[:2]) < 0.27 * max(
                    p[2], other[2]
                ):
                    continue
                if (
                    0.42 < other[2] / p[2] < 2.15
                    and self._id(v)[0] < 0.845
                    and (len(self.distractors) < 4 or t % 15 == 0)
                ):
                    self.distractors.append(v.copy())
        return ans


@dataclass(frozen=True)
class PersonTrack:
    """Padded crop and confidence of the last measurement, including its age."""

    box: np.ndarray
    confidence: float
    age: int
    visible: bool
    reacquired: bool


class CropMargin:
    """Retain context if a foreshortened actor is redetected below the old scale."""

    def __init__(self):
        self.history = deque(maxlen=51)
        self.floor = 0.0
        self.until = -1

    def crop(self, t, box, visible, reacquired):
        width = float(box[2] - box[0])
        # Restrict the correction to an abrupt change at reacquisition. The
        # search region, identity descriptor and visibility are left intact.
        if reacquired:
            sizes = [x for x in self.history if x > 0.0]
            if len(sizes) >= 17:
                recent = np.percentile(sizes, 78.0)
                if 0.32 * recent < width < 0.67 * recent:
                    self.floor = 0.533 * recent
                    self.until = t + 480
        self.history.append(width if visible else 0.0)
        if self.until < t or (self.floor > 0 and width > 1.61 * self.floor):
            self.floor = 0.0
            self.until = -1
        if not self.floor or width >= self.floor:
            return box
        life = min(1.0, max(0.0, (self.until - t) / 45.0))
        pad = 0.5 * life * min(0.36 * width, self.floor - width)
        return box + np.array([-pad, -pad, pad, pad], dtype=box.dtype)


class StreamingPersonTracker:
    """Track one person from an optional initial xyxy selection.

    Supply current-frame boxes (x1, y1, x2, y2, confidence) on every step,
    or use a callable detector. The callable receives a 1x3x416x416 float32
    BGR crop in [0, 255] and returns N x (6 or more) predictions with
    center_x, center_y, width, height, objectness and person probability
    in crop pixels. It runs until initialized, then every third frame.
    A missed detection can trigger two additional same-person checks.
    The returned padded crop may extend beyond the image. Use reset between
    streams. No frame timestamps or lookahead are required.
    """

    def __init__(self, selection: np.ndarray | None = None):
        self._tracker = _Identity()
        self.reset(selection)

    def reset(self, selection: np.ndarray | None = None) -> None:
        """Clear all motion and appearance history and optionally select a person."""
        seed = None
        if selection is not None:
            box = np.asarray(selection, dtype=float)
            if (
                box.shape != (4,)
                or not np.isfinite(box).all()
                or np.any(box[2:] <= box[:2])
            ):
                raise ValueError("selection must be a finite xyxy rectangle")
            radius = 0.6 * (box[2:] - box[:2]).max()
            if radius < 10:
                raise ValueError("selection too small")
            center = (box[:2] + box[2:]) * 0.5
            seed = np.r_[center - radius, center + radius]
        self._tracker.start(seed)
        self._frame = 0
        self._shape = None
        self._confidence = 0.0
        self._margin = CropMargin()
        self._visible = False
        self._outage = False
        self._entry = None
        self._pending = None

    def _expand_entry(self, t, z):
        m = self._tracker
        if t == 0 and m.p is not None:
            margin = np.minimum(m.p[:2], m.wh - m.p[:2])
            if margin[0] < 0.26 * m.p[2]:
                self._entry = m.p.copy()
        seed = self._entry
        if seed is None or t == 0:
            return
        if t > 30 or m.maturity > 3 or m.p[2] > 1.45 * seed[2]:
            self._entry = None
            return
        active = z[:, 4] * z[:, 5]
        if active.max(initial=0) < 0.78:
            self._pending = None
            return
        j = np.argmax(active)
        wh = z[j, 2:4] / m.r
        cen = z[j, :2] / m.r + m.lo
        lo = np.maximum(0, cen - wh * 0.5)
        hi = np.minimum(m.wh, cen + wh * 0.5)
        cen = (lo + hi) * 0.5
        size = (hi - lo).max()
        # Require the growing proposal to cover the visible part of the
        # operator selection in two successive observations.
        err = np.maximum(0, np.maximum(lo - seed[:2], seed[:2] - hi))
        inward = np.sign(m.wh[0] / 2 - seed[0]) * (cen[0] - seed[0])
        prev = self._pending
        self._pending = None
        if (
            not 1.42 * seed[2] < size < 4 * seed[2]
            or np.linalg.norm(err) > 0.15 * seed[2]
            or not -0.14 * seed[2] < inward < 0.7 * size
            or (hi - lo).min() < 0.14 * size
        ):
            return
        self._pending = (cen, size)
        if (
            prev is not None
            and np.linalg.norm(prev[0] - cen) < 0.18 * size
            and 0.76 < prev[1] / size < 1.32
        ):
            last = m.last_seen
            frame = m.prev
            m.start(np.r_[cen - size * 0.6, cen + size * 0.6])
            m.last = t
            m.prior = m.p.copy()
            m.flow = 0.0
            m.edges = False
            m.last_seen = last
            m.prev = frame
            self._entry = None

    def step(
        self,
        rgb: np.ndarray,
        detections: np.ndarray | Callable[[np.ndarray], np.ndarray],
    ) -> PersonTrack:
        """Return the current measurement or a short motion extrapolation."""
        if (
            rgb.ndim != 3
            or rgb.shape[2] != 3
            or rgb.dtype != np.uint8
            or min(rgb.shape[:2]) < 16
            or max(rgb.shape[:2]) > 64 * min(rgb.shape[:2])
        ):
            raise ValueError("expected an H x W x 3 uint8 RGB frame")
        if self._shape is not None and rgb.shape != self._shape:
            raise ValueError("reset before changing resolution")
        t = self._frame
        m = self._tracker
        sparse = callable(detections) and t % 3 != 0 and m.p is not None
        retry = sparse and m.last_seen is not None and m.unseen_for(t) in (4, 5)
        if retry:
            # A dropped measurement must not advance the search, optical
            # flow, association or appearance history a second time.
            m = deepcopy(m)
        if sparse and not retry:
            box = m.box(t)
        else:
            if callable(detections):
                patch = m.search(t, rgb)
                z = np.asarray(detections(patch), dtype=np.float32)
                if z.ndim != 2 or z.shape[1] < 6:
                    raise ValueError("expected detector output with at least 6 columns")
                z = z[:, :6]
            else:
                external = np.asarray(detections, dtype=np.float32)
                if external.ndim != 2 or external.shape[1] != 5:
                    raise ValueError("expected N x 5 detections")
                m.search(t, rgb)
                z = np.ones((len(external), 6), np.float32)
                a, b = external[:, :2], external[:, 2:4]
                z[:, :2] = ((a + b) * 0.5 - m.lo) * m.r
                z[:, 2:4] = (b - a) * m.r
                z[:, 4] = external[:, 4]
            valid = (
                np.isfinite(z).all(1) & (z[:, 2:4] > 0).all(1) & (z[:, 4:] >= 0).all(1)
            )
            if not retry:
                self._expand_entry(t, z[valid])
            box, score = m.select(t, z[valid])
            if retry:
                accept = False
                if score >= 0.65 and m.last_seen == t:
                    p, own, alt = m._evidence
                    prior = self._tracker.predict(t)
                    accept = (
                        own >= max(0.65, alt + 0.06)
                        and 0.60 < p[2] / prior[2] < 1.55
                        and np.linalg.norm(p[:2] - prior[:2]) < 0.28 * prior[2]
                    )
                if accept:
                    self._tracker = m
                    self._confidence = score
                else:
                    m = self._tracker
                    box = m.box(t)
            else:
                self._confidence = score
        # A blank RGB buffer indicates input failure, independent of the last
        # detection time. Suppress extrapolated commands until a measurement
        # is available again. Explicit boxes have a separate validity source.
        outage = self._outage
        if callable(detections):
            probe = rgb[::16, ::16]
            if np.ptp(probe[..., 1]) == 0 and not np.ptp(probe, axis=(0, 1)).any():
                self._outage = True
            elif m.last_seen == t:
                self._outage = False
        elif m.last_seen == t:
            self._outage = False
        visible = m.visible(t) and not self._outage
        reacquired = visible and not self._visible and (m.just_found or outage)
        box = self._margin.crop(t, box, visible, reacquired)
        self._visible = visible
        self._shape = rgb.shape
        self._frame += 1
        return PersonTrack(
            box, float(self._confidence), m.unseen_for(t), visible, reacquired
        )
