"""Wrist-relative hand geometry. All positions are metres in one camera basis."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HandErrors:
    frames: np.ndarray
    valid: np.ndarray
    covered: np.ndarray
    mpjpe: np.ndarray
    pa_mpjpe: np.ndarray
    tip: np.ndarray
    acceleration: np.ndarray
    pve: np.ndarray | None
    palm: np.ndarray | None


def _points(data, shape, mask):
    x = np.asarray(data)
    if x.shape != shape:
        raise ValueError(f"Expected {shape}, got {x.shape}")
    x = np.asarray(x[mask], dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite hand observation")
    return x


def _proper(rot):
    return (np.allclose(rot.swapaxes(1, 2) @ rot, np.eye(3), atol=1e-4)
            and np.allclose(np.linalg.det(rot), 1, atol=1e-4))


def _similarity_error(p, q):
    a = p - p.mean(1, keepdims=True)
    b = q - q.mean(1, keepdims=True)
    denom = (a**2).sum((1, 2))
    if np.any(denom <= 1e-16) or np.any((b**2).sum((1, 2)) <= 1e-16):
        raise ValueError("Degenerate hand for Procrustes fit")
    u, s, vh = np.linalg.svd(a.transpose(0, 2, 1) @ b)
    signs = np.ones_like(s)
    signs[:, -1] = np.sign(np.linalg.det(u @ vh))
    scale = (s * signs).sum(1) / denom
    delta = (a @ ((u * signs[:, None]) @ vh)) * scale[:, None, None] - b
    return np.linalg.norm(delta, axis=2).mean(1) * 1000


def evaluate_hand_track(prediction, reference, *, frame_ids, valid, predicted, fps=30,
                        vertices=None, reference_vertices=None, palm=None, reference_palm=None):
    """Evaluate one hand, one view and one uninterrupted timeline at a time.

    Supply all target frames including misses, boolean masks and the same 21
    landmarks in wrist, thumb, index, middle, ring, little order. Data outside
    the jointly valid mask do not enter the distance metrics. In DexYCB S0,
    use the dataset's full 21x3 -1 sentinel to set valid=False.
    """
    ids = np.asarray(frame_ids)
    if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
            or ids.min() < 0 or np.any(ids[1:] <= ids[:-1])):
        raise ValueError("Expected strictly increasing nonnegative frame indices")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid frame rate")
    valid, predicted = np.asarray(valid), np.asarray(predicted)
    if any(v.dtype != np.bool_ or v.shape != ids.shape for v in (valid, predicted)):
        raise ValueError("Expected boolean masks for every frame")
    mask = valid & predicted
    n = len(ids)
    p, q = (_points(a, (n, 21, 3), mask) for a in (prediction, reference))
    left, right = p[:, :1], q[:, :1]
    p, q = p - left, q - right
    delta = p - q
    errors = np.linalg.norm(delta, axis=-1) * 1000
    consecutive = np.diff(ids[mask]) == 1
    triples = consecutive[1:] & consecutive[:-1]
    accel = np.linalg.norm(np.diff(delta, n=2, axis=0)[triples], axis=-1).mean(1) * fps**2
    if (vertices is None) != (reference_vertices is None) or (palm is None) != (reference_palm is None):
        raise ValueError("Optional metrics require predictions and references together")
    pve = angle = None
    if vertices is not None:
        a, b = (_points(v, (n, 778, 3), mask) for v in (vertices, reference_vertices))
        pve = np.linalg.norm((a-left) - (b-right), axis=-1).mean(1) * 1000
    if palm is not None:
        a, b = (_points(r, (n, 3, 3), mask) for r in (palm, reference_palm))
        if not _proper(a) or not _proper(b):
            raise ValueError("Palm matrices must be proper camera-frame rotations")
        rel = a @ b.transpose(0, 2, 1)
        sine = np.linalg.norm(rel - rel.transpose(0, 2, 1), axis=(1, 2)) / np.sqrt(8)
        cosine = (np.trace(rel, axis1=1, axis2=2) - 1) / 2
        angle = np.degrees(np.arctan2(sine, cosine))
    return HandErrors(ids, valid, mask, errors.mean(1), _similarity_error(p, q),
                      errors[:, 4::4].mean(1), accel, pve, angle)


def summarize_hand_tracks(tracks):
    """Pool frame errors, not per-track means or per-track percentiles."""
    tracks = list(tracks)
    valid = sum(int(t.valid.sum()) for t in tracks)
    if not valid:
        raise ValueError("No valid reference frames")
    observed = sum(int(t.covered.sum()) for t in tracks)
    result = dict(tracks=len(tracks), valid_frames=valid, covered_frames=observed,
                  coverage_pct=100 * observed / valid,
                  consecutive_triples=sum(len(t.acceleration) for t in tracks))
    for field, key in (("mpjpe", "mpjpe_mm"), ("pa_mpjpe", "pa_mpjpe_mm"),
                       ("tip", "tip95_mm"), ("acceleration", "acceleration_m_s2"),
                       ("pve", "pve_mm"), ("palm", "palm_deg")):
        values = [getattr(t, field) for t in tracks]
        if any(v is None for v in values):
            if not all(v is None for v in values):
                raise ValueError(f"Mixed availability of {field}")
            result[key] = None
            continue
        values = np.concatenate(values)
        result[key] = (float(np.percentile(values, 95) if field == "tip" else values.mean())
                       if len(values) else None)
    return result


def dexycb_landmarks(joints, vertices, *, side):
    """DexYCB 21-point order using the original side-specific MANO template indices."""
    if side not in ("left", "right"):
        raise ValueError("Expected a left or right MANO mesh")
    j, v = np.asarray(joints), np.asarray(vertices)
    if j.ndim != 3 or j.shape[1:] != (16, 3) or v.shape != (len(j), 778, 3):
        raise ValueError("Expected MANO joint and vertex batches")
    tips = [745, 317, 444 if side == "right" else 445, 556, 673]
    ordered = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
    return np.concatenate((j, v[:, tips]), axis=1)[:, ordered]
