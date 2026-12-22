"""Vicon73 contact windows and locomotion transfer in metres, Y up.

These operators apply after synthesis. Contact windows refer to wrist
centres, not fingertips. They do not enforce joint limits or collisions.
"""

import numpy as np

import control_flow as cf


def pin_wrists(world, offsets, root, start, stop, paths, fade=9):
    """Return world rotations satisfying reachable wrist paths (inclusive).

    Map wrist indices 12 (right) and/or 39 (left) to full length T x 3
    world paths. A bad or unreachable request raises ValueError rather
    than returning a silent near miss. Preserve world hand orientation.
    """
    result = np.array(world, dtype=float, copy=True)
    n = len(result)
    b = np.asarray(offsets, dtype=float)
    if result.shape != (n, 73, 3, 3) or b.shape != (73, 3) or np.shape(root) != (n, 3):
        raise ValueError("Expected a Vicon73 motion")
    if not (0 <= start <= stop < n and fade >= 0) or not paths:
        raise ValueError("Invalid contact window")
    span = slice(start, stop + 1)
    x = cf.source_positions(result, b, np.asarray(root))
    t = np.arange(n)
    outside = np.maximum(start - t, t - stop)
    u = np.clip(outside / fade, 0, 1) if fade else (outside > 0).astype(float)
    w = (1 - u * u * (3 - 2 * u))[:, None]
    for wrist, target in paths.items():
        path = np.asarray(target, dtype=float)
        if wrist not in (12, 39) or path.shape != (n, 3) or not np.isfinite(path).all():
            raise ValueError("Expected a finite T x 3 path for wrist 12 or 39")
        j = wrist - 3
        base = x[:, j]
        goal = x[:, wrist] + w * (path - x[:, wrist])
        a, m, e = cf.norm(b[j + 1 : j + 4])
        gap = cf.norm(goal - x[:, j + 1])
        # Use the original clavicle position where a two-link solve suffices.
        pivot = cf.between(
            base, goal, x[:, j + 1], a, np.clip(gap, abs(m - e) + 1e-4, m + e - 1e-4)
        )
        elbow = cf.between(pivot, goal, x[:, j + 2], m, e)
        active = w[:, 0] > 0
        for i, vec in enumerate((pivot - base, elbow - pivot, goal - elbow)):
            result[active, j + i] = cf.align(
                result[active, j + i], b[j + i + 1], vec[active]
            )
    end = cf.source_positions(result, b, np.asarray(root))
    for wrist, path in paths.items():
        if not np.allclose(end[span, wrist], np.asarray(path)[span], rtol=0, atol=1e-5):
            raise ValueError("Wrist path is unreachable with the current torso")
    return result


def transfer_upper_body(source, locomotion):
    """Combine synchronized local rotations on the same rig.

    Keep the donor pelvis and legs. Cancel the changed pelvis orientation
    on Spine, preserving all upper world orientations and relative points.
    Use the donor root translation for FK. Check the new waist angle before
    applying the edit to strongly differing headings.
    """
    a = np.asarray(source, dtype=float)
    b = np.array(locomotion, dtype=float, copy=True)
    if a.ndim != 4 or a.shape != b.shape or a.shape[1:] != (73, 3, 3):
        raise ValueError("Expected synchronized Vicon73 rotations")
    b[:, 1:63] = a[:, 1:63]
    b[:, 1] = cf.tr(b[:, 0]) @ (a[:, 0] @ a[:, 1])
    return b
