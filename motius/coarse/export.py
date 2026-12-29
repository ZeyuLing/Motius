"""Standalone BVH export for a topologically ordered, metre-scale skeleton."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import FPS


def bvh(path, rig, local, root, *, fps=FPS):
    """Preserve all 73 named channels, including the labelled end joints."""
    if (
        isinstance(fps, (bool, np.bool_))
        or not isinstance(fps, (int, float, np.integer, np.floating))
        or not np.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError("Expected a positive sample rate")
    order, lines = [], ["HIERARCHY"]
    children = [[] for _ in rig.names]
    for i, parent in enumerate(rig.parents):
        if parent >= 0:
            children[parent].append(i)
    if any(any(t.isspace() or t in "{}" for t in name) for name in rig.names):
        raise ValueError("BVH joint names cannot contain whitespace or braces")

    def add(joint, prefix):
        order.append(joint)
        xyz = rig.offsets[joint] * 100 if joint else np.zeros(3)
        lines.extend(
            [
                prefix + ("JOINT " if joint else "ROOT ") + rig.names[joint],
                prefix + "{",
                prefix + "  OFFSET " + " ".join(f"{x:.7f}" for x in xyz),
                prefix
                + "  CHANNELS "
                + ("3 " if joint else "6 Xposition Yposition Zposition ")
                + "Zrotation Xrotation Yrotation",
            ]
        )
        for child in children[joint]:
            add(child, prefix + "  ")
        if not children[joint]:
            lines.extend(
                [
                    prefix + "  End Site",
                    prefix + "  {",
                    prefix + "    OFFSET 0 0 0",
                    prefix + "  }",
                ]
            )
        lines.append(prefix + "}")

    add(0, "")
    n = len(local)
    if local.shape != (n, len(order), 3, 3) or root.shape != (n, 3) or not n:
        raise ValueError("Mismatch between animation and skeleton")
    lines.extend(["MOTION", f"Frames: {n}", f"Frame Time: {1 / fps:.12f}"])
    with warnings.catch_warnings():
        # At a pole, one Euler representative is picked. The matrix is unchanged.
        warnings.filterwarnings(
            "ignore", message="Gimbal lock detected.*", category=UserWarning
        )
        angles = Rotation.from_matrix(local[:, order].reshape(-1, 3, 3)).as_euler("ZXY")
    channels = np.degrees(np.unwrap(angles.reshape(n, -1), axis=0))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
        np.savetxt(f, np.column_stack((root * 100, channels)), fmt="%.7f")
