"""Metrics available without a paired fine-motion target."""

from __future__ import annotations

import numpy as np

from .adapt import constraints, excess
from .kinematics import BODY73, FPS, TIPS, angles, fk, norm, to_global, trunk
from .program import positions
from .project import planted


def mean(x):
    return float(np.mean(x)) if np.size(x) else None


def maximum(x):
    return float(np.max(x)) if np.size(x) else None


def circular(delta):
    return np.rad2deg(abs((delta + np.pi) % (np.pi * 2) - np.pi))


def measure(local, root, curves, rig, program, *, ground=None):
    world = to_global(local[:, BODY73])
    x = fk(world, rig.body, root)
    command = positions(curves)
    actual = x[:, TIPS]
    if ground is None:
        present = slice(None)
        goals, support = planted(command)
    else:
        present = ground.active(len(command), program)
        goals = command.astype(float)
        support = np.zeros(command.shape[:2], bool)
        for i, j in ground.spans:
            goals[i : j + 1], support[i : j + 1] = planted(command[i : j + 1])
    world_fixed, relative = constraints(program)
    attached = world_fixed | relative
    goals[attached] = command[attached]
    goals[relative] += np.broadcast_to((root - curves[:, :3])[:, None], command.shape)[
        relative
    ]
    sustained = support[:-1] & support[1:]
    error = norm(actual - goals) * 1000
    contact = error[attached]
    active = error[support]
    slip = norm(np.diff(actual, axis=0))[sustained] * FPS * 1000
    yaw, _, _ = angles(world[:, 0])
    y, pitch, lean = angles(world[:, 4])
    target = excess(curves, rig)
    dt = np.diff(x, axis=0)
    accel = np.diff(dt, axis=0)
    dvel = np.diff(actual - command, axis=0)
    linear = rig.positions(local, root)
    linear = linear[present]
    toe = linear[:, [66, 67, 71, 72], 1]
    floor = np.minimum(0, toe.min(axis=1))
    rg = np.linalg.norm(root - curves[:, :3], axis=-1)
    chest = trunk(curves[:, 3] + curves[:, 5], curves[:, 4], curves[:, 7])
    so3 = np.rad2deg(
        np.arccos(((np.sum(world[:, 4] * chest, axis=(-2, -1)) - 1) * 0.5).clip(-1, 1))
    )
    angles_step = np.rad2deg(
        np.arccos(
            (
                (np.sum(local[:-1, BODY73] * local[1:, BODY73], axis=(-2, -1)) - 1) / 2
            ).clip(-1, 1)
        )
    )
    # Stance is defined by the instruction, independent of the generated motion.
    return {
        "frames": len(root),
        "keys": program.key_count,
        "attach": int(attached.sum()),
        "stance": int(support.sum()),
        "excess_rate": mean(target > 0),
        "excess_mm": mean(1000 * target.clip(0)),
        "excess_worst_mm": maximum(1000 * target.clip(0)),
        "tip_mm": mean(error),
        "tip_peak_mm": maximum(error),
        "hand_mm": mean(error[:, :2]),
        "ankle_mm": mean(error[:, 2:]),
        "contact_mm": mean(contact),
        "contact_peak_mm": maximum(contact),
        "support_mm": mean(active),
        "support_peak_mm": maximum(active),
        "sliding_mm_s": mean(slip),
        "root_mm": mean(rg * 1000),
        "root_peak_mm": maximum(rg * 1000),
        "pitch_deg": mean(circular(pitch - curves[:, 4])),
        "yaw_deg": mean(circular(yaw - curves[:, 3])),
        "twist_deg": mean(circular(y - yaw - curves[:, 5])),
        "lean_deg": mean(circular(lean - curves[:, 7])),
        "chest_deg": mean(so3),
        "below_peak_mm": maximum(-1000 * np.minimum(0, linear[..., 1])),
        "head_peak_mm": maximum(-1000 * np.minimum(0, linear[:, 7:9, 1])),
        "toe_below_mm": mean(-1000 * floor),
        "toe_below_peak_mm": maximum(-1000 * floor),
        "vel_error_mm": mean(1000 * norm(dvel)),
        "acc_mm": mean(norm(accel) * 1000),
        "jerk_mm": mean(norm(np.diff(accel, axis=0)) * 1000),
        "acc_ref_mm": mean(norm(np.diff(command, n=2, axis=0)) * 1000),
        "acc_tip_mm": mean(norm(np.diff(actual, n=2, axis=0)) * 1000),
        "joint_p99_deg": float(np.percentile(angles_step, 99))
        if angles_step.size
        else None,
        "joint_peak_deg": maximum(angles_step),
    }
