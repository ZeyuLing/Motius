"""Readout and finite-support temporal calibration for local finger rotations.

A readout is tied to the exact body checkpoint from which it was trained.
It may replace the three one-way modules only. Executed finger tracks are
applied downstream by the usual editing and contact path.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from .kinematics import BODY73, EXTRA73, from_six, six
from .pack import file_hash

PARTS = ("extra_input", "extra_block", "extra")
FORMAT = "finger-head-v1"
RADIUS = 7


def digits(rig):
    """Nonterminal extra joints on branches rooted at either wrist."""
    hands = set(BODY73[[11, 15]])
    found = []
    for i in EXTRA73:
        parent = rig.parents[i]
        while parent >= 0 and parent not in BODY73:
            parent = rig.parents[parent]
        if parent in hands and i in rig.parents:
            found.append(int(i))
    return tuple(found)


def _box(x, width):
    # Use the same order of addition for every window, including chunk edges.
    z = np.pad(x, ((width, width), (0, 0), (0, 0)))
    view = np.lib.stride_tricks.sliding_window_view(z, 2 * width + 1, axis=0)
    t = np.arange(len(x))
    count = 1 + np.minimum(width, t) + np.minimum(width, len(x) - 1 - t)
    return view.sum(axis=-1) / count.astype(x.dtype)[:, None, None]


@dataclass(frozen=True)
class FingerFilter:
    joints: tuple[int, ...]
    smooth: float
    boost: float

    def __post_init__(self):
        if (
            not self.joints
            or len(set(self.joints)) != len(self.joints)
            or not set(self.joints).issubset(EXTRA73)
        ):
            raise ValueError("Expected distinct non-body joints")
        if not (0 <= self.smooth <= 1 and 0 <= self.boost <= 1.25):
            raise ValueError("Invalid finger filter weights")

    def apply(self, local):
        """Damp frame jitter and preserve coherent changes over 3 to 15 frames."""
        if not len(local):
            return local.copy()
        x = six(local[:, self.joints])
        short, long = _box(x, 1), _box(x, RADIUS)
        y = x + self.smooth * (short - x) + self.boost * (short - long)
        out = local.copy()
        out[:, self.joints] = from_six(y)
        return out

    def stream(self, blocks):
        """Retain seven neighboring poses on each side. Never reset at a seam."""
        pending = deque()
        data = None
        start = 0

        def release(final):
            nonlocal start, data
            while pending and (final or start + pending[0] + RADIUS <= len(data)):
                n = pending.popleft()
                end = start + n
                yield self.apply(data[: end + RADIUS])[start:end].copy()
                drop = max(0, end - RADIUS)
                data = data[drop:].copy()
                start = end - drop

        for block in blocks:
            if not len(block):
                continue
            data = block.copy() if data is None else np.concatenate((data, block))
            pending.append(len(block))
            yield from release(False)
        yield from release(True)


def install(path, base, net, rig):
    """Load a checkpoint-specific readout into a newly constructed sampler."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != FORMAT or state.get("base") != file_hash(base):
        raise ValueError("Finger readout does not match the body checkpoint")
    joints = digits(rig)
    if tuple(state["joints"]) != joints:
        raise ValueError("Finger readout joint order differs from this rig")
    filt = FingerFilter(joints, state["smooth"], state["boost"])
    parts = torch.nn.ModuleDict({k: getattr(net, k) for k in PARTS})
    weights = state["head"]
    layout = parts.state_dict()
    if layout.keys() != weights.keys():
        raise ValueError("Incorrect finger readout modules")
    for k, x in weights.items():
        if (
            x.shape != layout[k].shape
            or not x.is_floating_point()
            or not torch.isfinite(x).all()
        ):
            raise ValueError(f"Invalid finger readout tensor {k}")
    parts.load_state_dict(weights, strict=True)
    return filt


class PairedReadout:
    """One body solve, two independently integrated local rotation fields."""

    def __init__(self, net, reference):
        from .flow import EXTRA_DIM, STATE

        self.net = net
        self.reference = reference
        self.cfg = net.cfg
        self.state_dim = STATE + EXTRA_DIM

    def __call__(self, *args):
        return self.net(*args, reference=self.reference)


def _protected(rig, xyz, wrist, end, program, keys):
    """A hand cannot affect a prop outside the sphere of its maximum reach."""
    from .kinematics import norm, tr, vec
    from .shaft_clearance import clearance
    from .shaft_clearance import geometry as shaft
    from .surface import geometry as box

    side = "Lhand" if wrist == 39 else "Rhand"
    keep = np.zeros(len(xyz), bool)
    for name, track in (keys or {}).items():
        if wrist < rig.names.index(name) < end:
            keep[int(track[0][0]) : int(track[-1][0]) + 1] = True
    for binding in program.bindings:
        if binding["joint"] == side:
            keep[binding["start"] : binding["end"] + 1] = True

    if not program.bindings:
        return keep
    lengths = np.zeros(73)
    for j in range(wrist + 1, end):
        lengths[j] = lengths[rig.parents[j]] + norm(rig.offsets[j])
    reach = float(lengths.max()) + 0.015
    x = xyz[:, wrist].astype(float)
    obj = box(program)
    if obj is not None:
        rel = vec(tr(obj.rotation), x - obj.center)
        keep |= norm(np.maximum(0, np.abs(rel) - obj.extent)) <= reach
    tool = shaft(program)
    if tool is not None:
        keep |= clearance(x, x, *tool) <= reach
    return keep


def apply_unbound(result, raw, joints, rig, program, keys=None, floor=True):
    """Replace only free digits after the body/prop solve. Keep palm FK exact."""
    from scipy.ndimage import distance_transform_edt

    from .clearance import clear_digits
    from .continuity import matrix, rotvec
    from .ground import Ground
    from .kinematics import tr

    ref = result.local
    xyz = rig.positions(ref, result.root)
    proposed = ref.copy()
    sides = []
    for wrist, end in ((39, 63), (12, 36)):
        group = [j for j in joints if wrist < j < end]
        if not group:
            continue
        keep = _protected(rig, xyz, wrist, end, program, keys)
        if keep.all():
            continue
        proposed[:, group] = raw[:, group]
        if keep.any():
            alpha = np.minimum(1, distance_transform_edt(~keep) / RADIUS)
            blend = (alpha > 0) & (alpha < 1)
            where = np.ix_(blend, group)
            base = ref[where]
            delta = rotvec(proposed[where] @ tr(base))
            w = alpha[blend, None, None]
            proposed[where] = matrix(delta * (w * w * (3 - 2 * w))) @ base
            proposed[np.ix_(keep, group)] = ref[np.ix_(keep, group)]
        sides.append((wrist, end, group, keep))
    if floor and sides:
        present = (
            floor.active(len(ref), program)
            if isinstance(floor, Ground)
            else np.ones(len(ref), bool)
        )
        # The solved wrist remains fixed. Move phalanges only and commit
        # a side only when its signed floor clearance is still feasible.
        clear_digits(
            proposed,
            rig,
            result.root,
            np.repeat(present[:, None], 2, axis=1),
            clearance=0.002,
        )
        after = rig.positions(proposed, result.root)
    for wrist, end, group, keep in sides:
        if floor:
            target = np.minimum(0, xyz[:, wrist:end, 1].min(axis=1))
            achieved = after[:, wrist:end, 1].min(axis=1)
            if np.any(present & (~keep) & (achieved < target - 1e-6)):
                continue
        where = np.ix_(~keep, group)
        ref[where] = proposed[where]
