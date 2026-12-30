"""Finite intervals of support on the horizontal reference plane.

The intervals belong to the execution scene. No mask or scene embedding is
passed to the flow. Frames without a supporting surface retain their world
height, even when it is negative.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kinematics import BODY73, TIPS, norm
from .program import EFFECTORS, positions


@dataclass(frozen=True)
class Ground:
    """Inclusive frame intervals where the y=0 plane exists.

    Pass an instance as floor=Ground([(0, 27)]) to refine a take that leaves
    the platform after frame 27. An empty sequence denotes an airborne take.
    """

    spans: tuple[tuple[int, int], ...]

    def __post_init__(self):
        prev = -1
        pairs = []
        try:
            for a, b in self.spans:
                if type(a) is not int or type(b) is not int or a <= prev or a > b:
                    raise ValueError("Expected ordered disjoint ground intervals")
                if pairs and a == prev + 1:
                    a = pairs.pop()[0]
                pairs.append((a, b))
                prev = b
        except TypeError as e:
            raise ValueError("Expected pairs of frame numbers") from e
        object.__setattr__(self, "spans", tuple(pairs))

    def active(self, n, program=None):
        active = np.zeros(n, bool)
        for a, b in self.spans:
            if b >= n:
                raise ValueError("Ground interval outside program")
            active[a : b + 1] = True
        if program is not None:
            if program.frames != n:
                raise ValueError("Ground timeline mismatch")
            for bind in program.bindings:
                if (bind.get("palm_support") or bind.get("toe_support")) and not active[
                    bind["start"] : bind["end"] + 1
                ].all():
                    raise ValueError("Missing ground for a planted palm or foot")
        return active

    @classmethod
    def departure(cls, program):
        """End the starting platform at the last explicit ground support.

        Use when the action leaves the platform. Free limb heights and pauses
        in flight cannot introduce additional landings.
        """
        tips = positions(program.execute())
        last = -1
        for bind in program.bindings:
            if bind.get("space", "world") != "world":
                continue
            end = bind["end"]
            foot = bind["joint"] in EFFECTORS[2:]
            if (
                bind.get("palm_support")
                or bind.get("toe_support")
                or (
                    foot
                    and -0.001
                    <= tips[end, EFFECTORS.index(bind["joint"]), 1]
                    <= 0.115001
                )
            ):
                last = max(last, int(end))
        if last < 0:
            raise ValueError("Departure requires an explicit plant")
        return cls(((0, last),))

    def lift(self, curves, rig, program, active, cap, offset):
        """Vertical change of coordinates private to the contact solver.

        Outside the intervals, place the lowest possible joint, goal and
        collider above the plane by a constant translation. The bound uses
        total chain length, allowed root correction and actual tool geometry.
        Apply the very same translation to rigid objects.
        """
        n = len(curves)
        low = min(curves[~active, 1].min(), positions(curves)[~active, :, 1].min())
        shift = norm(rig.offsets.astype(float)).sum() + cap + 1.0
        props = None
        if program is not None and program.bindings:
            from .shaft_clearance import geometry as shaft
            from .surface import geometry

            box = geometry(program, offset)
            tool = shaft(program, offset)
            if box is not None:
                low = min(low, box.gap[~active].min())
            if tool is not None:
                base, head, r, h = tool
                low = min(low, base[~active, 1].min() - r, head[~active, 1].min() - h)
            if box is not None or tool is not None:
                props = np.zeros((n, 3))
        dy = max(0.0, shift - low) * (~active)
        temp = curves.astype(float)
        temp[:, [1, 16, 19]] += dy[:, None]
        if props is not None:
            props[:, 1] = dy
            if offset is not None:
                props += offset
        else:
            props = offset
        return temp, dy, props

    @staticmethod
    def restore(out, dy, rig):
        out.root[:, 1] -= dy
        out.goals[:, :, 1] -= dy[:, None]
        if out.support[dy > 0].any():
            raise ArithmeticError("Support outside the ground interval")
        xyz = rig.positions(out.local, out.root)[:, BODY73[TIPS]]
        out.residual = norm(xyz - out.goals)
        return out
