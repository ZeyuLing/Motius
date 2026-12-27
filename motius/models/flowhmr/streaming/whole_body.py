"""Causal, synchronized 30 Hz FlowHMR and HaPTIC reconstruction."""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from .hand_fusion import HandFusion, HandState, _normalize
from .observer import MotionObserver, MotionState, retract, tangent

_WINDOW = 15


def _coefficients(strength: float, delay: float) -> Tensor:
    """Fit the trailing samples with a squared second-difference penalty."""
    identity = torch.eye(_WINDOW, dtype=torch.float64)
    velocity = identity.diff(dim=0)
    acceleration = velocity.diff(dim=0)
    system = identity + strength * (acceleration.T @ acceleration)
    return torch.linalg.solve(system, identity[-1] - delay * velocity[-1]).float()


def _windows(x, past):
    if past is None:
        past = x[:, :1].expand(-1, _WINDOW - 1, *x.shape[2:])
    seq = torch.cat((past, x), 1)
    return seq.unfold(1, _WINDOW, 1), seq[:, -(_WINDOW - 1) :].clone()


class BodyHistory(NamedTuple):
    network: MotionState
    corrections: Tensor
    orientations: Tensor
    roots: Tensor
    origin: Tensor


class WholeBodyState(NamedTuple):
    body: BodyHistory
    hands: HandState


class WholeBodyOutput(NamedTuple):
    rotations: Tensor
    translation: Tensor
    joints: Tensor
    support: Tensor
    accepted: Tensor
    state: WholeBodyState


class FilteredBody(MotionObserver):
    """Apply a trailing rotation fit to the observer and preserve its bone lengths.

    Load the trained MotionObserver state dict directly. The endpoint coefficients
    are fixed, so they add no learned parameters to the checkpoint.
    """

    def __init__(self, hidden=192):
        super().__init__(hidden)
        body = _coefficients(4.0, 0.14).repeat(22, 1)
        body[16:] = _coefficients(4.0 * 0.17, 0.14 * 0.55)
        self.register_buffer("body_filter", body[:, None, None, :], persistent=False)
        self.register_buffer(
            "correction_filter", _coefficients(72.0, 0.65), persistent=False
        )
        self.register_buffer("root_filter", _coefficients(7.0, 0.18), persistent=False)

    def refine(self, x, q, state: BodyHistory | None = None):
        pose, _, network, support, correction = super().forward(
            x, q, None if state is None else state.network
        )
        # Reduce drift in the correction itself. For the rotation fit always
        # retract onto SO(3) in the coordinates of the newest observation.
        samples, corrections = _windows(
            correction, None if state is None else state.corrections
        )
        raw = q @ retract(correction - 0.42 * (samples @ self.correction_filter))
        samples, orientations = _windows(
            raw, None if state is None else state.orientations
        )
        smooth = (samples * self.body_filter).sum(-1)
        world = raw @ retract(tangent(raw.mT @ smooth))

        bones = x - x.index_select(2, self.parents)
        change = (world @ q.mT).index_select(2, self.parents)
        relative = self.chain @ (change @ bones.unsqueeze(-1)).squeeze(-1)
        pelvis = pose[:, :, 0]
        history, roots = _windows(pelvis, None if state is None else state.roots)
        pelvis = history @ self.root_filter
        if state is None:
            first = pelvis[:, :1]
            origin = torch.cat(
                (first[..., :1], torch.zeros_like(first[..., 1:2]), first[..., 2:]), -1
            )
        else:
            origin = state.origin
        position = relative + (pelvis - origin)[:, :, None]
        return (
            position,
            world,
            BodyHistory(network, corrections, orientations, roots, origin),
            support,
        )

    def filter_body(self, rot6d, rest, trans, state: BodyHistory | None = None):
        if state is not None and state.origin.size(0) != rot6d.size(0):
            raise ValueError("Reset body history before changing batch size")
        position, rotation = self.forward_kinematics(rot6d, rest, trans)
        joints, world, updated, support = self.refine(position, rotation, state)
        local = self.to_local(world)[..., :2].flatten(-2)
        rotations = torch.cat((local, rot6d[:, :, 22:]), 2)
        return rotations, joints[:, :, 0] - rest[:, :, 0], joints, support, updated


class WholeBodyObserver(nn.Module):
    """Merge synchronized hand observations into a Y-up world-space body.

    Pass one track per batch element. Keep that order across calls. Pass None
    to start a new track. Inputs share B,T and can include a single instant.

    rot6d, rest and trans follow MotionObserver.forward_kinematics. Only the
    first 22 body joints are used. world_to_camera has shape [B,T,3,3].
    hands [B,T,2,16,3,3] holds left then right, each with one camera-space
    wrist and 15 local rotations. Confidence [B,T,2] is zero on missing hands.

    The result contains the body, left and right fingers in 52-joint order
    as local rotation matrices with a global pelvis. Translation and the
    22 world joints are in metres. The acceptance mask includes both wrists.
    """

    def __init__(self, body: FilteredBody, axes: Tensor):
        super().__init__()
        self.body = body
        self.fingers = HandFusion(axes)

    def forward(
        self,
        rot6d,
        rest,
        trans,
        world_to_camera,
        hands,
        confidence,
        state: WholeBodyState | None = None,
    ) -> WholeBodyOutput:
        if rot6d.ndim != 4 or rot6d.size(0) == 0 or rot6d.size(1) == 0:
            raise ValueError("Expected a nonempty batch and time dimension")
        b, t = rot6d.shape[:2]
        if (
            world_to_camera.shape != (b, t, 3, 3)
            or hands.shape != (b, t, 2, 16, 3, 3)
            or confidence.shape != (b, t, 2)
        ):
            raise ValueError("Camera, hands and confidence must match the body frames")
        if state is not None and state.body.origin.size(0) != b:
            raise ValueError("Reset whole-body history before changing batch size")
        x, q = self.body.forward_kinematics(rot6d, rest, trans)
        joints, world, updated, support = self.body.refine(
            x, q, None if state is None else state.body
        )
        local = _normalize(self.body.to_local(world))
        forearms = world_to_camera[:, :, None] @ world[:, :, 18:20]
        manual = None if state is None else state.hands
        fused, accepted = [], []
        for i in range(t):
            rotations, manual, good = self.fingers(
                hands[:, i],
                forearms[:, i],
                local[:, i, 20:22],
                confidence[:, i],
                manual,
            )
            fused.append(rotations)
            accepted.append(good)
        observed = torch.stack(fused, 1)
        rotations = torch.cat(
            (
                local[:, :, :20],
                observed[:, :, :, 0],
                observed[:, :, :, 1:].flatten(2, 3),
            ),
            2,
        )
        return WholeBodyOutput(
            rotations,
            joints[:, :, 0] - rest[:, :, 0],
            joints,
            support,
            torch.stack(accepted, 1),
            WholeBodyState(updated, manual),
        )
