"""Inference and teacher-aligned training on frame-causal 491-D states."""

from typing import NamedTuple
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .attention import causal, IMAGE, MOTION


class StreamingFlowHMR(nn.Module):
    """One-pass student. Call with state=None for each new video or track.

    The caller supplies a compatible FlowHMR network and weights trained with
    causal attention. The base model's sampling schedule is unchanged outside
    this wrapper. Inputs must contain current or past image and camera data
    only. Caller-owned state lets streams share the same network.
    """

    def __init__(self, network):
        super().__init__()
        if (
            network.mask_mode != "narrowband_v2m"
            or network.narrowband_length != MOTION
            or network.narrowband_tm_length != 0
            or network.narrowband_tt_length not in (None, IMAGE)
            or network.insert_start_token
            or network.with_long_skip_connection
        ):
            raise ValueError("Incompatible attention configuration for the causal student")
        # The causal path uses a fixed image history. Do not mutate
        # the shared network or change offline sampling for the original bundle.
        self.net = network

    def forward(
        self, feature: Tensor, camera: Tensor, valid: Tensor | None = None, *, state=None, cache=False
    ):
        """Return latent [B,T,491] and optional state for the next call.

        Pass aligned rotation features [B,T,9]. A false mask value excludes a
        key from future attention. For continuous decoding use valid frames.
        """
        if feature.ndim != 3 or min(feature.shape[:2]) < 1 or camera.shape != (*feature.shape[:2], 9):
            raise ValueError("Expected nonempty aligned features and flattened 3x3 rotations")
        if not feature.is_floating_point() or not camera.is_floating_point():
            raise ValueError("The network expects floating point image and camera features")
        if valid is None:
            valid = torch.ones(feature.shape[:2], device=feature.device, dtype=torch.bool)
        if valid.shape != feature.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("Expected a boolean B x T mask")
        if state is not None and state[0].shape[0] != len(feature):
            raise ValueError("Reset the stream before changing batch size")
        x = feature.new_zeros(*feature.shape[:2], 491)
        return causal(self.net, x, feature, camera, feature.new_zeros(len(x)), valid, state, cache)


class DecodeState(NamedTuple):
    shape_sum: Tensor
    horizontal: Tensor
    frames: int


def decode_body(codec, latent: Tensor, state: DecodeState | None = None, *, hand_rot6d: Tensor | None = None):
    """Decode consecutive frames using running betas and integrated velocity.

    Fuses optional 30 local MANO rotations in left-then-right order. Six-vectors
    use the interleaved first two columns of the rotation matrix. Return only
    observed body channels when no hand is supplied by setting fingers to rest.
    """
    if latent.ndim != 3 or latent.shape[-1] != 491 or not latent.shape[1]:
        raise ValueError("Expected a nonempty [B,T,491] latent")
    if codec.motion_style != "basic" or codec.fps != 30:
        raise ValueError("Requires basic FlowHMR representation at 30 Hz")
    x = latent.float()
    b, t = x.shape[:2]
    vel = x[..., :2] * codec.smooth_root_vel_std[..., [0, 2]] + codec.smooth_root_vel_mean[..., [0, 2]]
    shape = x[..., 471:481] * codec.rep_shapes_std[..., :10] + codec.rep_shapes_mean[..., :10]
    local = (
        x[..., 3:6] * codec.local_joints_positions_std[:, :, 0] + codec.local_joints_positions_mean[:, :, 0]
    )
    if state is None:
        state = DecodeState(torch.zeros_like(shape[:, :1]), torch.zeros_like(vel[:, :1]), 0)
        vel = F.pad(vel[:, 1:], (0, 0, 1, 0))
    if state.shape_sum.shape != (b, 1, 10) or state.horizontal.shape != (b, 1, 2):
        raise ValueError("Reset decoder state before changing batch size")
    count = torch.arange(1, t + 1, device=x.device)[None, :, None] + state.frames
    running = shape.cumsum(1) + state.shape_sum
    beta = F.pad(running / count, (0, 6))
    xy = (vel / 30).cumsum(1) + state.horizontal
    pelvis = local + torch.stack((xy[..., 0], torch.zeros_like(xy[..., 0]), xy[..., 1]), -1)
    rest = codec.body_model.compute_j_shaped(beta.reshape(-1, 16))[:, 0].reshape(b, t, 3)
    rot = x[..., 159:471].reshape(b, t, 52, 6) * codec.local_rot_data_std + codec.local_rot_data_mean
    if hand_rot6d is None:
        hand_rot6d = x.new_tensor([1, 0, 0, 1, 0, 0]).expand(b, t, 30, 6)
    if hand_rot6d.shape != (b, t, 30, 6):
        raise ValueError("Expected 30 hand joints with rotations aligned to the body")
    rot = torch.cat((rot[:, :, :22], hand_rot6d), 2)
    new = DecodeState(running[:, -1:].clone(), xy[:, -1:].clone(), state.frames + t)
    return dict(rot6d=rot, shapes=beta, trans=pelvis - rest, pelvis=pelvis), new
