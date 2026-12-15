"""Decode official video HMR predictions without any ground-truth coordinates.

OnlineHMR and TRAM's released evaluation paths include temporal averaging and
smoothing. An imported prediction is not a latency measurement.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

from .monocular_capture import (
    CoordinateSystem, GRAVITY_WORLD_Y_UP, MonocularCaptureResult, MonocularTrack,
)

SMPL24 = tuple("""pelvis left_hip right_hip spine1 left_knee right_knee spine2
left_ankle right_ankle spine3 left_foot right_foot neck left_collar right_collar
head left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist
left_hand right_hand""".split())
ONLINE_REV = "5236d2206068027e1b73480e34903092728f84f5"
TRAM_REV = "4861c112f3c148201326680a50c9199650da6088"
DUOMO_REV = "cfc1cdc44368228438ff579158f19e135173fa42"
WHAM_REV = "2b54f7797391c94876848b905ed875b154c4a295"
ONLINE_CAMERA = CoordinateSystem("incremental_slam", "-Y", "+Z", origin="initial_camera")


def _hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _checked(value, shape):
    x = torch.as_tensor(value, device="cpu", dtype=torch.float32)
    if x.shape != shape or not torch.isfinite(x).all():
        raise ValueError(f"Expected a finite tensor of shape {shape}, got {tuple(x.shape)}")
    return x


def _rotation(m):
    if ((m.mT @ m - torch.eye(3)).abs().max() > 0.005
            or (torch.det(m) - 1).abs().max() > 0.005):
        raise ValueError("Expected proper rotation matrices")
    return m


def _materialize(data, smpl, rot, trans, ids, track_id, *, chunk=128):
    from scipy.ndimage import gaussian_filter
    t = len(ids)
    if t == 0 or min(ids) < 0 or chunk < 1:
        raise ValueError("Invalid sequence or chunk size")
    pose = _rotation(_checked(data["pred_rotmat"], (t, 24, 3, 3)))
    shape = _checked(data["pred_shape"], (t, 10))
    betas = shape.mean(dim=0, keepdim=True).repeat(t, 1)
    shift = _checked(data["pred_trans"], (t, 1, 3))
    outputs = []
    for i in range(0, t, chunk):
        s = slice(i, i + chunk)
        body = smpl(body_pose=pose[s, 1:], global_orient=pose[s, :1],
                    betas=betas[s], transl=shift[s, 0], pose2rot=False)
        outputs.append((body.vertices, body.joints[:, :24]))
    verts, joints = [torch.cat(values) for values in zip(*outputs)]
    world_j = torch.einsum("bij,bnj->bni", rot, joints) + trans[:, None]
    world_v = torch.einsum("bij,bnj->bni", rot, verts) + trans[:, None]
    root = world_j[:, 0]
    delta = torch.from_numpy(gaussian_filter(root.numpy(), sigma=3, axes=0)) - root
    world_j += delta[:, None]
    world_v += delta[:, None]
    return MonocularTrack(
        track_id=track_id, frame_ids=ids, valid=np.ones(t, dtype=bool),
        body_model="smpl", joint_names=SMPL24, shape_parameters=betas.numpy(),
        joints_camera=joints.numpy(), vertices_camera=verts.numpy(),
        joints_world=world_j.numpy(), vertices_world=world_v.numpy(),
        root_translation_camera=shift[:, 0].numpy(),
        native_parameters={"pred_rotmat": pose.numpy(), "pred_shape": shape.numpy(),
                           "pred_trans": shift.numpy(), "world_root_filter_delta": delta.numpy()},
    )


def _result(name, revision, digest, fps, track, axes, metadata, extrinsics=None):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid input fps")
    return MonocularCaptureResult(
        source_model=name, source_revision=revision, checkpoint_sha256=digest,
        original_fps=fps, output_fps=fps, tracks=(track,),
        world_coordinate_system=axes, camera_to_world=extrinsics,
        frame_timestamps=track.frame_ids.astype(float) / fps,
        metadata={"temporal_context": "offline", **metadata},
    )


@torch.inference_mode()
def decode_onlinehmr_emdb2(human_path, camera_path, smpl, *, checkpoint_sha256, chunk=128):
    """Apply the official EMDB-2 replay convention, including the absent frame zero."""
    human_path, camera_path = Path(human_path), Path(camera_path)
    if camera_path.name != human_path.stem + "_images_incremental_all.txt":
        raise ValueError("Mismatched camera and human sequence IDs")
    cam = np.loadtxt(camera_path, dtype=np.float64, ndmin=2)
    t = len(cam)
    if cam.shape != (t, 8) or t < 2 or not np.isfinite(cam).all():
        raise ValueError("Expected camera rows [scale, tx, ty, tz, qx, qy, qz, qw]")
    scale = float(cam[:2, 0].mean())
    if scale <= 0:
        raise ValueError("Non-positive camera scale")
    trans = torch.tensor(cam[:, 1:4], dtype=torch.float32) * scale
    # Preserve wxyz order even in the norm reduction for FP32 source parity.
    q = torch.tensor(cam[:, [7, 4, 5, 6]].copy(), dtype=torch.float32)
    w, x, y, z = q.unbind(1)
    s = 2.0 / q.square().sum(1)
    if not torch.isfinite(s).all():
        raise ValueError("Degenerate camera rotation")
    rot = _rotation(torch.stack((
        1-s*(y*y+z*z), s*(x*y-z*w), s*(x*z+y*w),
        s*(x*y+z*w), 1-s*(x*x+z*z), s*(y*z-x*w),
        s*(x*z-y*w), s*(y*z+x*w), 1-s*(x*x+y*y)
    ), -1).reshape(t, 3, 3))
    with np.load(human_path, allow_pickle=False) as data:
        track = _materialize(data, smpl, rot, trans, np.arange(1, t+1), "person_0", chunk=chunk)
    transform = np.broadcast_to(np.eye(4, dtype=np.float32), (t, 4, 4)).copy()
    transform[:, :3, :3], transform[:, :3, 3] = rot.numpy(), trans.numpy()
    return _result("OnlineHMR", ONLINE_REV, checkpoint_sha256, 30., track, ONLINE_CAMERA,
                   {"camera_sha256": _hash(camera_path), "human_sha256": _hash(human_path),
                    "protocol": "official EMDB-2 replay",
                    "checkpoint_role": "reference release only, archive producer unknown", "first_frame_available": False,
                    "camera_scale": scale, "root_filter_sigma": 3, "shape": "sequence_mean"},
                   transform)


@torch.inference_mode()
def decode_tram(data, camera, smpl, *, track_id, fps, checkpoint_sha256):
    """Decode a trusted TRAM hps_track mapping and camera mapping before floor alignment."""
    ids = np.asarray(data["frame"])
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids) or ids.min() < 0:
        raise ValueError("Invalid source frame IDs")
    rot = _rotation(_checked(np.asarray(camera["world_cam_R"])[ids], (len(ids), 3, 3)))
    trans = _checked(np.asarray(camera["world_cam_T"])[ids], (len(ids), 3))
    track = _materialize(data, smpl, rot, trans, ids, track_id)
    return _result("TRAM", TRAM_REV, checkpoint_sha256, fps, track, GRAVITY_WORLD_Y_UP,
                   {"root_filter_sigma": 3, "floor_shift": False, "shape": "sequence_mean"})


def decode_duomo(data, *, fps, checkpoint_sha256, regressor):
    """Use the include_smpl=True path. Regress after gravity alignment of the mesh."""
    valid = np.asarray(data["valid_frame"])
    t = len(valid)
    if valid.shape != (t,) or not t or not np.isin(valid, (0, 1)).all():
        raise ValueError("Invalid frame mask")
    reg = _checked(regressor, (24, 6890))
    cam, world = [_checked(data[f"pred_v3d_{key}"], (t, 6890, 3)) for key in ("cam", "world")]
    track = MonocularTrack(
        track_id="person_0", frame_ids=np.arange(t), valid=valid.astype(bool),
        body_model="smpl", joint_names=SMPL24,
        vertices_camera=cam.numpy(), vertices_world=world.numpy(),
        joints_camera=(reg @ cam).numpy(), joints_world=(reg @ world).numpy(),
    )
    return _result("DuoMo", DUOMO_REV, checkpoint_sha256, fps, track, GRAVITY_WORLD_Y_UP,
                   {"mesh": "post-gravity SMPL", "regressor_sha256":
                    hashlib.sha256(reg.numpy().tobytes()).hexdigest()})


def decode_wham(data, *, track_id, fps, checkpoint_sha256):
    """Read one trusted WHAM demo result without executing pickle payloads."""
    ids = np.asarray(data["frame_ids"])
    t = len(ids)
    if not t or ids.min() < 0:
        raise ValueError("Empty or invalid WHAM track")
    pose, world = [_checked(data[k], (t, 72)).numpy().reshape(t, 24, 3)
                   for k in ("pose", "pose_world")]
    track = MonocularTrack(
        track_id=track_id, frame_ids=ids, valid=np.ones(t, bool),
        body_model="smpl", poses_axis_angle=world,
        shape_parameters=_checked(data["betas"], (t, 10)).numpy(),
        root_translation_camera=_checked(data["trans"], (t, 3)).numpy(),
        root_translation_world=_checked(data["trans_world"], (t, 3)).numpy(),
        vertices_camera=_checked(data["verts"], (t, 6890, 3)).numpy(),
        native_parameters={"pose_camera": pose},
    )
    return _result("WHAM", WHAM_REV, checkpoint_sha256, fps, track, GRAVITY_WORLD_Y_UP,
                   {"pose_space": "world", "translation_world": "integrated hip motion"})
