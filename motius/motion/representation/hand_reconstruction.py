"""Geometry readers for open hand trackers. Never infer a hand side from its position."""
import numpy as np

from .monocular_capture import CoordinateSystem, MonocularCaptureResult, MonocularTrack


REVISIONS = {
    "hamer": "3a01849f4148352e9260b69bf28b65d1671a4905",
    "wilor": "fcb911312a38fa8badd30d9656a167485d61b8f9",
    "fah": "4c0902aab99edc3d2d20f0faa95b255783dd3913",
    "haptic": "f9362c1bdf2c1ea2bfa695be2d4e6f362371e7df",
    "hawor": "66c7d4108d58a716deccd192cb7645170cdc7bd7",
}
WRIST = CoordinateSystem("wrist_relative_camera", "-Y", "+Z", origin="hand_wrist")
NAMES = ("wrist",) + tuple(
    f"{finger}_{joint}" for finger in ("thumb", "index", "middle", "ring", "little")
    for joint in ("1", "2", "3", "tip")
)


def _numeric(value, shape):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    a = np.asarray(value, dtype=np.float32)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite hand data with shape {shape}")
    return a


def _pack(method, tracks, fps, digest):
    if not tracks or not np.isfinite(fps) or fps <= 0:
        raise ValueError("No track or invalid fps")
    return MonocularCaptureResult(
        source_model=method, source_revision=REVISIONS[method], checkpoint_sha256=digest,
        original_fps=fps, output_fps=fps, tracks=tuple(tracks), camera_coordinate_system=WRIST,
        metadata={"space": "wrist-relative camera axes", "coverage": "explicit frame IDs",
                  "side": "left/right from model input or tracker"},
    )


def _track(side, ids, joints, vertices, *, track_id):
    if side not in ("left", "right") or len(ids) == 0 or min(ids) < 0:
        raise ValueError("Invalid side or frame IDs")
    j = _numeric(joints, (len(ids), 21, 3))
    v = _numeric(vertices, (len(ids), 778, 3))
    wrist = j[:, :1]
    return MonocularTrack(
        track_id=str(track_id), frame_ids=np.asarray(ids), valid=np.ones(len(ids), bool),
        body_model="mano", joint_names=NAMES, joints_camera=j-wrist,
        vertices_camera=v-wrist, metadata={"side": side},
    )


def decode_hand_crops(method, selected, *, side, fps, checkpoint_sha256):
    """Read associated (capture mapping, row index) pairs from HaMeR or WiLoR.

    The capture utility already unmirrors left predictions. Never reflect twice.
    """
    if method not in ("hamer", "wilor"):
        raise ValueError(method)
    ids, joints, vertices = [], [], []
    for data, index in selected:
        if index < 0 or data["right"][index] != int(side == "right"):
            raise ValueError("Invalid hand detection index or side")
        ids.append(int(data["frame_id"]))
        joints.append(data["pred_keypoints_3d"][index])
        vertices.append(data["pred_vertices"][index])
    return _pack(method, [_track(side, ids, joints, vertices, track_id=side)], fps, checkpoint_sha256)


def decode_fah_video(result, *, checkpoint_sha256):
    """FAH-S returns a variable number of hands. Keep explicit track IDs and gaps."""
    if result["model"] != "fah-s":
        raise ValueError("Expected FAH-S video output")
    groups = {}
    for frame in result["frames"]:
        for hand in frame["pred"]:
            tid = hand.get("track_id")
            if tid is None or hand["is_right"] not in (0, 1):
                raise ValueError("Require explicit FAH hand associations")
            side = "right" if hand["is_right"] else "left"
            groups.setdefault((tid, side), []).append((frame["index"], hand["joints3d"], hand["verts3d"]))
    tracks = [_track(side, *zip(*rows), track_id=f"{tid}_{side}")
              for (tid, side), rows in groups.items()]
    return _pack("fah", tracks, result["fps"], checkpoint_sha256)


def decode_haptic(selected, *, side, fps, checkpoint_sha256, joint_order):
    """Use the final camera-space geometry from demo.save_as_frames.

    Supply the source-to-OpenPose index map after checking the active MANO wrapper.
    """
    ids, joints, vertices = [], [], []
    order = np.asarray(joint_order)
    if order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), np.arange(21)):
        raise ValueError("Expected a verified permutation of the 21 landmarks")
    for i, row in selected:
        ids.append(i)
        joints.append(_numeric(row["cJoints"], (1, 21, 3))[0, order])
        vertices.append(_numeric(row["cHands"], (1, 778, 3))[0])
    return _pack("haptic", [_track(side, ids, joints, vertices, track_id=side)], fps, checkpoint_sha256)


def decode_hawor(result, *, fps, checkpoint_sha256):
    """Keep the full infiller output without treating world axes as camera axes."""
    trans, root, pose, betas, valid = result
    valid = np.asarray(valid)
    if valid.ndim != 2 or valid.shape[0] != 2 or not valid.shape[1] or not np.isin(valid, (0, 1)).all():
        raise ValueError("Invalid HaWoR validity mask")
    n = valid.shape[1]
    data = [_numeric(x, (2, n, d)) for x, d in zip((trans, root, pose, betas), (3, 3, 45, 10))]
    tracks = []
    for index, side in enumerate(("left", "right")):
        shift, orient, hand, shape = [arr[index] for arr in data]
        tracks.append(MonocularTrack(
            track_id=side, frame_ids=np.arange(n), valid=valid[index].astype(bool), body_model="mano",
            poses_axis_angle=np.concatenate((orient, hand), -1).reshape(n, 16, 3),
            shape_parameters=shape, native_parameters={"world_translation": shift},
            metadata={"side": side, "space": "HaWoR SLAM", "geometry": "requires matching MANO assets"},
        ))
    if fps <= 0 or not np.isfinite(fps):
        raise ValueError("Invalid fps")
    return MonocularCaptureResult(
        source_model="hawor", source_revision=REVISIONS["hawor"], checkpoint_sha256=checkpoint_sha256,
        original_fps=fps, output_fps=fps, tracks=tuple(tracks),
        metadata={"pose_space": "native world", "temporal_context": "offline"},
    )
