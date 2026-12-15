"""Retain numeric outputs of image-only reference demos without modifying their models."""
import itertools
from pathlib import Path
import runpy
import sys

import numpy as np

TARGETS = {
    "hamer": ("hamer/models/hamer.py", "forward_step"),
    "wilor": ("wilor/models/wilor.py", "forward_step"),
    "sam3d_body": ("sam_3d_body/sam_3d_body_estimator.py", "process_one_image"),
    "smplest_x": ("models/SMPLest_X.py", "forward"),
}


def array(x):
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    a = np.asarray(x)
    if a.dtype.kind not in "ifub" or not np.isfinite(a).all():
        raise ValueError("Expected finite numeric predictions")
    return a


def hand_data(output, batch):
    side = array(batch["right"]).reshape(-1)
    if not np.isin(side, [0, 1]).all():
        raise ValueError("Unknown hand side")
    data = {"right": side, "box_center": array(batch["box_center"]),
            "box_size": array(batch["box_size"]), "pred_cam": array(output["pred_cam"])}
    for key, count in (("pred_keypoints_3d", 21), ("pred_vertices", 778)):
        xyz = array(output[key]).copy()
        if xyz.shape != (len(side), count, 3):
            raise ValueError(f"Unexpected {key} shape {xyz.shape}")
        xyz[..., 0] *= np.where(side, 1, -1)[:, None]
        data[key] = xyz
    # These parameters retain the original right-hand crop convention.
    for key, value in output["pred_mano_params"].items():
        data["mano_crop_" + key] = array(value)
    return data


def observer(method, output_dir, entry):
    target, function = TARGETS[method]
    target = Path(target).resolve()
    counter = itertools.count()

    def observe(frame, event, output):
        if event != "return" or output is None or frame.f_code.co_name != function:
            return
        if Path(frame.f_code.co_filename).resolve() != target:
            return
        caller = frame.f_back
        while caller and Path(caller.f_code.co_filename).resolve() != entry:
            caller = caller.f_back
        if caller is None:
            return
        values = caller.f_locals
        image = values["image_path" if method == "sam3d_body" else "img_path"]
        frame_id = int(Path(image).stem) - 1
        if frame_id < 0:
            raise ValueError("Expected one-based input image sequence")
        if method in ("hamer", "wilor"):
            records = [hand_data(output, frame.f_locals["batch"])]
        elif method == "sam3d_body":
            records = [{k: array(person[k]) for k in
                        ("pred_vertices", "pred_keypoints_3d", "pred_cam_t",
                         "body_pose_params", "hand_pose_params")} for person in output]
        else:
            records = [{k: array(output[k]) for k in
                        ("smplx_mesh_cam", "smplx_root_pose", "smplx_body_pose",
                         "smplx_lhand_pose", "smplx_rhand_pose", "smplx_shape", "cam_trans")}]
        for record in records:
            path = output_dir / f"capture_{frame_id:07d}_{next(counter):07d}.npz"
            np.savez(path, frame_id=frame_id, **record)

    return observe


if __name__ == "__main__":
    method, folder, script, *args = sys.argv[1:]
    entry = Path(script).resolve()
    sys.argv = [script, *args]
    sys.path[0] = str(entry.parent)
    sys.setprofile(observer(method, Path(folder), entry))
    try:
        runpy.run_path(str(entry), run_name="__main__")
    finally:
        sys.setprofile(None)
