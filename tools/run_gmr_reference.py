"""Headless GMR SMPL-X to Unitree G1 reference. Requires the upstream environment."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


REVISION = "25f56db79ac411258b377b6d4ccba0c8ff3372ac"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def retarget(solver, frames):
    if not len(frames):
        raise ValueError("No aligned poses")
    # The viewer advances its counter before rendering, skipping the first pose.
    # Call the upstream solver directly to retain frame zero and its warm start.
    q = np.stack([np.array(solver.retarget(pose), copy=True) for pose in frames])
    if q.shape != (len(frames), 36) or not np.isfinite(q).all():
        raise ValueError("Expected a floating base and 29 G1 joints")
    if not np.allclose(np.linalg.norm(q[:, 3:7], axis=-1), 1, atol=1e-4):
        raise ValueError("Invalid root quaternion")
    return q


def run(source, motion, output):
    source = source.resolve()
    git = ["git", "-C", str(source)]
    if (subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != REVISION
            or subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=no"])):
        raise ValueError(f"Expected clean YanjieZe/GMR at {REVISION}")
    with np.load(motion, allow_pickle=False) as data:
        for name in data.files:
            if data[name].dtype.hasobject:
                raise ValueError("Use a pickle-free SMPL-X archive")
    sys.path.insert(0, str(source))
    from general_motion_retargeting import GeneralMotionRetargeting, IK_CONFIG_DICT
    from general_motion_retargeting.utils.smpl import get_smplx_data_offline_fast, load_smplx_file

    assets = source / "assets" / "body_models"
    info, body, result, height = load_smplx_file(str(motion), str(assets))
    frames, rate = get_smplx_data_offline_fast(info, body, result, tgt_fps=30)
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid aligned frame rate")
    solver = GeneralMotionRetargeting(actual_human_height=height, src_human="smplx",
                                       tgt_robot="unitree_g1")
    qpos = retarget(solver, frames)
    output.mkdir(exist_ok=False, parents=True)
    path = output / "unitree_g1.npz"
    np.savez(path, qpos=qpos, fps=float(rate), frame_ids=np.arange(len(qpos)))
    records = dict(status="reference_only", source_revision=REVISION, input_sha256=sha(motion),
                   solver_config_sha256=sha(Path(IK_CONFIG_DICT["smplx"]["unitree_g1"])),
                   output_sha256=sha(path), body_assets={str(p.relative_to(assets)): sha(p)
                       for p in assets.rglob("*") if p.suffix in (".pkl", ".npz")},
                   quaternion="wxyz", frames=len(qpos), fps=float(rate), includes_frame_zero=True,
                   context="offline", timing_valid=False)
    (output / "reference.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "motion", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    run(**vars(parser.parse_args()))
