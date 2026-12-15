"""Compare Motius world/camera decoding to the pinned release on EMDB-2."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter
import smplx
import torch

from motius.motion.representation.video_hmr import decode_onlinehmr_emdb2


def reference(checkout):
    """Execute only the original prediction block, without reading the GT annotations."""
    for relative, expected in {
        "lib/vis/traj.py": "e4c3439252f6584ce1fb74503b9a56967e5ddd5fb7dcebb4242a72b1b75881c3",
        "lib/utils/rotation_conversions.py": "c9b8005053187c8d3967f930a572857435429d54a17348a90fca5c06a9028361",
        "scripts/emdb/run_eval_mast3r_slam.py": "ce0daad54614b94d6564e382b2e1453e511624d5bb7e362fbaa7cc844b676faf"
    }.items():
        if hashlib.sha256((checkout / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected OnlineHMR source file {relative}")
    scope = dict(torch=torch, np=np, gaussian_filter=gaussian_filter)
    for path, fn in (("lib/vis/traj.py", "traj_filter"),
                     ("lib/utils/rotation_conversions.py", "quaternion_to_matrix")):
        text = (checkout / path).read_text()
        node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == fn)
        exec(ast.get_source_segment(text, node), scope)
    code = (checkout / "scripts/emdb/run_eval_mast3r_slam.py").read_text()
    block = code[code.index("    pred_res ="):code.index("    valid = valid[1:]")]
    # Preserve all original expressions and the original averaging/filtering order.
    exec("def upstream(args, seq, smpls):\n" + block +
         "\n    return pred_vert, pred_j3d, pred_vert_w, pred_j3d_w", scope)
    return scope["upstream"]


@torch.inference_mode()
def compare(args):
    oracle = reference(args.source)
    model = smplx.SMPL(str(args.smpl), create_body_pose=False, create_global_orient=False,
                       create_transl=False, create_betas=False).eval()

    def neutral(default_smpl, **kwargs):
        assert default_smpl
        return model(**kwargs)

    # The official evaluator prepends './' to camera_rootdir.
    options = SimpleNamespace(human_rootdir=args.predictions / "human",
                              camera_rootdir=args.predictions / "camera")
    if args.predictions.is_absolute():
        raise ValueError("Use a relative predictions directory")
    humans = sorted(options.human_rootdir.glob("*.npz"))
    if len(humans) != args.expected:
        raise ValueError(f"Expected {args.expected} predictions, found {len(humans)}")
    for human in humans:
        camera = options.camera_rootdir / (human.stem + "_images_incremental_all.txt")
        got = decode_onlinehmr_emdb2(human, camera, model, checkpoint_sha256=args.checkpoint_sha256)
        track = got.tracks[0]
        values = track.vertices_camera, track.joints_camera, track.vertices_world, track.joints_world
        result = oracle(options, human.stem, {"neutral": neutral})
        delta = [float((a - torch.from_numpy(b)).abs().max()) for a, b in zip(result, values)]
        print(json.dumps(dict(sequence=human.stem, frames=track.num_frames, max_abs_m=delta,
                              metadata=got.metadata)), flush=True)
        if not all(np.isfinite(delta)) or max(delta) > 1e-5:
            raise RuntimeError("Official replay mismatch")
        del got, track, values, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "smpl", "predictions"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--expected", type=int, default=25)
    compare(p.parse_args())
