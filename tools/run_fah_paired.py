"""FAH-S paired crops using the pinned official application and Motius mesh initializer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np
import torch

from motius.models.fah import FahMeshInitializer
from motius.models.fah.mesh_initializer import FITTER_SHA256

SOURCE = "4c0902aab99edc3d2d20f0faa95b255783dd3913"
ARCHIVE = "b08c45d7d3b26835e503280d2ec216a926962417f2f64136e9183b8590796f49"
RELEASE = {
    "fah-s/model.pt": "f469c80356391c2993c58b4421ef3ee81c36549af932cffed1824a038147484c",
    "fah-s/config.json": "89a3887ea903f25bf8a47dc831df880f85fdd5978f353ab009729b8f7b3fab21",
    "shared/mesh_fitter.pt": FITTER_SHA256,
    "inputs/sam3d/model_config.yaml": "1012fc3f39cb5e90e3f8fbadf7bded31604bfafdce0321d17a7c1a2d3f08b88d",
    "inputs/sam3d/assets/mhr_model.pt": "352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def predictor(root):
    import bench.methods.fah as upstream
    from fah.api import method_args
    from fah.fast_mano import MeshStage

    # The upstream constructor otherwise loads an unused detector.
    original = upstream.build_hand_detector
    upstream.build_hand_detector = lambda *a, **kw: None
    try:
        options = method_args(model="fah-s", mode="image", weights=str(root),
                              sam3d=str(root / "inputs/sam3d"), device="cpu",
                              mesh="mano", tips=False, verify=False)
        options.update(dtype="float32", fast_batch=False, gpu_frame=False,
                       cuda_graph=False, tf32=False)
        method = upstream.FAHMethod(**options)
    finally:
        upstream.build_hand_detector = original
    method._stage = MeshStage(
        device="cpu", iters=method.mesh_fit, wv=method.mesh_fit_wv,
        stride=method.mesh_fit_stride, jac=method.mesh_fit_jac,
        centre=method.mesh_fit_centre, fd_eps=method.mesh_fit_fd_eps,
    )
    method._stage.lmf = FahMeshInitializer.from_checkpoint(root / "shared/mesh_fitter.pt")
    method._stage.sub = torch.arange(0, 778, 4)
    return method


def decode(method, image, center, side, right, K):
    from fah.fast_mano import rodrigues

    # The official square crop expands its input by padding / 0.75.
    half = side * .5 / (method.est.bbox_padding * 4 / 3)
    # Round the box once, after the scalar arithmetic used in the paired protocol.
    x, y = center
    box = np.asarray([x - half, y - half, x + half, y + half], np.float32)

    hands = method.est.process_image(
        np.ascontiguousarray(image[..., ::-1]), boxes=box[None], is_right=np.array([right]),
        scores=np.ones(1, np.float32), cam_int=K,
    )
    if len(hands) != 1 or bool(hands[0]["is_right"]) != right:
        raise RuntimeError("Missing or mismatched hand")
    method._fit_now(hands, False, {}, False)
    state = method._stage.graphs[1][0]["fs"]
    pose = state["out_x"]
    local = rodrigues(pose[:, :45].reshape(-1, 15, 3))
    matrices = torch.cat((state["out_R"][:, None], local), 1)
    return matrices[0].detach().numpy().copy(), pose[0, 45:55].detach().numpy().copy()


def read_track(path):
    with np.load(path, allow_pickle=False) as data:
        images, center, side, right, K, ids = (
            data[key] for key in ("rgb", "center", "side", "right", "intrinsics", "ids"))
    n = len(images)
    if not n or images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB frames [T,H,W,3]")
    if center.shape != (n, 2) or side.shape != (n,) or K.shape != (n, 3, 3):
        raise ValueError("Invalid crop or camera dimensions")
    if ids.shape != (n,) or len(np.unique(ids)) != n or right.shape or right.dtype != np.bool_:
        raise ValueError("Supply unique frame IDs and one explicit boolean hand side")

    if not all(np.isfinite(x).all() for x in (center, side, K)):
        raise ValueError("Non-finite crop or camera parameters")
    if np.any(side <= 0) or np.any(K[:, 0, 0] <= 0) or np.any(K[:, 1, 1] <= 0):
        raise ValueError("Crop and focal length must be positive")
    return images, center, side, bool(right), K, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "assets", "track", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    images, centers, sides, right, cameras, ids = read_track(args.track)
    if digest(args.archive) != ARCHIVE:
        raise ValueError("Expected the pinned FAH source archive")
    for name, expected in RELEASE.items():
        if digest(args.assets / name) != expected:
            raise ValueError(f"FAH asset mismatch: {name}")
    mano_dir = args.assets.resolve() / "inputs/mano"
    os.environ["MANO_DIR"] = str(mano_dir)
    mano = {hand: digest(mano_dir / f"MANO_{hand}.pkl") for hand in ("RIGHT", "LEFT")}
    with tempfile.TemporaryDirectory() as temp:
        with zipfile.ZipFile(args.archive) as archive:
            archive.extractall(temp)
        sys.path.insert(0, str(Path(temp) / ("FAH-" + SOURCE)))
        method = predictor(args.assets.resolve())

        poses, shapes = zip(*(decode(method, im, c, s, right, K.astype(np.float32))
                              for im, c, s, K in zip(images, centers, sides, cameras)))
    if not np.isfinite(poses).all() or not np.isfinite(shapes).all():
        raise ValueError("Non-finite MANO prediction")
    provenance = dict(input_sha256=digest(args.track), code_sha256=digest(Path(__file__)),
                      source=SOURCE, archive=ARCHIVE, release=RELEASE, mano=mano,
                      device="cpu", representation="canonical right MANO matrices")
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, ids=ids, right=right, fah=np.stack(poses),
                            betas=np.stack(shapes), source=json.dumps(provenance))


if __name__ == "__main__":
    main()
