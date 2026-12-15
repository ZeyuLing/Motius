"""Run an exact upstream application as an independent Motius parity reference.

Use a dedicated trusted checkout and its upstream environment. The record
identifies inputs and outputs. It does not promote a model to a native release.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

# git repository, exact revision, primary entry point, release-specific assets
SOURCES = {
    "wham": [
        "yohanshin/WHAM",
        "2b54f7797391c94876848b905ed875b154c4a295",
        "demo.py",
        [
            "checkpoints/wham_vit_bedlam_w_3dpw.pth.tar"
        ]
    ],
    "tram": [
        "yufu-wang/tram",
        "4861c112f3c148201326680a50c9199650da6088",
        "scripts/estimate_camera.py",
        [
            "data/pretrain/vimo_checkpoint.pth.tar"
        ]
    ],
    "onlinehmr": [
        "Tsukasane/Video-OnlineHMR",
        "5236d2206068027e1b73480e34903092728f84f5",
        "scripts/run_custom.py",
        [
            "results/onlinehmr/checkpoint.pth.tar"
        ]
    ],
    "duomo": [
        "facebookresearch/DuoMo",
        "cfc1cdc44368228438ff579158f19e135173fa42",
        "scripts/inference.py",
        []
    ],
    "fah": [
        "noahcao/FAH",
        "4c0902aab99edc3d2d20f0faa95b255783dd3913",
        "fah/video_demo.py",
        []
    ],
    "hawor": [
        "ThunderVVV/HaWoR",
        "66c7d4108d58a716deccd192cb7645170cdc7bd7",
        "demo.py",
        [
            "weights/hawor/checkpoints/hawor.ckpt",
            "weights/hawor/checkpoints/infiller.pt"
        ]
    ],
    "haptic": [
        "JudyYe/haptic",
        "f9362c1bdf2c1ea2bfa695be2d4e6f362371e7df",
        "demo.py",
        []
    ],
    "wilor": [
        "rolpotamias/WiLoR",
        "fcb911312a38fa8badd30d9656a167485d61b8f9",
        "demo.py",
        [
            "pretrained_models/wilor_final.ckpt"
        ]
    ],
    "hamer": [
        "geopavlakos/hamer",
        "3a01849f4148352e9260b69bf28b65d1671a4905",
        "demo.py",
        []
    ],
    "sam3d_body": [
        "facebookresearch/sam-3d-body",
        "b5c765a0d89d789985e186d396315e7590887b94",
        "demo.py",
        []
    ],
    "smplest_x": [
        "SMPLCap/SMPLest-X",
        "fdebd887a317f9004b435c57812d1a8936295360",
        "main/inference.py",
        [
            "pretrained_models/smplest_x_h/smplest_x_h.pth.tar"
        ]
    ]
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(method, source, weights):
    _, commit, entry, required = SOURCES[method]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    if git("rev-parse", "HEAD") != commit or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"Use a clean checkout at {commit}")
    if any(x.startswith(("-", "+", "U")) for x in git("submodule", "status", "--recursive").splitlines()):
        raise ValueError("Uninitialized or mismatched submodule")
    if not (source / entry).is_file():
        raise FileNotFoundError(entry)
    if not isinstance(weights, dict) or not weights or not set(required) <= set(weights):
        raise ValueError(f"Supply checkpoint SHA-256 values, including {required}")
    for name, digest in weights.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Asset keys must be relative to the source checkout")
        if sha(source / name) != digest:
            raise ValueError(f"Artifact mismatch for {name}")
    return {"source_revision": commit, "entry_sha256": sha(source / entry),
            "checkpoint_files": weights, "submodules": git("submodule", "status", "--recursive")}


def commands(method, video, frames, out, py, weights):
    entry = SOURCES[method][2]
    primary = str(next(iter(weights)))
    image_dir, output = str(frames), str(out)
    if method == "wham":
        return [[py, entry, "--video", video, "--output_pth", output, "--save_pkl"]]
    if method == "tram":
        return [[py, s, "--video", video] for s in [entry, "scripts/estimate_humans.py"]]
    if method == "onlinehmr":
        return [[py, entry, "--video", video, "--no-viz", "--calib", "false", "--depth-mask",
                 "--save_dir", output]]
    if method == "duomo":
        return [[py, "-c", "import sys; from src.inference import MotionDiffusionPipeline; "
                 "pipe=MotionDiffusionPipeline('configs/inference.yaml'); "
                 "pipe.cfg.model.include_smpl=True; pipe(sys.argv[1],render_output=False)", video]]
    if method == "fah":
        return [[py, "-m", "fah.video_demo", video, "--no-render", "--model", "fah-s",
                 "--weights", str(Path(primary).parent.parent), "--results", str(out / "fah.pkl")]]
    if method == "hawor":
        return [[py, entry, "--video_path", video, "--vis_mode", "world"]]
    if method == "haptic":
        return [[py, "-m", "demo", "-m", "expname=release/mix_all",
                 f"ckpt={primary}", f"data.video_dir={frames}", "data.video_list=null",
                 f"exp_dir={out}", f"hydra.sweep.dir={out / 'hydra'}"]]
    # The four image demos normally export rendered images or OBJ files.
    # Observe the original function return in a separate process to retain
    # metric geometry/handedness. This instrumentation precludes timing.
    cmd = [py, str(Path(__file__).resolve().with_name("capture_mocap_demo.py")), method, output, entry]
    if method in ("wilor", "hamer"):
        return [cmd + ["--img_folder", image_dir, "--out_folder", output] +
                (["--checkpoint", primary] if method == "hamer" else [])]
    if method == "sam3d_body":
        return [cmd + ["--image_folder", image_dir, "--output_folder", output,
                       "--checkpoint_path", primary]]
    if method == "smplest_x":
        return [cmd + ["--num_gpus", "1", "--ckpt_name", Path(primary).parent.name,
                       "--file_name", frames.name, "--start", "1", "--end", str(len(list(frames.glob("*.jpg"))))]]
    raise ValueError(method)


def run(args):
    root, out, video = args.source.resolve(), args.output.resolve(), args.video.resolve()
    weights = json.loads(args.weights.read_text())
    method = args.method
    meta = verify(method, root, weights)
    if method == "fah" and not next(iter(weights)).endswith("fah-s/model.pt"):
        raise ValueError("List the FAH-S model.pt first")
    if method == "smplest_x" and not next(iter(weights)).endswith("smplest_x_h/smplest_x_h.pth.tar"):
        raise ValueError("List the SMPLest-X-H checkpoint first")
    digest = sha(video)
    out.mkdir(parents=True, exist_ok=False)
    clip = out / ("clip_" + digest[:16] + video.suffix.lower())
    clip.symlink_to(video)
    frames = out / clip.stem
    meta.update(method=method, input_sha256=digest, status="preparing", timing_valid=False,
                source_repo=SOURCES[method][0], driver_sha256=sha(Path(__file__)))
    record = out / "reference.json"
    record.write_text(json.dumps(meta, indent=2))
    try:
        if method in ("duomo", "tram", "onlinehmr") and (root / "results" / clip.stem).exists():
            raise FileExistsError("Existing upstream cache for this video. Use a fresh checkout.")
        if method in ("hamer", "wilor", "sam3d_body", "smplest_x", "haptic"):
            frames.mkdir()
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(clip),
                            "-vsync", "0", "-q:v", "1", str(frames / "%06d.jpg")], check=True)
            meta["decoded_frames"] = len(list(frames.glob("*.jpg")))
            if not meta["decoded_frames"]:
                raise ValueError("No frames decoded")
        if method == "smplest_x":
            link = root / "demo/input_frames" / clip.stem
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(frames, target_is_directory=True)
        env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
        meta["commands"] = commands(method, str(clip), frames, out, sys.executable, weights)
        with (out / "upstream.log").open("w") as log:
            for cmd in meta["commands"]:
                subprocess.run(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if method in ("duomo", "tram"):
            shutil.copytree(root / "results" / clip.stem, out / "original",
                            ignore=shutil.ignore_patterns("*.jpg", "*.mp4", "*.png"))
        if method == "onlinehmr":
            for file in (root / "logs").rglob(clip.stem + "*_incremental_all.txt"):
                shutil.copy2(file, out / file.name)
        expected = {"wham": "wham_output.pkl", "duomo": "motion.pt", "fah": "fah.pkl",
                    "onlinehmr": clip.stem + ".npz", "tram": "hps_track_*.npy",
                    "hawor": "world_space_res.pth"}
        if method in expected and not any(out.rglob(expected[method])):
            raise RuntimeError("Missing original artifact " + expected[method])
        outputs = {str(p.relative_to(out)): sha(p) for p in out.rglob("*")
                   if p.is_file() and p.suffix in (".pt", ".pkl", ".pth", ".npz", ".npy", ".txt")}
        if not outputs:
            raise RuntimeError("Upstream returned without numeric artifacts")
        if method in ("hamer", "wilor", "sam3d_body", "smplest_x") and not list(out.glob("capture_*.npz")):
            raise RuntimeError("No model returns observed")
        meta.update(status="reference_only", artifacts=outputs)
    except BaseException as error:
        meta.update(status="failed", error=type(error).__name__)
        raise
    finally:
        record.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=sorted(SOURCES))
    for flag in ("source", "weights", "video", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    run(parser.parse_args())
