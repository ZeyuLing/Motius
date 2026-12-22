"""Compile a scene or apply a reference edit. Keep protected tracks out of the free controls."""

import argparse
import json
from pathlib import Path

import numpy as np

from channels import render
from edit_motion import (
    apply_channels,
    compatible,
    compose,
    decode,
    evaluate_edit,
    load_source,
)
from plan import plan
from scene import P


def run(spec, offsets=None, source=None):
    if "channels" in spec:
        if (
            spec.keys() != {"frames", "fps", "channels"}
            or spec["fps"] != 30
            or offsets is None
        ):
            raise ValueError(
                "Channel programs require frames, fps=30, channels and offsets"
            )
        n = spec["frames"]
        b = np.loadtxt(offsets)
        result = render(spec["channels"], n, b)
        names = [x["id"] for x in spec["channels"]["frames"]]
        obj = result["transforms"]
        motion = {
            key: result[key]
            for key in ("root", "xyz", "local_rot", "feet", "drop", "lean")
        }
        motion.update(
            times=np.arange(n) / 30,
            parents=P,
            offsets=b,
            object_names=np.asarray(names, dtype=str),
            object_positions=np.stack([obj[k][0] for k in names], 1)
            if names
            else np.empty((n, 0, 3)),
            object_rotations=np.stack([obj[k][1] for k in names], 1)
            if names
            else np.empty((n, 0, 3, 3)),
        )
        return (
            spec,
            motion,
            {
                "keys": result["keys"],
                "budget": result["budget"],
                "pin_errors_mm": [err * 1000 for err in result["errors"]],
            },
        )
    if "source" in spec:
        if source is None or source.stem != spec["source"]:
            raise ValueError("Provide the named source motion")
        if "links" in spec or "objects" in spec:
            raise ValueError(
                "Simultaneous Vicon73 walk and Body24 interaction is unsupported"
            )
        d = load_source(source)
        motion = compose(spec, d)
        metrics = evaluate_edit(spec, motion, d)
        if not compatible(metrics):
            raise ValueError(
                "Incompatible straight walk. Check pelvis and leg rotation. "
                + str(metrics)
            )
        motion.update(xyz=decode(motion, d)[0], parents=d["p"], offsets=d["b"])
        return spec, motion, metrics
    if offsets is None:
        raise ValueError("Body24 requires rig offsets")
    b = np.loadtxt(offsets)
    if b.shape != (24, 3):
        raise ValueError("Expected Body24")
    q, choice, motion, scores = plan(spec, b)
    t = np.arange(q["frames"]) / q["fps"]
    motion.update(times=t, parents=P, offsets=b)
    # A source-free rig may optionally declare named, normalized expression controls.
    # No automatic neutral face is silently inserted if the stream is absent.
    if "face_curves" in q:
        names = list(q["face_curves"])
        if not names:
            raise ValueError("Expected one or more named expression channels")
        values = np.zeros((len(t), len(names)))
        for i, name in enumerate(names):
            values = apply_channels(
                values, t, {"channel": i, "keys": q["face_curves"][name]}
            )
        motion.update(face=values, face_names=np.asarray(names))
    return q, motion, dict(choice=choice, **scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("spec", type=Path)
    parser.add_argument(
        "--offsets", type=Path, default=Path(__file__).with_name("offsets.txt")
    )
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.suffix != ".npz":
        parser.error("Expected an .npz output")
    q, m, s = run(json.loads(args.spec.read_text()), args.offsets, args.source)
    print(json.dumps(s, indent=2))
    np.savez_compressed(args.out, **m, resolved_json=json.dumps(q))
