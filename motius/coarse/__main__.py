"""Convert, author, edit, or refine a 30 Hz skeletal program."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .api import load_program, read_motion, refine
from .edit import retime
from .interaction import scene


def write_program(p, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(
            p.to_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"frames={p.frames} knots={p.key_count} fields={p.values.shape[1]} bindings={len(p.bindings)}"
    )


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    a = actions.add_parser("invert", help="Motion NPZ to sparse, editable tracks")
    a.add_argument("source", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--detail", action="store_true")
    table = a.add_mutually_exclusive_group()
    table.add_argument(
        "--reach-rows",
        action="store_true",
        help="Normalized pose keys with error checks. Add --detail for bend directions.",
    )
    table.add_argument(
        "--rows",
        action="store_true",
        help="Write whole poses with bounded per-frame replay error",
    )
    a.add_argument(
        "--position",
        type=float,
        help="World distance bound in metres for either row format (default .018)",
    )
    a.add_argument(
        "--angle",
        type=float,
        help="Per-channel angular bound in degrees for either row format (default 4)",
    )
    a.add_argument("--stride", type=int, default=5)
    a.add_argument("--tolerance", type=float, default=0.026)
    a.add_argument("--events", nargs="*", type=int, default=[])
    a = actions.add_parser(
        "author", help="Use a local text encoder and a trained program author"
    )
    a.add_argument("text")
    a.add_argument("output", type=Path)
    a.add_argument("--encoder", required=True)
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--device", default="cpu")
    a.add_argument("--steps", type=int, default=24)
    a.add_argument("--guidance", type=float, default=2.0)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--frames", type=int)
    a.add_argument(
        "--settle", action="store_true", help="Stabilize free, low-speed ankle tracks"
    )
    a = actions.add_parser(
        "compile",
        help="Compile track JSON, attach props and optionally change the clock",
    )
    a.add_argument(
        "--palm-support",
        choices=["plant", "slide"],
        help="Use near-floor hand relations as palm sockets on a flat floor",
    )
    a.add_argument(
        "--repair-array",
        action="store_true",
        help="Allow a single unambiguous missing ] and report its offset",
    )
    a.add_argument("source", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument(
        "--objects",
        type=Path,
        help="JSON list of rigid prop tracks with grip intervals",
    )
    a.add_argument("--frames", type=int)
    a.add_argument("--rig", type=Path, help="Target Rig JSON for reach-v1 programs")
    a.add_argument(
        "--settle", action="store_true", help="Stabilize free, low-speed ankle tracks"
    )
    a.add_argument(
        "--alignment",
        type=Path,
        help="Monotone internal [source, destination] frame pairs",
    )
    a = actions.add_parser("refine", help="Write Vicon73 motion NPZ or BVH")
    a.add_argument("source", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--checkpoint", required=True)
    a.add_argument(
        "--hand-head", type=Path, help="Optional matching local finger readout"
    )
    a.add_argument("--device", default="cpu")
    a.add_argument("--steps", type=int, default=8)
    a.add_argument(
        "--mode", choices=["joint", "history", "cached", "buffered"], default="joint"
    )
    a.add_argument("--window", type=int, default=128)
    a.add_argument("--overlap", type=int, default=48)
    a.add_argument(
        "--noise-memory",
        choices=["recent", "archive", "aligned"],
        default="recent",
        help="Select the noise coupling rule when recurrence is enabled",
    )
    a.add_argument(
        "--recurrence",
        type=float,
        default=0.0,
        help="Couple distant matching motion phrases (0 to 1)",
    )
    a.add_argument("--seed", type=int, default=42)
    a.add_argument(
        "--authored",
        action="store_true",
        help="Prepare independently authored trajectories",
    )
    a.add_argument(
        "--hip-drop",
        type=float,
        default=0.0,
        help="Legacy pelvis-handle offset in metres",
    )
    a.add_argument(
        "--literal-wrists",
        action="store_true",
        help="Retain the world wrist path across the legacy hip conversion",
    )
    reach_mode = a.add_mutually_exclusive_group()
    reach_mode.add_argument(
        "--reach-all",
        dest="reach",
        action="store_const",
        const="all",
        default=False,
        help="Check free wrists and ankle swings across time on core-only tracks",
    )
    reach_mode.add_argument(
        "--reach",
        action="store_true",
        help="Correct residual free wrist errors on core-only tracks",
    )
    a.add_argument(
        "--turn-prior",
        type=Path,
        help="Fitted angular amplitude prior for unbound leaf joints",
    )
    a.add_argument(
        "--stance",
        type=Path,
        help="Apply a fitted stance map to authored tracks before sampling",
    )
    a.add_argument("--fingers", type=Path, help="Local named quaternion key tracks")
    a.add_argument(
        "--objects",
        type=Path,
        help="JSON list of rigid prop tracks with grip intervals",
    )
    a.add_argument("--no-floor", action="store_true")
    a.add_argument("--no-support", action="store_true")
    a.add_argument(
        "--allow-residual",
        action="store_true",
        help="Permit an infeasible contact and report the error",
    )
    a.add_argument("--metrics", type=Path)
    a.add_argument("--bvh", type=Path, help="Also export a BVH")
    opt = parser.parse_args()
    if opt.action == "invert":
        if opt.rows or opt.reach_rows:
            data = read_motion(
                opt.source,
                as_rows=opt.rows,
                as_reach=opt.reach_rows,
                detail=opt.detail,
                events=opt.events,
                position=0.018 if opt.position is None else opt.position,
                angle=4.0 if opt.angle is None else opt.angle,
            )
            opt.output.parent.mkdir(exist_ok=True, parents=True)
            opt.output.write_text(
                json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            print(f"poses={len(data['rows'])}")
            return
        if opt.position is not None or opt.angle is not None:
            parser.error("--position and --angle require --rows or --reach-rows")
        p = read_motion(
            opt.source,
            stride=opt.stride,
            tolerance=opt.tolerance,
            detail=opt.detail,
            events=opt.events,
        )
    elif opt.action == "author":
        from .author import Author
        from .language import Encoder

        encoder = Encoder(opt.encoder, opt.device)
        writer = Author.load(opt.checkpoint, opt.device)
        p = writer.program(
            opt.text,
            encoder,
            seed=opt.seed,
            steps=opt.steps,
            guidance=opt.guidance,
            frames=opt.frames,
        )
    else:
        target = None
        if opt.action == "refine":
            from .sample import Sampler

            load_opts = {"hand_head": opt.hand_head} if opt.hand_head else {}
            sampler = Sampler.load(opt.checkpoint, opt.device, **load_opts)
            target = sampler.rig
        elif opt.rig:
            from .kinematics import Rig

            target = Rig(**json.loads(opt.rig.read_text()))
        p = load_program(
            opt.source,
            rig=target,
            repair=getattr(opt, "repair_array", False),
            palms=getattr(opt, "palm_support", None),
        )
        if opt.objects:
            p = scene(p, json.loads(opt.objects.read_text()))
        if opt.action == "refine":
            from .stance import StanceMap
            from .turns import TurnPrior

            fingers = json.loads(opt.fingers.read_text()) if opt.fingers else None
            stance = StanceMap.load(opt.stance) if opt.stance else None

            prior = TurnPrior.load(opt.turn_prior) if opt.turn_prior else None
            anim = refine(
                sampler,
                p,
                authored=opt.authored,
                hip_drop=opt.hip_drop,
                literal=opt.literal_wrists,
                fingers=fingers,
                reach=opt.reach,
                turn_prior=prior,
                stance=stance,
                seed=opt.seed,
                mode=opt.mode,
                steps=opt.steps,
                window=opt.window,
                overlap=opt.overlap,
                recurrence=opt.recurrence,
                noise_memory=opt.noise_memory,
                strict=not opt.allow_residual,
                floor=not opt.no_floor,
                support=not opt.no_support,
            )
            anim.save(opt.output)
            if opt.bvh:
                anim.save(opt.bvh)
            stats = anim.metrics()
            if opt.metrics:
                opt.metrics.parent.mkdir(exist_ok=True, parents=True)
                opt.metrics.write_text(
                    json.dumps(stats, indent=2, allow_nan=False) + "\n"
                )
            print(json.dumps(stats["final"], allow_nan=False))
            return
        if opt.alignment and opt.frames is None:
            parser.error("--alignment requires --frames")
        if opt.frames is not None:
            p, _ = retime(
                p,
                opt.frames,
                json.loads(opt.alignment.read_text()) if opt.alignment else None,
            )
    if getattr(opt, "settle", False):
        from .support import settle

        p = settle(p)
    write_program(p, opt.output)


if __name__ == "__main__":
    cli()
