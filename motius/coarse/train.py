"""Train a temporal conditional flow. Also supports torchrun and single-rank CUDA graphs."""

from __future__ import annotations

import argparse
import copy
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .bank import FrameBank, validate
from .checkpoint import Checkpoints
from .engine import optimize
from .flow import Config, MotionFlow, standardize
from .kinematics import TIPS, Rig
from .objective import Positions, losses, masked, training_inputs
from .pack import atomic, encode, file_hash
from .sample import solve
from .space import change_state, moving
from .weak import DraftBank, consistency


@torch.no_grad()
def report(net, bank, stats, fk, length, seed=16):
    cuda = stats["cm"].is_cuda
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
        torch.manual_seed(seed)
        c, gt, valid, _, _ = bank.sample(96 if cuda else 4, length, views=False)
        c[..., 41:] = 0
        c, frame = moving(c, net.cfg.moving_frames)
        pred = solve(
            net,
            standardize(c, stats),
            valid,
            torch.randn_like(gt),
            steps=6,
            window=length,
            overlap=length // 4,
        )
        pred = change_state(pred * stats["std"] + stats["mean"], frame, inverse=True)
        diff = fk(pred) - fk(gt)
        mm = diff.norm(dim=-1) * 1000
        a = masked(mm.mean(-1), valid)
        b = masked(mm[..., TIPS].mean(-1), valid)
        c = masked(diff.diff(dim=1).norm(dim=-1).mean(-1) * 1000, valid[:, 1:])
        return dict(
            zip(("body_mm", "tip_mm", "velocity_mm"), torch.stack([a, b, c]).tolist())
        )


def train(opts):
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    primary = rank == 0
    gpu = opts.device == "cuda"
    if gpu:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        torch.set_float32_matmul_precision("high")
    if world > 1:
        if opts.graph:
            raise ValueError("Single-device graph capture only")
        dist.init_process_group(backend="nccl" if gpu else "gloo")
    ensemble_batch = getattr(opts, "ensemble", 0)
    score_weight = getattr(opts, "proper", 0.0)
    repulsion = getattr(opts, "repulsion", 1.0)
    if (
        not np.isfinite(score_weight)
        or score_weight < 0
        or bool(ensemble_batch) != bool(score_weight)
        or not 0 <= repulsion <= 1
        or (repulsion != 1 and not ensemble_batch)
        or not 0 <= ensemble_batch <= opts.batch - opts.stream_batch
        or (ensemble_batch and (opts.draft_only or opts.frames < 2))
    ):
        raise ValueError(
            "Set positive --proper and --ensemble within the non-streaming paired batch"
        )
    precise = getattr(opts, "precise", False)
    tether = getattr(opts, "tether", 0.0)
    if (
        (precise and not ensemble_batch)
        or (tether and not precise)
        or not np.isfinite(tether)
        or tether < 0
    ):
        raise ValueError(
            "Use --precise with an ensemble and a finite nonnegative --tether"
        )
    if opts.frames % opts.patch:
        raise ValueError("Window must be a multiple of the patch size")
    torch.manual_seed(opts.seed)
    device = torch.device(opts.device)
    out = Path(opts.out)
    out.mkdir(parents=True, exist_ok=True)
    if primary and (out / "train.jsonl").exists() and not opts.resume:
        raise FileExistsError(
            "Use a new output directory or request an explicit resume"
        )
    manifest = validate(opts.index, opts.local_root, checksum=False)
    if opts.drafts and (opts.draft_batch <= 0 or opts.frames < 3):
        raise ValueError(
            "Draft updates require a positive batch and at least three frames"
        )
    if opts.drafts and not (opts.init or opts.resume):
        raise ValueError("Unpaired training requires a paired reference model")
    if opts.draft_only:
        if not opts.drafts or not np.isfinite(opts.weak) or opts.weak <= 0:
            raise ValueError(
                "Draft-only updates require drafts and a positive weak weight"
            )
        if opts.policy or opts.mixture or opts.alignment:
            raise ValueError(
                "Paired sampling or alignment is unavailable in draft-only mode"
            )
    exposed = getattr(opts, "expose", 0)
    if not 0 <= exposed <= opts.batch - opts.stream_batch or (
        exposed and (not opts.roll_steps or opts.draft_only)
    ):
        raise ValueError("Paired replay requires non-streaming crops and rollout steps")
    if opts.roll_steps < 0 or not 0 <= opts.stream_batch <= opts.batch:
        raise ValueError("Invalid rollout schedule")
    if opts.stream_batch:
        if opts.draft_only or not opts.roll_steps or not (opts.init or opts.resume):
            raise ValueError(
                "Streaming replay requires a pretrained paired flow and rollout steps"
            )
        if (
            not 2 <= opts.stream_overlap < opts.frames
            or opts.stream_overlap % opts.patch
        ):
            raise ValueError("Expected a patch-aligned partial overlap")
    if opts.roll_steps and not (opts.drafts or opts.stream_batch or exposed):
        raise ValueError("Rollout steps require streaming crops or draft inputs")
    rig = Rig(**manifest["rig"])
    bank = None
    if (
        opts.coherence < 0
        or not np.isfinite(opts.coherence)
        or (opts.coherence and (not opts.drafts or opts.draft_only or opts.frames < 4))
    ):
        raise ValueError(
            "Coherence requires paired and draft inputs and at least four frames"
        )
    if not opts.draft_only or opts.angular:
        bank = FrameBank(
            manifest,
            device,
            rank=rank,
            world=world,
            policy=opts.policy,
            mixture=opts.mixture,
            balance=opts.balance,
        )
    if (opts.secondary_drafts or opts.alignment) and not opts.drafts:
        raise ValueError("Secondary drafts and alignment require a primary set")
    drafts = (
        DraftBank(opts.drafts, device, opts.secondary_drafts, opts.secondary_fraction)
        if opts.drafts
        else None
    )
    coupling = getattr(opts, "couple_upper", None)
    pairs = None
    overlap_weight = getattr(opts, "couple_time", None)
    if overlap_weight is not None:
        from .windows import WindowPairs

        if (
            coupling is not None
            or getattr(opts, "articulation", 0.0)
            or opts.alignment
            or opts.draft_batch % 2
            or not np.isfinite(overlap_weight)
            or overlap_weight < 0
        ):
            raise ValueError(
                "Use even uncoupled drafts and a nonnegative overlap weight"
            )
        pairs = WindowPairs(drafts, opts.frames, opts.stream_overlap)
        coupling = overlap_weight
    elif coupling is not None:
        from .couple import UpperPairs

        if (
            not np.isfinite(coupling)
            or coupling < 0
            or opts.alignment
            or opts.draft_batch % 2
        ):
            raise ValueError(
                "Coupled upper-body loss requires two half batches and a finite nonnegative weight"
            )
        pairs = UpperPairs(drafts)
    strength = getattr(opts, "articulation", 0.0)
    shuffle = getattr(opts, "shuffle_references", False)
    activity = None
    if strength or shuffle:
        from .articulation import References

        if (
            not np.isfinite(strength)
            or strength <= 0
            or opts.draft_only
            or drafts is None
            or opts.alignment
            or opts.frames < 14
        ):
            raise ValueError(
                "Articulation requires measured and unaligned draft data, 14 frames, and a positive weight"
            )
        activity = References(bank, drafts, shuffle=shuffle)
    if opts.ground < 0 or not np.isfinite(opts.ground):
        raise ValueError("Invalid ground loss weight")
    if opts.ground and (
        drafts is None
        or drafts.ground is None
        or (drafts.other is not None and drafts.other.ground is None)
    ):
        raise ValueError(
            "The ground objective requires ground targets in every draft bank"
        )
    inputs_sha = {
        k: file_hash(p)
        for k, p in (
            ("policy", opts.policy),
            ("drafts", opts.drafts),
            ("secondary", opts.secondary_drafts),
            ("alignment", opts.alignment),
        )
        if p
    }
    if pairs is not None:
        inputs_sha["couple_time" if overlap_weight is not None else "couple_upper"] = (
            coupling
        )
    if activity is not None:
        inputs_sha["articulation"] = [strength, shuffle]
    if opts.ground:
        inputs_sha["ground"] = opts.ground
    if opts.coherence:
        inputs_sha["coherence"] = opts.coherence
    if ensemble_batch:
        inputs_sha["ensemble"] = [ensemble_batch, score_weight, repulsion, 3]
        if precise:
            inputs_sha["precise"] = [1, tether]
    if opts.draft_only:
        # The reference supplies the rig and input statistics. No pair
        # contributes a gradient, even if the angular envelope is calibrated.
        inputs_sha["mode"] = "draft-only-v1"
    if exposed:
        inputs_sha["body_replay"] = exposed
    if opts.roll_steps:
        inputs_sha["replay"] = [opts.roll_steps, opts.stream_batch, opts.stream_overlap]
    val = FrameBank(manifest, device, split="valid") if primary else None
    if (
        opts.angular < 0
        or not np.isfinite(opts.angular)
        or (opts.angular and drafts is None)
    ):
        raise ValueError("The angular prior needs drafts and a nonnegative weight")
    stats = None if opts.draft_only else bank.moments(opts.moving_frames)
    cfg = Config(
        width=opts.width,
        depth=opts.depth,
        patch=opts.patch,
        head=opts.head,
        moving_frames=opts.moving_frames,
    )
    net = MotionFlow(cfg).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    fk = Positions(rig.body).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=opts.lr, betas=(0.9, 0.95), weight_decay=0.02, fused=gpu
    )
    index_sha = file_hash(opts.index)
    alignment = None
    if opts.alignment:
        from .transfer import Phases

        alignment = Phases(
            opts.alignment, bank, drafts, index_sha, inputs_sha["drafts"]
        )
    envelope = None
    if opts.angular:
        from .angular import Envelope

        envelope = Envelope(fk.parents).fit(bank, quantile=opts.angular_quantile)
        if primary:
            atomic(
                out / "envelope.json",
                encode(
                    {
                        "index": index_sha,
                        "seed": 915,
                        "quantile": opts.angular_quantile,
                        "table": envelope.table.cpu().tolist(),
                    }
                ),
            )
    if opts.draft_only:
        bank = None
    count = sum(p.numel() for p in net.parameters())
    torch.manual_seed(opts.seed + rank)
    start = 0
    if opts.resume or opts.init:
        weights = torch.load(
            opts.resume or opts.init, map_location=device, weights_only=True
        )
        if Config(**weights["config"]) != cfg:
            raise ValueError("Checkpoint configuration differs")
        if opts.draft_only and weights["rig"] != rig.as_dict():
            raise ValueError("Draft-only reference and motion index use different rigs")
        ema.load_state_dict(weights["ema"])
        net.load_state_dict(weights["model"] if opts.resume else weights["ema"])
        stats = weights["stats"]
        if opts.resume:
            if (
                weights["index_sha"] != index_sha
                or weights.get("inputs_sha", {}) != inputs_sha
            ):
                raise ValueError("Changing training data during resume")
            opt.load_state_dict(weights["optimizer"])
            start = weights["step"]

            def restore(key):
                state = weights[key].cpu()
                if state.ndim == 1:
                    if world != 1:
                        raise ValueError("Expected a distributed resumption checkpoint")
                    return state
                if len(state) != world:
                    raise ValueError("Changing world size requires --init")
                return state[rank]

            torch.set_rng_state(restore("rng"))
            if gpu:
                torch.cuda.set_rng_state(restore("cuda_rng"))
    coherence = None
    if opts.coherence:
        from .coherence import Coherence

        coherence = Coherence(fk)
        if opts.resume:
            coherence.restore(weights.get("coherence_table"))
        else:
            coherence.fit(bank)
        if primary:
            atomic(
                out / "coherence.json",
                encode(
                    {
                        "index": index_sha,
                        "seed": 2085,
                        "table": coherence.table.cpu().tolist(),
                    }
                ),
            )
    teacher = copy.deepcopy(ema) if drafts is not None else None
    if opts.resume and teacher is not None:
        teacher.load_state_dict(weights["teacher"])
    if opts.resume or opts.init:
        del weights
    if primary:
        spec = dict(
            **vars(opts),
            params=count,
            world=world,
            index_sha=index_sha,
            inputs_sha=inputs_sha,
            input=manifest["summary"],
            code=os.environ.get("CODE_SHA", "local"),
        )
        print(
            "training",
            count,
            "parameters",
            "cfg",
            asdict(cfg),
            "index",
            index_sha,
            flush=True,
        )
        atomic(out / "run.json", encode(spec))
    model = (
        DistributedDataParallel(
            net,
            device_ids=[device.index or torch.cuda.current_device()] if gpu else None,
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
        )
        if world > 1
        else net
    )

    def paired_loss():
        controls = None
        history = None
        if opts.stream_batch:
            from .replay import streaming_inputs

            if precise:
                inputs, history, controls = streaming_inputs(
                    net, bank, stats, opts, return_controls=True
                )
            else:
                inputs, history = streaming_inputs(net, bank, stats, opts)
        else:
            batch = bank.sample(opts.batch, opts.frames, views=not opts.one_view)
            if precise:
                controls = batch[0]
            inputs = training_inputs(
                batch,
                stats,
                opts.detail,
                opts.history,
                opts.jitter,
                opts.moving_frames,
                opts.gravity_dropout,
                opts.prefix_noise,
            )
        if exposed:
            from .exposure import expose

            inputs = expose(net, inputs, exposed, opts.roll_steps)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
            pred = model(*inputs[:5])
        loss, logged = losses(
            pred,
            inputs,
            stats,
            fk,
            opts.geometry,
            opts.derivative,
            opts.spin,
            opts.acceleration,
            history,
        )
        if ensemble_batch:
            from .proper import ensemble

            energy, quality = ensemble(
                model,
                inputs,
                stats,
                fk,
                ensemble_batch,
                repulsion=repulsion,
                controls=controls,
                tether=tether,
            )
            loss = loss + score_weight * energy
            logged = torch.cat((loss.detach()[None], logged[1:], quality))
        return loss, logged

    def step_loss():
        if not opts.draft_only:
            loss, logged = paired_loss()
        if teacher is not None:
            weak, fields = consistency(
                model,
                teacher,
                drafts,
                stats,
                fk,
                opts.draft_batch,
                opts.frames,
                alignment,
                opts.transfer,
                envelope,
                opts.angular,
                opts.roll_steps,
                opts.ground,
                coherence,
                opts.coherence,
                pairs,
                coupling or 0.0,
                activity,
                strength,
            )
            if opts.draft_only:
                loss = opts.weak * weak
                logged = torch.cat((loss.detach()[None], fields[1:]))
            else:
                loss = loss + opts.weak * weak
                logged = torch.cat((loss.detach()[None], logged[1:], fields))
        loss.backward()
        return logged

    def gather_state(v):
        if world == 1:
            return v
        part = v.to(device)
        rows = [torch.empty_like(part) for _ in range(world)]
        dist.all_gather(rows, part)
        return torch.stack(rows).cpu()

    def write_checkpoint(step, final=False):
        cpu_rng = gather_state(torch.get_rng_state())
        cuda_rng = gather_state(torch.cuda.get_rng_state()) if gpu else None
        if not primary:
            return
        info = {
            "config": asdict(cfg),
            "ema": ema.state_dict(),
            "rig": rig.as_dict(),
            "stats": stats,
            "index_sha": index_sha,
            "inputs_sha": inputs_sha,
            "step": step,
            "params": count,
            "code": os.environ.get("CODE_SHA", "local"),
        }
        checkpoints.submit(
            info,
            {
                "model": net.state_dict(),
                "optimizer": opt.state_dict(),
                **(
                    {"coherence_table": coherence.table}
                    if coherence is not None
                    else {}
                ),
                "teacher": teacher.state_dict() if teacher is not None else None,
                "rng": cpu_rng,
                "cuda_rng": cuda_rng,
            },
            archive=final or step in opts.archive,
        )

    def evaluate():
        return report(ema, val, stats, fk, opts.frames)

    names = ("loss", "pose", "hand", "position", "speed", "tips")
    if ensemble_batch:
        names += ("distribution", "quality", "spread")
        if precise:
            names += ("excess",)
    if teacher is not None:
        names = ("loss",) if opts.draft_only else (*names, "weak")
        names += ("endpoint", "derivative", "axis", "prior")
        if alignment is not None:
            names += ("transfer", "coverage")
        if envelope is not None:
            names += ("angular",)
        if opts.ground:
            names += ("ground",)
        if opts.coherence:
            names += ("coherence",)
        if pairs is not None:
            names += ("shared_time" if overlap_weight is not None else "upper_pair",)
        if activity is not None:
            names += ("articulation",)
    with Checkpoints(out, primary and opts.async_save) as checkpoints:
        optimize(
            opts,
            net,
            ema,
            opt,
            start,
            step_loss,
            evaluate,
            write_checkpoint,
            out,
            names,
            world,
            primary,
        )
    if world > 1:
        dist.destroy_process_group()


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index")
    parser.add_argument("out")
    parser.add_argument("--local-root")
    parser.add_argument(
        "--stop-at",
        type=int,
        help="Finish at this step while preserving the full LR schedule for resume",
    )
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    for name, default in {
        "width": 384,
        "depth": 10,
        "head": 64,
        "patch": 2,
        "batch": 128,
        "frames": 128,
        "seed": 7331,
        "steps": 30000,
        "warmup": 800,
        "log_every": 100,
        "val_every": 1000,
        "save_every": 2500,
    }.items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    for name, default in {
        "lr": 0.0003,
        "ema": 0.999,
        "geometry": 0.9,
        "derivative": 1.2,
        "detail": 0.45,
        "history": 0.35,
        "jitter": 0.09,
        "spin": 0.0,
        "acceleration": 0.0,
    }.items():
        parser.add_argument("--" + name, type=float, default=default)
    ckpt = parser.add_mutually_exclusive_group()
    ckpt.add_argument("--init")
    ckpt.add_argument("--resume")
    parser.add_argument("--moving-frames", action="store_true")
    parser.add_argument("--prefix-noise", type=float, default=0.0)
    parser.add_argument("--gravity-dropout", type=float, default=0.0)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--one-view", action="store_true")
    parser.add_argument(
        "--async-save",
        action="store_true",
        help="Stage one frozen host copy and overlap disk writes with training",
    )
    parser.add_argument(
        "--roll-steps",
        type=int,
        default=0,
        help="Euler steps for detached online flow states during adaptation",
    )
    parser.add_argument(
        "--stream-batch",
        type=int,
        default=0,
        help="Number of paired draws eligible for generated history",
    )
    parser.add_argument("--stream-overlap", type=int, default=48)
    parser.add_argument(
        "--ensemble",
        type=int,
        default=0,
        help="Ordinary paired windows scored with three independent two-step samples",
    )
    parser.add_argument(
        "--proper",
        type=float,
        default=0.0,
        help="Weight for the additional energy score",
    )
    parser.add_argument(
        "--precise",
        action="store_true",
        help="Score two-step samples using the original mandatory controls",
    )
    parser.add_argument(
        "--tether",
        type=float,
        default=0.0,
        help="Penalize wrist and ankle errors beyond the measured recording residual",
    )
    parser.add_argument(
        "--repulsion",
        type=float,
        default=1.0,
        help="Use one for the energy score or zero for a reconstruction ablation",
    )
    parser.add_argument("--policy")
    parser.add_argument("--mixture", type=float, default=0.0)
    parser.add_argument(
        "--balance",
        type=float,
        default=0.25,
        help="Exponent for inverse per-source sampling mass",
    )
    parser.add_argument("--drafts")
    parser.add_argument(
        "--articulation",
        type=float,
        default=0.0,
        help="Match rotational activity, without frame correspondence, to a recorded take with the same caption",
    )
    parser.add_argument(
        "--shuffle-references",
        action="store_true",
        help="Shuffle matched recordings within each domain for the articulation control",
    )
    parser.add_argument(
        "--coherence",
        type=float,
        default=0.0,
        help="Weight for third differences outside the motion shared with the controls",
    )
    parser.add_argument(
        "--draft-only",
        action="store_true",
        help="Adapt only on authored programs. Keep the paired model as a frozen reference.",
    )
    parser.add_argument("--secondary-drafts")
    parser.add_argument(
        "--couple-time",
        type=float,
        default=None,
        help="Match the common frames of two legal windows of a draft",
    )
    parser.add_argument(
        "--expose",
        type=int,
        default=0,
        help="Simulate the paired body path for the final N ordinary crops",
    )
    parser.add_argument(
        "--couple-upper",
        type=float,
        help="Match upper-body motion across two alternative draft executions. Zero shares the stochastic path without an edit loss.",
    )
    parser.add_argument(
        "--alignment", help="coarse.join archive for the primary drafts"
    )
    parser.add_argument("--transfer", type=float, default=1.0)
    parser.add_argument("--secondary-fraction", type=float, default=0.5)
    parser.add_argument("--draft-batch", type=int, default=24)
    parser.add_argument(
        "--angular",
        type=float,
        default=0.0,
        help="Weight of the training-only empirical joint motion envelope",
    )
    parser.add_argument("--angular-quantile", type=float, default=0.99)
    parser.add_argument(
        "--ground",
        type=float,
        default=0.0,
        help="Weight of the world-ground loss for authored drafts",
    )
    parser.add_argument("--weak", type=float, default=0.4)
    parser.add_argument("--archive", type=int, nargs="*", default=[])
    opts = parser.parse_args()
    if opts.device == "cuda" and opts.graph:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        with torch.cuda.stream(torch.cuda.Stream()):
            train(opts)
    else:
        train(opts)


if __name__ == "__main__":
    cli()
