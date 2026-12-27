"""Build a bank using the same text requests and compiler used for inference.

Each request is a single caption. The writer receives no reference motion.
The response log is supplied by the caller and may be replayed offline.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .api import compile_program, execution, parse_json, refine
from .dynamics import MotionClock
from .kinematics import Rig
from .pack import file_hash
from .plane import floor_targets
from .program import CONDITION, condition
from .tempo import CaptionClock

TEMPLATE = """One inference only. No tools, files, internet, delegation or prose. Return exactly one compact valid JSON animation program, no fences, no comments. JSON decimals need leading zeros. Invent the motion from the caption alone. Produce a useful, attractive coarse full-body performance. Output includes all key poses and phase transitions, not a summary. Only these fields are supported.
{"intent":"brief English interpretation","root":[[frame,x,y,z],...],"body":[[frame,yaw,pitch,twist],...],"feet":[leftTrack,rightTrack],"arms":[leftTrack,rightTrack],"scene":null,"frames":N,"focus":frame,"poses":[...],"phases":[[0,"label"],...],"relations":[["Lfoot",start,end],...]}
30fps. Frame numbers integer, zero-based, 0 to N-1, strictly increasing in each track. Single key = constant. PCHIP smooth interpolation, endpoints held. World Y up in metres, floor y=0, actor faces +Z at yaw 0. Actor's LEFT is +X, RIGHT is -X. Positive yaw turns toward +X. Root is pelvis world position, .96 standing, .76 crouched. Pitch positive forward, twist positive turns shoulders left relative to pelvis, yaw absolute, all in degrees, unwrap. Each feet track = [[frame,x,y,z],...] WORLD ankle centres. .073 ankle y at rest. For steps explicitly repeat same xyz at both ends of every stance, alternate swing midpoints and landings, feet may both leave ground in jumps. Normal leg length .855 from hip (pelvis y-.084, lateral ±.10). Keep hips reachable from both feet. Each arms track = [[frame,x,y,z],...] of WRIST RELATIVE to pelvis, yaw-local (world offset = (x cos yaw+z sin yaw,y,z cos yaw-x sin yaw)). Relaxed hands e.g. ±.26,-.08,.1. Shoulder roughly (±.21,.45,.07) in that frame, arm reach .558. Use both sides. No poses copied by reference. At most 24 keys per track, total at most 100 keys. Optional "tilt":[[frame,pelvisPitch,torsoLeanLeft,pelvisLeanLeft],...], optional "poles":{"L":[[frame,x,y,z],...],"R":...} local elbow bend hints.
Keep scene=null, animate an imaginary prop if required. Always include frames (integer N), focus (one peak frame), poses (2 to 6 distinct ascending integer frames including focus for important full body postures), phases (2-6 short labeled phase starts in order, first at 0), relations (0 to 8 integer inclusive frame intervals of sustained support or coupling, one of Lfoot Rfoot Lhand Rhand pair, pair means closely coupled hands). Include both first and last frame in root. For rotations, world feet must turn around with the body and lift when stepping. Show convincing weight transfers, anticipation, impact and settling. Use sufficient intermediate keys to express complex actions. Don't use any external assets.
Choose a natural duration yourself, N from 24 to 270 frames inclusive.
Caption: """


def template(notation):
    if notation == "tracks":
        return TEMPLATE
    if notation == "keyframes":
        from .keyframes import TEMPLATE as keyframes_template

        return keyframes_template
    raise ValueError("Unknown program notation")


def request(caption, notation="tracks"):
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("Expected a nonempty caption")
    return template(notation) + caption


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def encode(row):
    return json.dumps(
        row, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


@dataclass(frozen=True)
class Recipe:
    """The writer id must also identify its sampling settings."""

    writer: str
    palms: str | None = None
    repair: bool = False
    clock: CaptionClock | MotionClock | None = None
    notation: str = "tracks"

    def __post_init__(self):
        template(self.notation)
        if not self.writer.strip() or self.palms not in (None, "plant", "slide"):
            raise ValueError("Invalid writer or support policy")

    @property
    def options(self):
        # The request uses a virtual pelvis handle. A change of origin must
        # preserve the world positions of the two relative wrist tracks.
        return {
            "authored": True,
            "hip_drop": 0.08466 if self.notation == "tracks" else 0.0,
            "literal": True,
        }

    def identity(self, rig):
        return dict(
            version=2 if self.clock is not None and self.palms else 1,
            **({"clock": self.clock.identity()} if self.clock is not None else {}),
            writer=self.writer,
            palms=self.palms,
            repair=self.repair,
            template=digest(template(self.notation)),
            **({"notation": self.notation} if self.notation != "tracks" else {}),
            rig=digest(encode(rig.as_dict())),
            **self.options,
        )

    def compile(self, response, *, caption=None, rig=None):
        data, repair_at = parse_json(response, repair=self.repair)
        if self.notation == "keyframes":
            from .keyframes import decode

            data = decode(data)
        if (
            not isinstance(data, dict)
            or not {"frames", "arms", "feet", "root", "body"} <= data.keys()
        ):
            raise ValueError(
                "Expected author JSON with independent body and limb tracks"
            )
        if data.get("scene") is not None:
            raise ValueError("This single-actor writer has no scene track")
        if isinstance(self.clock, MotionClock):
            p = compile_program(data, palms=self.palms)
            if any(data.get(k) for k in ("objects", "events", "bindings", "fingers")):
                return p, repair_at

            def world(prog):
                return execution(prog, rig, **self.options, level=False)[0]

            return self.clock.schedule(p, caption, world), repair_at
        if self.clock is not None:
            from .adapt import prepare_draft

            def render(p):
                return prepare_draft(
                    p, self.options["hip_drop"], literal=self.options["literal"]
                )

            original = data
            data = self.clock.author(original, caption, render=render)
            if self.palms and data["frames"] != original["frames"]:
                from .tempo import support_clock

                base = compile_program(original, palms=self.palms)
                revised = compile_program(data)
                return support_clock(base, revised), repair_at
        program = compile_program(data, palms=self.palms)
        return program, repair_at

    def run(self, caption, write, sampler, **kwargs):
        """Run the writer in a fresh context and return a replayable response."""
        disallowed = kwargs.keys() & {
            "level",
            "authored",
            "hip_drop",
            "literal",
            "floor",
        }
        if disallowed:
            raise ValueError("Compiler options belong to the recipe")
        text = request(caption, self.notation)
        response = write(text)
        program, offset = self.compile(response, caption=caption, rig=sampler.rig)
        animation = refine(sampler, program, **self.options, **kwargs)
        return animation, {
            "writer": self.writer,
            "response": response,
            "request_sha": digest(text),
            "response_sha": digest(response),
            "repair_at": offset,
        }


def lines(path):
    """Stream JSONL, including compressed inputs."""
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(
        path, "rt", encoding="utf-8"
    ) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected one object per line")
                yield row


def jobs(rows, writer, split, notation="tracks"):
    seen = set()
    for row in rows:
        key = row["key"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Empty or duplicate source key")
        if row["split"] != split or not row.get("asset"):
            raise ValueError("Wrong source split or missing asset")
        seen.add(key)
        text = request(row["caption"], notation)
        yield {
            "key": key,
            "asset": row["asset"],
            "split": split,
            "caption": row["caption"],
            "writer": writer,
            "prompt": text,
            "request_sha": digest(text),
        }


def build(records, destination, rig, recipe, *, split="train", allow=None):
    """Stream records into an atomic bank, checking their origin before training.

    With allow supplied, require exact membership of (key, asset) in the
    requested motion split. Multiple takes of a caption use separate banks.
    Motion frames and generated programs have independent clocks.
    """
    if split not in ("train", "valid", "test"):
        raise ValueError("Expected train, valid or test")
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    signature = recipe.identity(rig)
    keys = []
    seen = set()
    sizes = []
    knots = []
    fixes = 0
    with tempfile.TemporaryDirectory(dir=destination.parent) as root:
        stage = Path(root) / "stage"
        stage.mkdir()
        path = Path(root) / "observations"
        target = Path(root) / "ground"
        archive = stage / "programs.jsonl.gz"
        with (
            path.open("wb") as frames,
            target.open("wb") as planes,
            gzip.open(archive, "wt", encoding="utf-8", compresslevel=3) as output,
        ):
            for row in records:
                key = row["key"]
                if not isinstance(key, str) or not key or key in seen:
                    raise ValueError("Missing or duplicate response key")
                if (
                    row["split"] != split
                    or not row.get("asset")
                    or (allow is not None and allow.get(key) != row["asset"])
                ):
                    raise ValueError(f"Wrong split or source asset for {key}")
                if row["writer"] != recipe.writer:
                    raise ValueError(f"Different writer for {key}")
                if "prompt" in row and row["prompt"] != request(
                    row["caption"], recipe.notation
                ):
                    raise ValueError(f"Unmatched prompt for {key}")
                if (
                    digest(request(row["caption"], recipe.notation))
                    != row["request_sha"]
                    or digest(row["response"]) != row["response_sha"]
                ):
                    raise ValueError(f"Request or response changed for {key}")
                p, at = recipe.compile(row["response"], caption=row["caption"], rig=rig)
                if p.frames < 3:
                    raise ValueError(f"Insufficient duration for {key}")
                curves, staged, inverse = execution(p, rig, **recipe.options)
                floor_targets(curves, staged, inverse).tofile(planes)
                x = condition(staged)
                x.tofile(frames)
                record = {
                    k: row[k] for k in ("key", "asset", "request_sha", "response_sha")
                }
                record.update(
                    program=p.to_dict(),
                    repair_at=at,
                    observation_sha=hashlib.sha256(x).hexdigest(),
                )
                output.write(encode(record) + "\n")
                seen.add(key)
                keys.append(key)
                sizes.append(len(x))
                knots.append(p.key_count)
                fixes += int(at is not None)
        if not keys:
            raise ValueError("Empty author bank")
        values = np.memmap(
            path, mode="r", dtype=np.float32, shape=(sum(sizes), CONDITION)
        )
        ground = np.memmap(target, mode="r", dtype=np.float32, shape=(sum(sizes), 4))
        bank = stage / (split + ".npz")
        np.savez(
            bank,
            keys=keys,
            observations=values,
            ground=ground,
            sizes=sizes,
            knots=knots,
            split=split,
            recipe=encode(signature),
        )
        del values, ground
        info = {
            "recipe": signature,
            "split": split,
            "clips": len(keys),
            "frames": sum(sizes),
            "repairs": fixes,
            "median_keys": float(np.median(knots)),
            "hashes": {f.name: file_hash(f) for f in (bank, archive)},
        }
        (stage / "receipt.json").write_text(encode(info) + "\n")
        stage.rename(destination)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="action", required=True)

    def command(name):
        p = ops.add_parser(name)
        p.add_argument("input", type=Path)
        p.add_argument("output", type=Path)
        p.add_argument("--writer", required=True)
        p.add_argument("--notation", choices=("tracks", "keyframes"), default="tracks")
        p.add_argument("--split", default="train", choices=("train", "valid", "test"))
        return p

    command("requests")
    p = command("build")
    p.add_argument("--rig", type=Path, required=True)
    p.add_argument("--index", type=Path)
    p.add_argument("--repair-array", action="store_true")
    p.add_argument("--palm-support", choices=("plant", "slide"))
    p.add_argument(
        "--free-clock",
        type=Path,
        help="Use prior.npz and proxy.npy only for untimed input",
    )
    p.add_argument(
        "--text-encoder",
        type=Path,
        help="Local frozen embedding model for --free-clock",
    )
    p.add_argument("--encoder-id", help="Identity of the encoder and preprocessing")
    p.add_argument("--text-device", default="cpu", choices=("cpu", "cuda"))
    a = parser.parse_args()
    if a.action == "requests":
        a.output.parent.mkdir(parents=True, exist_ok=True)
        if a.output.exists():
            raise FileExistsError(a.output)
        with tempfile.TemporaryDirectory(dir=a.output.parent) as root:
            tmp = Path(root) / "requests"
            with tmp.open("x", encoding="utf-8") as f:
                for r in jobs(lines(a.input), a.writer, a.split, a.notation):
                    f.write(encode(r) + "\n")
            tmp.rename(a.output)
        return
    rig = Rig(**json.loads(a.rig.read_bytes()))
    allow = None
    if a.index:
        index = json.loads(a.index.read_bytes())
        allow = {
            c["key"]: c["asset"]
            for s in index["shards"]
            for c in s["clips"]
            if c["split"] == a.split and not c["skip"]
        }
    clock = None
    config = (a.free_clock, a.text_encoder, a.encoder_id)
    if any(x is not None for x in config):
        if not all(config):
            parser.error(
                "Supply --free-clock, --text-encoder and --encoder-id together"
            )
        from .language import Encoder
        from .timing import TimingPrior

        prior = TimingPrior.load(a.free_clock / "prior.npz")
        proxy = np.load(a.free_clock / "proxy.npy", allow_pickle=False)
        encoder = Encoder(a.text_encoder, a.text_device)
        clock = prior.clock(a.encoder_id, encoder.embed, proxy)
    recipe = Recipe(
        a.writer, a.palm_support, a.repair_array, clock=clock, notation=a.notation
    )
    result = build(lines(a.input), a.output, rig, recipe, split=a.split, allow=allow)
    print(encode(result))


if __name__ == "__main__":
    main()
