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
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .api import compile_program, execution, parse_json, refine
from .dynamics import MotionClock
from .kinematics import Rig
from .pack import file_hash
from .plane import floor_targets
from .program import CONDITION, condition
from .stance import StanceMap
from .tempo import CaptionClock
from .travel import TravelPrompt

TEMPLATE = """One inference only. No tools, files, internet, delegation or prose. Return exactly one compact valid JSON animation program, no fences, no comments. JSON decimals need leading zeros. Invent the motion from the caption alone. Produce a useful, attractive coarse full-body performance. Output includes all key poses and phase transitions, not a summary. Only these fields are supported.
{"intent":"brief English interpretation","root":[[frame,x,y,z],...],"body":[[frame,yaw,pitch,twist],...],"feet":[leftTrack,rightTrack],"arms":[leftTrack,rightTrack],"scene":null,"frames":N,"focus":frame,"poses":[...],"phases":[[0,"label"],...],"relations":[["Lfoot",start,end],...]}
30fps. Frame numbers integer, zero-based, 0 to N-1, strictly increasing in each track. Single key = constant. PCHIP smooth interpolation, endpoints held. World Y up in metres, floor y=0, actor faces +Z at yaw 0. Actor's LEFT is +X, RIGHT is -X. Positive yaw turns toward +X. Root is pelvis world position, .96 standing, .76 crouched. Pitch positive forward, twist positive turns shoulders left relative to pelvis, yaw absolute, all in degrees, unwrap. Each feet track = [[frame,x,y,z],...] WORLD ankle centres. .073 ankle y at rest. For steps explicitly repeat same xyz at both ends of every stance, alternate swing midpoints and landings, feet may both leave ground in jumps. Normal leg length .855 from hip (pelvis y-.084, lateral ±.10). Keep hips reachable from both feet. Each arms track = [[frame,x,y,z],...] of WRIST RELATIVE to pelvis, yaw-local (world offset = (x cos yaw+z sin yaw,y,z cos yaw-x sin yaw)). Relaxed hands e.g. ±.26,-.08,.1. Shoulder roughly (±.21,.45,.07) in that frame, arm reach .558. Use both sides. No poses copied by reference. At most 24 keys per track, total at most 100 keys. Optional "tilt":[[frame,pelvisPitch,torsoLeanLeft,pelvisLeanLeft],...], optional "poles":{"L":[[frame,x,y,z],...],"R":...} local elbow bend hints.
Keep scene=null, animate an imaginary prop if required. Always include frames (integer N), focus (one peak frame), poses (2 to 6 distinct ascending integer frames including focus for important full body postures), phases (2-6 short labeled phase starts in order, first at 0), relations (0 to 8 integer inclusive frame intervals of sustained support or coupling, one of Lfoot Rfoot Lhand Rhand pair, pair means closely coupled hands). Include both first and last frame in root. For rotations, world feet must turn around with the body and lift when stepping. Show convincing weight transfers, anticipation, impact and settling. Use sufficient intermediate keys to express complex actions. Don't use any external assets.
Choose a natural duration yourself, N from 24 to 270 frames inclusive.
Caption: """


def template(notation, elapsed=None):
    if notation == "fixed":
        from .fixed import template as absolute

        return absolute(elapsed)
    if elapsed is not None:
        raise ValueError("Use the fixed notation to set an exact duration")
    if notation == "tracks":
        return TEMPLATE
    if notation == "timed":
        from .keyframes import TIMED

        return TIMED
    if notation == "footwork":
        from .keyframes import FOOTWORK

        return FOOTWORK
    if notation == "keyframes":
        from .keyframes import TEMPLATE as keyframes_template

        return keyframes_template
    raise ValueError("Unknown program notation")


def request(caption, notation="tracks", elapsed=None, *, travel=None):
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("Expected a nonempty caption")
    prefix = template(notation, elapsed)
    if travel is not None:
        if (
            notation != "keyframes"
            or not isinstance(travel, TravelPrompt)
            or not prefix.endswith("Caption: ")
        ):
            raise ValueError("Travel estimates require elapsed keyframe notation")
        prefix = prefix.removesuffix("Caption: ") + travel(caption) + "\nCaption: "
    return prefix + caption


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def encode(row):
    return json.dumps(
        row, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def numeric_minus(source: str):
    """Return JSON with mathematical minus signs in numeric literals normalized.

    Leave quoted material intact, including escaped quotes. The JSON decoder
    remains responsible for grammar. Offsets count Unicode code points.
    """
    if "−" not in source:
        return source, []
    quoted = escaped = False
    chars = list(source)
    offsets = []
    for i, value in enumerate(source):
        if escaped:
            escaped = False
        elif quoted and value == "\\":
            escaped = True
        elif value == '"':
            quoted = not quoted
        elif (
            not quoted
            and value == "−"
            and i + 1 < len(source)
            and "0" <= source[i + 1] <= "9"
        ):
            chars[i] = "-"
            offsets.append(i)
    return "".join(chars), offsets


@dataclass(frozen=True)
class Recipe:
    """The writer id must also identify its sampling settings."""

    writer: str
    palms: str | None = None
    repair: bool = False
    clock: CaptionClock | MotionClock | None = None
    notation: str = "tracks"
    annotator: str | None = None
    meter: bool = True
    elapsed: int | None = None
    stance: StanceMap | None = None
    normalize_minus: bool = False
    travel: TravelPrompt | None = None
    recover_rows: bool = False
    duration_header: bool = False

    def __post_init__(self):
        template(self.notation, self.elapsed)
        if type(self.duration_header) is not bool or (
            self.duration_header
            and (
                self.elapsed is not None
                or self.annotator is not None
                or self.notation not in ("keyframes", "footwork")
            )
        ):
            raise ValueError(
                "Duration headers require keyframes or footwork without an external event clock"
            )
        if self.travel is not None and (
            self.notation != "keyframes" or not isinstance(self.travel, TravelPrompt)
        ):
            raise ValueError("Travel estimates require keyframe notation")
        if type(self.recover_rows) is not bool or (
            self.recover_rows
            and self.notation not in ("keyframes", "footwork", "timed")
        ):
            raise ValueError("Row recovery requires elapsed pose rows")
        if self.elapsed is not None and self.clock is not None:
            raise ValueError("An exact duration supersedes duration estimation")
        if self.annotator is not None and (
            not isinstance(self.annotator, str)
            or not self.annotator.strip()
            or self.notation not in ("keyframes", "footwork", "timed", "fixed")
        ):
            raise ValueError("Use a named event annotator with the keyframe notation")
        if self.stance is not None and not isinstance(self.stance, StanceMap):
            raise ValueError("Expected a stance calibration")
        if type(self.normalize_minus) is not bool:
            raise ValueError("Expected a boolean numeric minus option")
        if type(self.meter) is not bool:
            raise ValueError("Expected a boolean meter option")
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
            **({"stance": self.stance} if self.stance is not None else {}),
        }

    def identity(self, rig):
        fields = {} if self.elapsed is None else {"elapsed": self.elapsed}
        if self.travel is not None:
            fields["travel"] = self.travel.identity()
        if self.recover_rows:
            fields["recover_rows"] = 4
        if self.duration_header:
            fields["duration_header"] = 1
        if self.normalize_minus:
            fields["numeric_minus"] = 1
        if self.annotator is not None:
            from .events import TEMPLATE as cues

            fields["events"] = {
                "annotator": self.annotator,
                "template": digest(cues),
                "meter": self.meter,
                "version": 2 if self.meter else 1,
            }
        return dict(
            **fields,
            version=2 if self.clock is not None and self.palms else 1,
            **({"clock": self.clock.identity()} if self.clock is not None else {}),
            writer=self.writer,
            palms=self.palms,
            repair=self.repair,
            template=digest(template(self.notation, self.elapsed)),
            **({"notation": self.notation} if self.notation != "tracks" else {}),
            rig=digest(encode(rig.as_dict())),
            **{
                key: (value.identity() if key == "stance" else value)
                for key, value in self.options.items()
            },
        )

    def annotation_request(self, caption, response):
        """Only the motion draft and original caption are visible on this pass."""
        if self.annotator is None:
            raise ValueError("No annotation pass configured")
        from .events import request as cue_request

        data, _ = self._decode(response)
        return cue_request(caption, data)

    def prompt(self, caption):
        """Construct the exact prompt used for both authoring and bank verification."""
        return request(caption, self.notation, self.elapsed, travel=self.travel)

    def _decode(self, response):
        data, at, _ = self.parse(response)
        return data, at

    def parse(self, response):
        """Parse without execution. Return data, array repair offset and row edits."""
        if self.normalize_minus:
            response, _ = numeric_minus(response)
        if self.recover_rows:
            from .row_recovery import recover

            return recover(response, repair_array=self.repair)
        data, at = parse_json(response, repair=self.repair)
        if self.notation == "fixed":
            from .fixed import elapsed_rows

            data = elapsed_rows(data, self.elapsed)
        return data, at, []

    def compile(self, response, *, caption=None, rig=None, annotation=None):
        return self._compile(response, caption=caption, rig=rig, annotation=annotation)[
            :2
        ]

    def _compile(self, response, *, caption=None, rig=None, annotation=None):
        data, repair_at = self._decode(response)
        if self.annotator is not None:
            from .events import compile_events

            if not isinstance(annotation, str):
                raise ValueError("Missing event annotation")
            cue = json.loads(annotation)
            if not isinstance(cue, dict):
                raise ValueError("Expected an annotation object")
            if cue:
                if self.notation == "timed" and self.meter and set(cue) == {"pulse"}:
                    from .pulse_edit import compile_phrase

                    edit = compile_phrase(data, cue, extend=True, palms=self.palms)
                    return edit.program, repair_at, edit
                program, _, _ = compile_events(
                    data,
                    cue,
                    rig,
                    meter=self.meter,
                    palms=self.palms,
                    total=self.elapsed,
                )
                return program, repair_at, None
        elif annotation is not None:
            raise ValueError("Unexpected event annotation")
        if self.notation in ("keyframes", "footwork", "timed", "fixed"):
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
        if self.duration_header and caption is not None:
            from .duration import header_frames, set_duration

            length = header_frames(caption)
            if length is not None:
                program = compile_program(data, palms=self.palms)
                if any(
                    data.get(k) for k in ("objects", "events", "bindings", "fingers")
                ):
                    if program.frames != length:
                        raise ValueError(
                            "Reconcile explicit event times with the duration header"
                        )
                else:
                    program = set_duration(program, length)
                return program, repair_at, None
        if isinstance(self.clock, MotionClock):
            p = compile_program(data, palms=self.palms)
            if any(data.get(k) for k in ("objects", "events", "bindings", "fingers")):
                return p, repair_at, None

            def world(prog):
                # Freeze the clock before transporting leg extension.
                opts = self.options
                opts.pop("stance", None)
                return execution(prog, rig, **opts, level=False)[0]

            return self.clock.schedule(p, caption, world), repair_at, None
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
                return support_clock(base, revised), repair_at, None
        program = compile_program(data, palms=self.palms)
        return program, repair_at, None

    def run(self, caption, write, sampler, *, annotate=None, **kwargs):
        """Run the writer in a fresh context and return a replayable response."""
        disallowed = kwargs.keys() & {
            "level",
            "authored",
            "hip_drop",
            "literal",
            "floor",
            "stance",
        }
        if disallowed:
            raise ValueError("Compiler options belong to the recipe")
        if (annotate is None) != (self.annotator is None):
            raise ValueError("Event callback does not match recipe")
        text = self.prompt(caption)
        response = write(text)
        meta = {}
        if annotate is not None:
            prompt = self.annotation_request(caption, response)
            reply = annotate(prompt)
            meta = {
                "annotator": self.annotator,
                "annotation": reply,
                "annotation_request_sha": digest(prompt),
                "annotation_response_sha": digest(reply),
            }
        program, offset, edit = self._compile(
            response,
            caption=caption,
            rig=sampler.rig,
            annotation=meta.get("annotation"),
        )
        if self.normalize_minus:
            meta["numeric_minus_at"] = numeric_minus(response)[1]
        if self.recover_rows:
            meta["row_edits"] = self.parse(response)[2]
        animation = refine(sampler, program, **self.options, **kwargs)
        if edit is not None:
            from .pulse_edit import confirm

            animation = replace(
                animation, final=confirm(edit, animation.final, animation.rig)
            )
            meta["pulse"] = {
                "turns": edit.turns.tolist(),
                "offset": edit.offset,
                "joint": edit.wrist,
                "axis": edit.axis,
            }
        return animation, {
            **meta,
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


def jobs(rows, writer, split, notation="tracks", elapsed=None, *, travel=None):
    seen = set()
    for row in rows:
        key = row["key"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Empty or duplicate source key")
        if row["split"] != split or not row.get("asset"):
            raise ValueError("Wrong source split or missing asset")
        seen.add(key)
        text = request(row["caption"], notation, elapsed, travel=travel)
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
                expected = recipe.prompt(row["caption"])
                if "prompt" in row and row["prompt"] != expected:
                    raise ValueError(f"Unmatched prompt for {key}")
                if (
                    digest(expected) != row["request_sha"]
                    or digest(row["response"]) != row["response_sha"]
                ):
                    raise ValueError(f"Request or response changed for {key}")
                event_hashes = {}
                if recipe.annotator is not None:
                    prompt = recipe.annotation_request(row["caption"], row["response"])
                    if row.get("annotator") != recipe.annotator or not isinstance(
                        row.get("annotation"), str
                    ):
                        raise ValueError(
                            f"Missing or different event annotator for {key}"
                        )
                    event_hashes = {
                        "annotation_request_sha": digest(prompt),
                        "annotation_response_sha": digest(row["annotation"]),
                    }
                    if any(row.get(k) != v for k, v in event_hashes.items()):
                        raise ValueError(f"Annotation changed for {key}")
                elif set(row) & {
                    "annotator",
                    "annotation",
                    "annotation_request_sha",
                    "annotation_response_sha",
                }:
                    raise ValueError(f"Extra event metadata for {key}")
                p, at = recipe.compile(
                    row["response"],
                    caption=row["caption"],
                    rig=rig,
                    annotation=row.get("annotation"),
                )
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
                    **event_hashes,
                    program=p.to_dict(),
                    repair_at=at,
                    observation_sha=hashlib.sha256(x).hexdigest(),
                )
                if recipe.normalize_minus:
                    record["numeric_minus_at"] = numeric_minus(row["response"])[1]
                if recipe.recover_rows:
                    record["row_edits"] = recipe.parse(row["response"])[2]
                output.write(encode(record) + "\n")
                seen.add(key)
                keys.append(key)
                sizes.append(len(x))
                knots.append(p.key_count)
                fixes += int(at is not None or bool(record.get("row_edits")))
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
        p.add_argument(
            "--notation",
            choices=("tracks", "keyframes", "footwork", "timed", "fixed"),
            default="tracks",
        )
        p.add_argument(
            "--elapsed",
            type=int,
            help="Exact duration in frames for --notation fixed. A duration of 120 yields 121 samples, including both endpoints.",
        )
        p.add_argument("--split", default="train", choices=("train", "valid", "test"))
        p.add_argument(
            "--text-encoder",
            type=Path,
            help="Frozen local encoder for travel or timing",
        )
        p.add_argument(
            "--encoder-id", help="Encoder, preprocessing and numeric precision"
        )
        p.add_argument("--text-device", default="cpu", choices=("cpu", "cuda"))
        p.add_argument(
            "--travel-prior",
            type=Path,
            help="Estimated foot displacement for the writer",
        )
        return p

    command("requests")
    p = command("build")
    p.add_argument("--rig", type=Path, required=True)
    p.add_argument(
        "--stance", type=Path, help="Use a fitted stance map for authored controls"
    )
    p.add_argument(
        "--annotator", help="Verify and compile an additional event response per input"
    )
    p.add_argument(
        "--preserve-subdivision",
        action="store_true",
        help="Preserve the within-beat tempo when fitting pulses",
    )
    p.add_argument("--index", type=Path)
    p.add_argument("--repair-array", action="store_true")
    p.add_argument(
        "--normalize-minus",
        action="store_true",
        help="Normalize U+2212 outside quoted strings before numeric digits",
    )
    p.add_argument("--palm-support", choices=("plant", "slide"))
    p.add_argument(
        "--free-clock",
        type=Path,
        help="Use prior.npz and proxy.npy only for untimed input",
    )
    p.add_argument(
        "--duration-header",
        action="store_true",
        help="Honor a leading total duration on free keyframe and footwork rows",
    )
    p.add_argument(
        "--recover-rows",
        action="store_true",
        help="Recover limited repeated cells and simple numeral words. Log all edits.",
    )
    a = parser.parse_args()
    clock = travel = None
    clock_path = getattr(a, "free_clock", None)
    if clock_path or a.travel_prior or a.text_encoder or a.encoder_id:
        if not ((clock_path or a.travel_prior) and a.text_encoder and a.encoder_id):
            parser.error(
                "Supply --text-encoder and --encoder-id with --travel-prior or --free-clock"
            )
        if a.travel_prior and a.notation != "keyframes":
            parser.error("Use --notation keyframes with --travel-prior")
        from .language import Encoder

        encoder = Encoder(a.text_encoder, a.text_device)
        if a.travel_prior:
            from .travel import TravelPrior

            travel = TravelPrior.load(a.travel_prior).bind(a.encoder_id, encoder.embed)
        if clock_path:
            from .timing import TimingPrior

            prior = TimingPrior.load(clock_path / "prior.npz")
            proxy = np.load(clock_path / "proxy.npy", allow_pickle=False)
            clock = prior.clock(a.encoder_id, encoder.embed, proxy)
    if a.action == "requests":
        a.output.parent.mkdir(parents=True, exist_ok=True)
        if a.output.exists():
            raise FileExistsError(a.output)
        with tempfile.TemporaryDirectory(dir=a.output.parent) as root:
            tmp = Path(root) / "requests"
            with tmp.open("x", encoding="utf-8") as f:
                for r in jobs(
                    lines(a.input),
                    a.writer,
                    a.split,
                    a.notation,
                    a.elapsed,
                    travel=travel,
                ):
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
    recipe = Recipe(
        a.writer,
        a.palm_support,
        a.repair_array,
        clock=clock,
        notation=a.notation,
        elapsed=a.elapsed,
        normalize_minus=a.normalize_minus,
        travel=travel,
        recover_rows=a.recover_rows,
        duration_header=a.duration_header,
        annotator=a.annotator,
        meter=not a.preserve_subdivision,
        stance=StanceMap.load(a.stance) if a.stance else None,
    )
    result = build(lines(a.input), a.output, rig, recipe, split=a.split, allow=allow)
    print(encode(result))


if __name__ == "__main__":
    main()
