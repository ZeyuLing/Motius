"""Application interface for compiling, refining and exporting an animation."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .adapt import bind_curves, level_for_sampling, prepare_draft
from .edit import local_keys, sample_rotations
from .ground import Ground
from .interaction import scene
from .kinematics import FPS, PARENT, Rig, indices, norm, quat_matrix, to_global
from .program import Program, observed
from .project import Result, project


def parse_json(source, *, repair=False):
    """Parse a JSON program. Opt in to one unambiguous missing closing bracket.

    Only a closing square bracket before a mapping boundary can be inserted.
    No values, strings, event times or digits are inferred. Return the offset
    for auditing. The caller must still validate the parsed motion.
    """
    import re

    try:
        return json.loads(source), None
    except json.JSONDecodeError:
        if not repair:
            raise
        candidates = []
        for m in re.finditer(r'\](?=\s*(?:\}|,\s*"))', source):
            pos = m.end()
            try:
                data = json.loads(source[:pos] + "]" + source[pos:])
            except json.JSONDecodeError:
                continue
            candidates.append((data, pos))
            if len(candidates) > 1:
                break
        if len(candidates) != 1:
            raise
        data, pos = candidates[0]
        return data, pos


def load_program(path, *, repair=False, palms=None, rig=None):
    """Read either a compiled program or independent JSON tracks."""
    data, offset = parse_json(Path(path).read_text(), repair=repair)
    if offset is not None:
        warnings.warn(
            f"Inserted one missing ] at character {offset} in {path}", stacklevel=2
        )
    return compile_program(data, palms=palms, rig=rig)


def compile_program(data, *, palms=None, rig=None):
    """Decode tracks or an already compiled program, preserving scene bindings."""
    if not isinstance(data, dict):
        raise TypeError("Expected a JSON program object")
    if data.get("format") == "reach-v1":
        from .anatomy import program

        if rig is None or palms is not None:
            raise ValueError(
                "Reach rows need a target rig and declare their own supports"
            )
        return program(data, rig)
    if "rows" in data:
        if "blend" in data or (
            isinstance(data["rows"], list)
            and any(isinstance(x, list) and len(x) == 9 for x in data["rows"])
        ):
            from .reference import program

            if palms:
                raise ValueError("Use palm annotations on ordinary authored rows")
            return program(data)
        from .keyframes import decode

        data = decode(data)
    if "values" in data or data.get("format") == "tracks-v1":
        if palms:
            raise ValueError(
                "Use palm support inference on author JSON before compilation"
            )
        p = Program.from_dict(data)
        return scene(p, data["objects"]) if data.get("objects") else p
    p = Program.author(data)
    if palms:
        from .palm import bind_palms

        p = bind_palms(p, data.get("relations", []), palms)
    return p


def invert(
    root,
    rotations,
    names,
    parents,
    offsets,
    fps=FPS,
    *,
    stride=5,
    tolerance=0.026,
    detail=False,
    events=(),
    as_rows=False,
    as_reach=False,
    position=0.018,
    angle=4.0,
):
    """Invert one motion. Input units are metres and WXYZ quaternions or local matrices.

    The source can omit fingers or insert additional leaf sites, provided
    the 24 named body joints and their parent relationships are available.
    Event indices refer to the 30 Hz output timeline. Set as_rows to return
    keyframe JSON data using position and angle limits instead of a Program.
    Set as_reach instead for normalized keys. In that mode detail requests
    elbow and knee directions. The bounds concern the resampled 30 Hz motion.
    """
    parents = np.asarray(parents)
    root = np.asarray(root, dtype=np.float32)
    rotations = np.asarray(rotations, dtype=np.float32)
    offsets = np.asarray(offsets, dtype=np.float32)
    count = len(names)
    n = len(root)
    if (
        root.shape != (n, 3)
        or offsets.shape != (count, 3)
        or parents.shape != (count,)
        or not n
        or not np.isfinite(fps)
        or fps <= 0
        or not np.isfinite(root).all()
        or not np.isfinite(rotations).all()
        or not np.isfinite(offsets).all()
    ):
        raise ValueError("Invalid skeleton or animation")
    order = indices(names, parents)
    if parents[order[0]] != -1:
        raise ValueError("Use pelvis world transforms as the root")
    if rotations.shape == (n, count, 4):
        if np.max(abs(norm(rotations) - 1)) > 0.01:
            raise ValueError("Malformed source quaternion")
        local = quat_matrix(rotations[:, order])
    elif rotations.shape == (n, count, 3, 3):
        local = rotations[:, order]
        if (
            np.max(abs(np.linalg.det(local) - 1)) > 0.01
            or np.max(abs(local @ np.swapaxes(local, -2, -1) - np.eye(3))) > 0.01
        ):
            raise ValueError("Malformed source rotation matrix")
    else:
        raise ValueError("Expected [T,J,4] or [T,J,3,3] rotations")
    if abs(fps - FPS) > 1e-4 and n > 1:
        length = max(2, 1 + round((n - 1) * FPS / fps))
        grid = np.linspace(0, n - 1, length)
        local = sample_rotations(local, grid)
        root = np.stack([np.interp(grid, np.arange(n), r) for r in root.T], 1).astype(
            np.float32
        )
    world = to_global(local, PARENT)
    raw = observed(world, root, offsets[order])
    if as_reach:
        if as_rows:
            raise ValueError("Select a single pose format")
        from types import SimpleNamespace

        from .capture import fit
        from .kinematics import BODY73, fk

        spec = SimpleNamespace(body=offsets[order])
        points = None
        if detail:
            # The arc encoder reads only the named body joints. Extra joints
            # need not be animated or present in a captured skeleton.
            points = np.zeros((len(root), 73, 3), dtype=float)
            points[:, BODY73] = fk(world, spec.body, root)
        return fit(
            raw,
            spec,
            beats=[(i, str(i)) for i in events],
            position=position,
            angle=angle,
            points=points,
        )
    if as_rows:
        from .keyframes import encode_bounded

        return encode_bounded(
            raw, position=position, angle=angle, events=events, detail=detail
        )
    return Program.fit(
        raw, stride=stride, tolerance=tolerance, detail=detail, events=events
    )


def read_motion(path, **options):
    with np.load(path, allow_pickle=False) as d:
        if "root" in d and "names" in d:
            return invert(
                d["root"],
                d["local"] if "local" in d else d["q"],
                d["names"].astype(str).tolist(),
                d["parents"],
                d["offsets"],
                float(d["fps"].item()) if "fps" in d else FPS,
                **options,
            )
        # Centimetre animation export with a rigid local-position channel.
        x = d["local_pos"]
        bones = x[0].copy()
        if np.max(np.abs(x[:, 1:] - bones[1:])) > 0.01:
            raise ValueError("Animated bone lengths are unsupported")
        bones[0] = 0
        return invert(
            x[:, 0] * 0.01,
            d["local_rot"],
            d["skeleton.joint_names"].astype(str).tolist(),
            d["skeleton.parents"],
            bones * 0.01,
            1.0 / float(d["frame_time"].item()),
            **options,
        )


@dataclass
class Animation:
    program: Program
    curves: np.ndarray
    raw: np.ndarray
    final: Result
    rig: Rig
    ground: Ground | None = None

    def metrics(self):
        from .metrics import measure

        def score(q, root):
            return measure(
                q, root, self.curves, self.rig, self.program, ground=self.ground
            )

        m = score(self.final.local, self.final.root)
        if self.final.marker_error is not None:
            m["marker_peak_mm"] = float(1000 * self.final.marker_error.max())
            m["grip_peak_deg"] = float(np.rad2deg(self.final.angle_error.max()))
        return {"raw": score(self.raw, self.curves[:, :3]), "final": m}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".bvh":
            from .export import bvh

            return bvh(path, self.rig, self.final.local, self.final.root)
        if path.suffix != ".npz":
            raise ValueError("Use a .bvh or .npz destination")
        local = self.final.local
        xyzw = (
            Rotation.from_matrix(local.reshape(-1, 3, 3))
            .as_quat()
            .reshape(len(local), 73, 4)
        )
        q = np.roll(xyzw, 1, axis=-1)
        # Adjacent quaternion signs are consistent for downstream interpolation.
        flip = np.where((q[1:] * q[:-1]).sum(-1) < 0, -1.0, 1.0)
        q[1:] *= np.cumprod(flip, axis=0)[..., None]
        np.savez_compressed(
            path,
            fps=FPS,
            root=self.final.root,
            local=local,
            q=q.astype(np.float32),
            names=self.rig.names,
            parents=self.rig.parents,
            offsets=self.rig.offsets,
            positions=self.rig.positions(local, self.final.root),
            curves=self.curves,
            raw_local=self.raw,
            required=self.final.required,
            support=self.final.support,
            goals=self.final.goals,
            residual=self.final.residual,
            program=json.dumps(self.program.to_dict(), ensure_ascii=False),
            **(
                {
                    "ground_spans": np.asarray(
                        self.ground.spans, dtype=np.int64
                    ).reshape(-1, 2)
                }
                if self.ground is not None
                else {}
            ),
        )


def preflight(
    program,
    rig,
    *,
    floor=True,
    hip_drop=0.0,
    literal=False,
    stance=None,
    swing_budget=None,
):
    """Return the proposed pelvis and free-limb fit without running the model.

    The same fit is used by refine(..., reach_budget=metres). All diagnostics
    are distances in metres. Reject large changes or edit the program before
    sampling when the required travel changes the intended action.
    An optional swing budget changes free samples between the fitted
    poses. Diagnostics describe the reach correction before that step.
    """
    from .envelope import fit

    world = execution(
        program,
        rig,
        authored=True,
        hip_drop=hip_drop,
        literal=literal,
        stance=stance,
        floor=floor,
        level=False,
    )[0]
    entry = fit(program, world, rig, floor=floor)
    if swing_budget is None:
        return entry
    from .swing import smooth

    curves = smooth(program, entry.curves, rig, swing_budget, floor=floor)
    return replace(entry, curves=curves)


def execution(
    program,
    rig=None,
    *,
    authored=False,
    hip_drop=0.0,
    literal=False,
    stance=None,
    floor=True,
    level=None,
    reach_budget=None,
    swing_budget=None,
):
    """Return world controls, sampling controls and the inverse root rotation.

    Every producer of author supervision uses the same function as inference.
    The inverse affects playback only and never becomes a learned input.
    Setting reach_budget selects authored coordinates and bounds the extra
    pelvis displacement during reach fitting. Optionally pass swing_budget
    in metres to smooth free intervals after this fit. Endpoints, event
    poses and all active supports stay fixed. Both steps are opt-in.
    """
    on_plane = (
        floor.active(program.frames, program) if isinstance(floor, Ground) else None
    )
    if reach_budget is not None or any(b.get("palm_support") for b in program.bindings):
        authored = True
    if (hip_drop or literal) and not authored:
        raise ValueError(
            "Use the hip offset only with the author coordinate conversion"
        )
    c = (
        prepare_draft(
            program,
            hip_drop,
            floor=0.035 if floor else None,
            ground=on_plane,
            rig=rig,
            literal=literal,
        )
        if authored
        else bind_curves(program)
    )
    if stance is not None:
        if not authored:
            raise ValueError("Stance applies to authored drafts only")
        from .adapt import constraints

        world, actor = constraints(program)
        c = stance.apply(c, rig, pinned=(world | actor).any(1))
    if reach_budget is not None:
        from .envelope import fit

        c = fit(program, c, rig, floor=floor).within(reach_budget)
    if swing_budget is not None:
        from .swing import smooth

        c = smooth(program, c, rig, swing_budget, floor=floor)
    normalize = authored if level is None else level
    if normalize:
        staged, inverse = level_for_sampling(c)
        return c, staged, inverse
    return c, c, None


def refine(
    sampler,
    program: Program,
    *,
    authored=False,
    hip_drop=0.0,
    literal=False,
    stance=None,
    fingers=None,
    strict=True,
    floor=True,
    support=True,
    soft=0.18,
    level=None,
    reach=False,
    turn_prior=None,
    support_repair=0.0,
    reach_budget=None,
    swing_budget=None,
    free_clearance=None,
    **sampling,
):
    """The only learned condition is computed from the executable tracks."""
    if free_clearance is not None:
        if (
            isinstance(free_clearance, (bool, np.bool_))
            or not isinstance(free_clearance, (int, float, np.integer, np.floating))
            or not np.isfinite(free_clearance)
            or free_clearance < 0
        ):
            raise ValueError("Expected a nonnegative floor clearance budget in metres")
        shapes = {
            "box",
            "half_extents",
            "cylinder_radius",
            "head_radius",
            "shaft_length",
            "box_size",
            "size",
            "radius",
        }
        if any(shapes.intersection(b) for b in program.bindings) or program.arcs:
            raise ValueError("Free clearance cannot replace the prop or arc solver")
    c, staged, inverse = execution(
        program,
        sampler.rig,
        authored=authored,
        hip_drop=hip_drop,
        literal=literal,
        stance=stance,
        floor=floor,
        level=level,
        reach_budget=reach_budget,
        swing_budget=swing_budget,
    )
    if getattr(sampler, "reference", None) is None:
        ref = raw = sampler.generate(staged, **sampling)
    else:
        raw, ref = sampler.generate_pair(staged, **sampling)
    if inverse is not None:
        raw[:, 0] = inverse @ raw[:, 0]
        if ref is not raw:
            ref[:, 0] = raw[:, 0]
    operands = local_keys(ref, sampler.rig, fingers) if fingers else ref
    result = project(
        operands,
        c,
        sampler.rig,
        program,
        strict=strict,
        auto_support=support,
        soft=soft,
        floor=floor,
        frozen_digits=bool(fingers),
        reach=reach,
        turn_prior=turn_prior,
        support_repair=support_repair,
    )
    if ref is not raw:
        from .fingers import apply_unbound

        apply_unbound(
            result, raw, sampler.fingers.joints, sampler.rig, program, fingers, floor
        )
    if free_clearance is not None and floor:
        from .program import CORE, CORE_TRACKS
        from .repair import clear_free

        result = clear_free(
            result,
            sampler.rig,
            free_clearance,
            active=floor.active(program.frames, program)
            if isinstance(floor, Ground)
            else None,
            smooth=not fingers
            and not np.any(c[:, CORE:])
            and set(program.tracks).issubset(CORE_TRACKS),
            strict=strict,
        )
    return Animation(
        program,
        c,
        raw,
        result,
        sampler.rig,
        floor if isinstance(floor, Ground) else None,
    )
