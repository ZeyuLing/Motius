# Executable skeletal tracks and conditional motion flow

Run these commands from an installed Motius checkout with PyTorch 2.6 or later, NumPy and SciPy. Caption encoding also uses a local embedding model and its Transformers tokenizer. The core flow has no language-model dependency. Training data and checkpoints are supplied separately.

## Program contract

The world is Y-up, +Z forward, in metres at 30 fps. Frame numbers start at zero. An author can emit independent key tracks, with one key for a constant channel. Positive X is the actor's left at zero yaw. Each XYZ key has the form `[frame,x,y,z]`. Angle tracks use degrees in author JSON and radians in a compiled program. Turns are unwrapped.

```json
{
  "frames": 61,
  "root": [[0,0,0.86,0],[30,0,0.79,0.03],[60,0,0.86,0]],
  "body": [[0,0,3,0],[30,5,14,12],[60,0,3,0]],
  "arms": [
    [[0,0.27,0.02,0.22],[30,0.25,0.24,0.42],[60,0.27,0.02,0.22]],
    [[0,-0.27,0.02,0.22],[30,-0.25,0.24,0.42],[60,-0.27,0.02,0.22]]
  ],
  "feet": [[[0,0.12,0.076,0]],[[0,-0.12,0.076,0]]],
  "events": [30]
}
```

* `root` is the hip-centred world trajectory. `body` contains yaw, chest pitch and chest twist relative to yaw. Optional `tilt` contains pelvis pitch, chest lean and pelvis lean.
* `arms` contains left and right wrist positions relative to the hip centre in the yaw frame. `feet` contains left and right **ankle** positions in world space.
* `detail` can add individual yaw-local elbow and knee keys named `Lelbow`, `Relbow`, `Lknee` and `Rknee`. Orientation tracks named `head`, `Lhand`, `Rhand`, `Lfoot` and `Rfoot` have a frame index followed by the Z and X columns of the yaw-local joint rotation.
* `events` preserve temporal knots. A spatial lock requires an actual binding. Each binding has a joint, inclusive start and end frames, an XYZ track and an optional space of `world` or `actor`. A named intention by itself defines no spatial target.
* A rigid object has translation keys, optional rotation keys in XYZW order and a list of grips. Each grip specifies `joint`, `start`, `end`, the socket `point` in object coordinates and optionally `grip` (the joint quaternion in object coordinates) and `offset` (the contact point in joint coordinates). A nonzero offset requires an orientation. For rigid two-handed interaction both grips share the same object track. The compiler retains the object origin keys. A noncentral socket also retains its local point and the carrier rotation. The compiler evaluates both at a common time before applying the wrist transform. Keep the original object specification to edit the scene itself.
* The compiled format for shared knots stores `frames`, `times`, `values`, `bindings`, `events` and the interpolation chart. Independent tracks store a `tracks-v1` format tag and the sparse tracks in place of the shared times and values. Each knot has 21 core values or 63 with details. Curve execution always gives `[T,63]`. Finger controls, when supplied, are separate named tracks of local XYZW keys executed on the output joints. The 73-joint target has no expression blendshapes.

The parser is strict by default. When an external writer omits the final closing bracket of one array, `compile --repair-array` tries one insertion at a mapping boundary and reports the character offset. Ambiguous repairs fail. Retain the original response for auditing.

A wrist directly below the shoulder can force a fully folded elbow through the floor. For a fixed shoulder and wrist, the elbow describes a circle. If its highest point is too low, the floor solver searches for a small smooth clavicle adjustment across the affected interval. It keeps the wrist target and rejects new reach violations. Check `below_peak_mm` after projection because inconsistent poses may admit no feasible solution.

For unbound wrists near the inner reach limit, a straight blend can fold the elbow through an unstable orientation. The solver checks for sharp joint turns there and proposes rotations in a short neighborhood. It requires a lower peak angle, no increase in summed wrist error, wrist velocity error or positional jerk, and clearance of the floor. Explicit wrist targets stay fixed.

The final pass in `project` also checks free wrist and ankle excursions. It considers the miss beyond the distance to the reachable shell of a two-bone limb. If this exceeds 35 mm, a banded trajectory fit proposes a smooth correction. Forward kinematics checks each candidate after conversion to the output precision. This keeps the root and distal world orientation fixed and preserves every attached or supported frame on that limb. The checks cover endpoint error, velocity error, elbow or knee and endpoint jerk, joint speed and floor clearance. They permit a residual when the target conflicts with the reach or motion constraints. Use `guard=False` to disable the guarded corrections. Frozen edits and rigid grips skip this final pass.

The same guarded pass checks for abrupt changes in axial twist introduced by the contact solve. It can turn each limb bone about its own axis and apply the inverse to its child. This preserves every joint centre and the full wrist and ankle frames. A limb with extra children on either rotating bone is skipped. Strong turns already present in the predicted motion are excluded from the trigger.

## Inference and editing

```bash
python -m motius.coarse compile tracks.json program.json
python -m motius.coarse refine program.json take.npz --checkpoint ema.pt --authored --bvh take.bvh --metrics check.json
python -m motius.coarse invert take.npz from_clip.json --detail --events 30
python -m motius.coarse compile from_clip.json retimed.json --frames 91
python -m motius.coarse refine retimed.json retimed.bvh --checkpoint ema.pt --device cuda
```

Use `--authored` for independently written drafts. The legacy pelvis handle conversion is explicit via `--hip-drop`. Inversion accepts NPZ archives containing `root[T,3]`, `local[T,J,3,3]` or `q[T,J,4]` (WXYZ), `parents[J]`, `names[J]`, rigid `offsets[J,3]` and optionally `fps`. The named body hierarchy must match `kinematics.BODY`. The BVH export uses centimetres. NPZ export includes the raw prediction and the resolved animation so the effects of projection can be audited independently.

For a generated draft, pass a matching text encoder and program-author checkpoint.

```bash
python -m motius.coarse author "Jump and turn before landing" draft.json --encoder ./encoder --checkpoint author/ema.pt --device cuda
python -m motius.coarse refine draft.json motion.npz --checkpoint refiner/ema.pt --authored
```

`edit.walk_edit` composes a lower-body program with a timed upper-body performance and supports an exact articulated layer copy. `edit.retime` maps internal event pairs and contact intervals. `edit.retarget` supports fixed world handles and explicitly movable props. Infeasible explicit locks raise on strict export. Use `--allow-residual` to inspect violations. Floor checks evaluate skeletal points. They provide no guarantee about a skinned mesh.

### Reduce knee impulses after projection

Call `ease` on a projected `Animation` at 30 Hz, before baking a clip for playback.

```python
from motius.coarse.easing import ease

swing = ease(animation)
anchored = ease(animation, pelvis_mm=3.0)
```

The default can adjust a swing leg when the ankle misses its target. It
leaves the root and upper body unchanged. A budget in (0, 6] millimetres
also permits a small pelvis translation. The lower spine pivots around
the fixed chest while both legs are reconstructed against the ankle
transforms. Actor-relative bindings disallow this translation on their
active frames. A zero budget disables this option.

This optional CPU pass checks the resulting world positions, contact
errors, floor, box and tool clearance, and motion differences before
returning a candidate. It preserves the program, controls and raw prediction.
It can return the input unchanged, including for explicit joint detail
or a clip shorter than five frames. It uses the complete take for final
validation and requires no retraining. Check between-frame contacts again
when exporting to a player with a different interpolation rule.

## Whole-pose keyframes

A writer can also set all the important body coordinates on one clock. Each row contains the elapsed frame count, a free name for the beat, the hip midpoint, six unwrapped angles, two wrists and two ankles in left-to-right order. The first count is zero. Subsequent counts are positive integers at 30 Hz. The label is for editing and never enters the model.

```json
{
  "rows": [
    [0, "ready", [0,88,0], [0,0,0,0,0,0], [26,1,15], [-26,1,15], [11,8,0], [-11,8,0]],
    [8, "dip", [0,73,3], [0,20,3,9,1,0], [31,9,22], [-28,10,24], "=", "="],
    [5, "reach", [0,86,6], [0,8,-5,5,0,0], [21,58,47], [-28,12,19], "=", "="]
  ],
  "palms": []
}
```

The hip and ankles are in world centimetres. Wrists are centimetres relative to the hip in the yaw frame. The angles are hip yaw, chest pitch, relative chest twist, hip pitch, chest lean and hip lean in degrees. A repeated cell can be written as `"="`. An optional palm span such as `["L",1,2]` refers to two inclusive **row indices**. Use `compile --palm-support plant` or `compile --palm-support slide` to convert plausible supports. Optional top-level `objects`, `bindings`, `events`, `poles` and `detail` follow the standard track format with **absolute frames** and distances in **metres**. These tracks do not use row indices.

```bash
python -m motius.coarse invert take.npz measured.json --rows --position 0.018 --angle 4 --events 30 --detail
python -m motius.coarse compile measured.json measured-program.json
python -m motius.coarse refine measured-program.json rebuilt.npz --checkpoint ema.pt
python -m motius.coarse.prepare local/ready.json local/bank local/bounded.json --bounded
```

For measured motions, the encoder inserts keys at the largest violations and checks decoded integer frames. The position limit bounds the hip midpoint and each wrist and ankle separately in world space. The angle limit covers each unwrapped torso channel. Both limits apply to the 30 Hz reference after resampling. In Python, `keyframes.encode_bounded` accepts per-frame arrays for either limit. This allows tighter intervals around known contacts. Event frames get explicit rows. The writer can use whole centimetres. The measured encoder defaults to millimetres and tenths of a degree, and reports an error if the selected grid cannot meet a requested bound.

The limits cover core replay before any edits, retargeting, sampling or contact projection. Measure these stages independently. Optional measured bend and facing channels follow the same clock. They have no error guarantee. The two training views use 18 mm and 4 degrees, then 40 mm and 8 degrees. The paired bank stores shared keys numerically and retains the original extra-joint labels where available.

For a caption writer, select `--notation keyframes` for both `native requests` and `native build`. Use `Recipe(writer, notation="keyframes")` with the same settings at inference. This format uses the actual hip midpoint, so the legacy handle offset stays at zero. Preserve source bindings separately when converting measured trajectories. A written draft and a measured performance sharing a caption have independent clocks.


## Learned interface

| Quantity | Shape | Role |
|---|---|---|
| Executed tracks | B × T × 63 | Root, two frames, wrists and ankles, optional detail |
| Network condition | B × T × 83 | Root height and velocity, turn rate, two orientation frames, relative endpoints, their velocities and 42 optional entries |
| Flow state | B × T × 438 | 24 body rotations in a common frame, 49 additional local rotations, six scalars each |
| Temporal input | B × ceil(T/2) × 458 | Pairs of 144 body values, 83 observations, padding and generated-history status |
| Shared context | B × 166 | Program mean and standard deviation |
| Time and hidden state | B and B × ceil(T/2) × D | Flow time and attention sequence |
| Auxiliary readout input | B × ceil(T/2) × 588 | Extra noisy channels, one-way readout from the shared trunk |

The temporal patch size defaults to two. The fixed skeleton enters forward kinematics and export. Learned inputs are derived from the tracks and the current diffusion state. A straight flow path uses endpoint regression, optional geometric losses and masked supervision on clips with real additional joints. Body-only datasets cannot teach the missing hand motion. Supply full-rotation data for that branch.

For offline inference, `joint` shares one noisy state and blends window predictions before each integration step. `Sampler.stream` accepts an iterator of dense program chunks and returns finalized local rotation chunks. The default `cached` mode carries the previous overlap's predictions at each noise level. A 128-frame window reads one extra derivative frame, releases 104 frames initially and typically advances by 80. Streamed rotations precede the global contact solve. Pass an identical noise array to compare the buffered and incremental implementations.

## Preparing data and training

A shard recipe is a JSON list of entries with `name`, `path`, `split` and `limit`. The packer expects the project's WIDS motion shards with numeric animation and caption fields. A zero limit selects the full split. Keep local storage separate from persistent training output.

```bash
python -m motius.coarse.pack plan recipe.json plan.json
python -m motius.coarse.pack sync plan.json local/cache ready.json
python -m motius.coarse.prepare ready.json local/bank local/index.json
python -m motius.coarse.bank local/index.json local/bank
python -m motius.coarse.train local/index.json refiner --local-root local/bank --moving-frames --width 512 --depth 14 --steps 60000 --lr .00022 --spin .4 --acceleration 1.15 --gravity-dropout .08 --prefix-noise .075 --graph
python -m motius.coarse.evaluate local/index.json evaluation baseline=refiner/ema.pt
python -m motius.coarse.socket_eval local/index.json refiner/ema.pt sockets.json
```

With no full-body example, supply the canonical output rig JSON using `prepare --rig-file`. The bank is sharded by rank and stored in device memory. Use `torchrun` without `--graph` for distributed training. The graph option targets a single CUDA device. Resume with `--resume run/resume.pt` on the same inputs. Initialize a new run with `--init run/ema.pt`.

## Matching the author distribution

```bash
python -m motius.coarse.captions local/index.json local/captions
python -m motius.coarse.language local/captions ./encoder local/text
python -m motius.coarse.sketch local/index.json local/captions local/sketch
python -m motius.coarse.author local/text local/sketch author --graph
python -m motius.coarse.rollout draw local/text/train.npz author/ema.pt local/samples/train.npz --brief .4
python -m motius.coarse.rollout compile local/samples/train.npz local/render --diagnostic
python -m motius.coarse.train local/index.json adapted --init refiner/ema.pt --moving-frames --width 512 --depth 14 --steps 5000 --lr .00004 --drafts local/render/train.npz --weak .4
```

The author is optional. To use external drafts directly, prepare a JSON mapping from unique prompt IDs to compiled programs and run `python -m motius.coarse.weak drafts.json local/drafts.npz`. Keep every related prompt and asset on the same side of each split.

Paired supervision comes from a motion and its own inverse program. Independently generated drafts receive supervision on observable task coordinates, with the paired model as a soft reference for unconstrained rotations. Never use a different performance as a framewise label for a text-generated draft. The alternative retrieval path in `match` and `policy` follows the selected program's own fine label. Empirical distribution checks remain necessary when changing prompts, authors, guidance or decoding settings.

Use `--draft-only` with `--init` and `--drafts` for a second stage that makes every training draw from the deployed author. Set the per-rank count with `--draft-batch`. A second authored bank and its sampling fraction work in this mode. The frozen paired checkpoint supplies the normalization, rig and rotation reference. The ordinary validation split stays fixed. No paired examples enter the gradient. Only the optional `--angular` calibration reads training motion to estimate the envelope. The data fingerprint distinguishes this update from a mixed run. Use `--resume` to retain the original frozen reference and optimizer state.

This ablation matches the source of the conditions during adaptation. It cannot guarantee equal distributions under a change in prompts, action frequencies or the writer. Compare held-out authored controls and the original paired evaluation together before choosing a checkpoint.

### Independent tracks and rigid objects

`Program.author` preserves each key track and its interpolation tangents. Pass a positive `stride` only to request lossy compression to shared knots. `Program.fit` remains the compression path for dense input. The independent format retains `root`, `body`, `tilt`, `Lhand`, `Rhand`, `Lfoot` and `Rfoot`, with optional bend tracks and orientation tracks ending in `Axis`. Angles in compiled tracks use radians. All other coordinates keep their source convention. A shared-knot program can also override selected channels with a `tracks` mapping.

Author JSON may contain `poles`, a mapping from `L` or `R` to XYZ elbow guide points in the yaw frame. The solver projects the guide onto the plane normal to the shoulder-to-wrist direction. It only uses the resulting direction to bias the swivel of the arm. Use `detail` to supply measured elbow coordinates to the model. A measured elbow key takes precedence over a pole on the same arm. The program preserves poses, focus, phase starts, relation endpoints and grip boundaries as events. They stay distinct when retimed. An impossible compression raises an exception.

Explicit bindings are applied last. An ankle adjustment therefore leaves all wrist, torso and root values untouched. Use `--settle` on both `author` and `rollout compile` when the sampled ankle tracks are noisy. The option is off by default because standing and deliberate sliding need different treatment.

`shaft.shaft` binds a cylinder with known endpoints to one or two hands. It estimates the missing roll from reference wrist orientations and keeps each grasp transform constant. Optional hand axes specify the cylinder direction in each wrist frame. The two endpoint tracks must have equal length over time. Rigid marker accuracy does not imply finger contact with the object surface.

The solver can adjust free fingers to avoid the ground under a locked palm. User-provided finger keys disable this adjustment. Call `clearance.palm_clearance` to check the rigid portion of a grip before inference. `clearance.lift_object` is an explicit alternative for one movable object. It returns a new program and a single translation to apply to the object. A fixed scene never moves automatically.

### Distribution audit

Pass descriptor archives, a fixed reference population and a JSON mapping of query IDs to source groups to `python -m motius.coarse.compare left.npz right.npz scale.npz groups.json audit.json`. The first two archives must be paired by ID. Compute each archive with `distribution` or the diagnostic option of `rollout compile`. Keep clips from one asset in the same group. The linear and random Fourier probes are cross-fitted on the groups. Intervals resample groups of held-out predictions. A probe near chance cannot establish equality. The normalized transport distances depend on the supplied scale population. They do not test whether a movement follows its caption.

### Paired motion and independent text samples

Use the same program writer, decoding settings, sampling temperature, support processing and prompt population for the forward training examples and deployment. Specify the training mixture of short and full descriptions explicitly. A change of author, including a different language model, requires new forward samples and an independent audit. The auxiliary author above is a separate model. Its output distribution can differ from that of an external writer.

To measure the original correspondence and create an additional set of partly paired drafts, run

```bash
python -m motius.coarse.join local/index.json local/render/train.npz local/phase.npz --split train
python -m motius.coarse.rollout draw local/text/train.npz author/ema.pt local/partial/train.npz --steps 24 --start 18 --anchor local/sketch/train.npz
python -m motius.coarse.rollout compile local/partial/train.npz local/coupled
python -m motius.coarse.join local/index.json local/coupled/train.npz local/phase-coupled.npz --split train
python -m motius.coarse.train local/index.json transferred --init refiner/ema.pt --width 512 --depth 14 --moving-frames --steps 5000 --lr .00004 --warmup 350 --drafts local/coupled/train.npz --alignment local/phase-coupled.npz --transfer 1.5 --secondary-drafts local/render/train.npz --secondary-fraction .5 --draft-batch 24
```

The fraction `start / steps` controls how much of a paired source sketch is present at the start of integration. Pure text sampling starts at zero without a source. Intermediate states are for training and diagnostics. Only pure forward sampling directly reproduces the deployed sampling procedure.

`join` compares observations in the actor frame on a normalized clock. It measures both the identity alignment and a strictly monotone alignment with local slopes between 1/2 and 2. It also scores a within-domain permutation with different source assets. The reported four-limb agreement fraction requires less than 8 cm endpoint error, 1.25 m/s velocity error, 20 degrees frame error and 10 cm root-height error simultaneously. Those are diagnostic tolerances. The actual training term is smooth. It moves a reliable source bend plane to the new reach direction and transfers distal orientation only on agreeing limbs. Distinct shaft grips, explicit orientations and explicit bends take precedence. Only the primary draft bank uses an alignment. Both sets of drafts use the observation loss. Training checks the index, draft fingerprint, keys, source split, lengths and clock. The sampler requires none of these training artifacts.

### Interactions and temporal edits

`edit.retime` puts the body, props, orientation tracks and explicit contacts on a common clock with integer event endpoints. Conflicting contact times after rounding raise an exception. Shortening a gesture may require choosing new event frames. Two local grip points remain a fixed distance apart as the object turns.

For a compatible articulated hand, `grasp.grasp_shaft` adds a power grip to `shaft.shaft`. Supply the shaft radius in metres, reference wrist rotations, and optionally the shoulder, elbow and wrist positions for each arm. The solver optimizes axial roll and arm swivel, closes the fingers around the cylinder and blends the pose outside the grip. Its geometric check uses finger capsules. Validate against the character and prop meshes separately when available.

### Upper-body edits on a fixed walk

Use `upper.lock_lower(base_local, proposed_local)` to keep the original pelvis
and leg channels exactly. It re-expresses the first spine rotation in the
retained pelvis frame. The public layer functions expect Vicon73 local
matrices shaped `[T,73,3,3]`, world root positions `[T,3]` in metres and
executed controls `[T,63]`. The walk remains on the original clock.

When an upper-body edit specifies both wrists and both elbow cues throughout,
`upper.free_upper(base_local, proposed_local, root, curves, canonical)`
fits the two arms on the authoring skeleton. A banded solve shares cue
disagreement across the shoulder and elbow. Analytic closure prioritizes the
wrist trajectory, maintains segment lengths and retains the predicted global
wrist orientation. The head and the finger joints keep the proposed edit.
For an unbound performance, replay the returned local rotations on a
proportional variant to preserve pose. Its world wrist path will change.

To hold explicit wrist targets on a fixed body, use
`upper.place_arms(local, root, curves, target)` on the target rig. The root
and torso cannot move in this operation. Strict execution raises if a wrist
miss exceeds 0.1 mm. For diagnostics, `strict=False` returns the closest
reach projection and the per-frame wrist residual, elbow residual, radial
reach shortfall and collar rotation change. Each array is shaped `[T,2]`
in left and right order. Distances are in metres and rotations in degrees.
Reachability alone does not imply comfortable posture or collision clearance.
For a movable object, a grounded prop or shared whole-body corrections use
the interaction and retargeting operations instead. Ordinary refinement does
not invoke this edit.

### Replicas and resumption

Use a fresh replica destination and preserve the receipt hash printed by export.

```bash
python -m motius.coarse.replica export local/index.json local/bank shared/replica
python -m motius.coarse.replica restore local/index.json local/bank shared/replica --receipt "$RECEIPT_SHA"
python -m motius.coarse.bank local/index.json local/bank
torchrun --standalone --nproc-per-node=2 -m motius.coarse.train local/index.json large --local-root local/bank --steps 100000 --batch 64 --width 768 --depth 18 --moving-frames --lr .00016 --warmup 1500 --spin .4 --acceleration 1.15 --gravity-dropout .08 --prefix-noise .075 --archive 10000 30000 60000
```

Restore at the same logical local paths on each training host. The replica verifies every part and reuses existing files only after size and hash checks. Batch size is per rank. The motion bank is partitioned by shard. Each rank samples its own subset. The validation bank is held on rank zero. To exercise restart, add `--stop-at 500` to the initial command. Then repeat the command with that option replaced by `--resume large/resume.pt`. Use the same world size, bank, training options and auxiliary data.

### Normalized wrist and ankle keys

The `reach-v1` table has eight fields per row. Use absolute frame numbers
at 30 fps starting at zero. The next fields are the beat name, pelvis
position (cm), angles (degrees), left wrist, right wrist, left ankle and
right ankle. Angles give yaw, chest pitch, relative chest twist, pelvis
pitch, chest lean and pelvis lean in that order. Keep turns unwrapped.

* A free vector gives left, up and forward in percent of the target
  limb's length. Measure from the shoulder in the rotating chest frame
  or from the hip socket in the pelvis frame. Limit free reach to 100%
  by default. The shoulder origin is a neutral estimate.
* `["!",x,z]` starts a floor contact. Give horizontal offsets in cm from
  the pelvis at this key, rotated by its yaw. The sole uses an ankle
  height of 7 cm. A planted hand uses a palm marker on the floor, even
  for a single explicit frame. Automatic palm detection still requires
  three frames.
* `["@",x,y,z]` places the joint centre in world space in cm.
* `"="` extends the previous contact at its original world position.
  On a free limb it repeats the local vector. Pelvis and angles can
  repeat too. Release with a new free pose. A hold needs an end key.

```python
from motius.coarse import anatomy
from motius.coarse.api import compile_program

# rig is the target skeleton. Raw author output contains only "rows".
reply, changes = anatomy.parse(raw_text, repair=True)
take = anatomy.program(reply, rig)
# The format distinguishes the frame clock from elapsed-time tables.
saved = dict(format="reach-v1", **reply)
same = compile_program(saved, rig=rig)
```

Number repair is optional and returns a log. Inspect each change. It
cannot invent a missing contact or a beat. `anatomy.measure` encodes a
motion on a chosen clock. Pass a boolean [frames, 4] support array for
stationary joint centres. Both edges of each contact become poses.
Pass world joint positions as `points` for optional bend keys. Use an
object trajectory and grips for moving sockets. Compile scene tracks
before editing their clock. Reachability depends on the rig and all
concurrent constraints. Compilation alone does not certify feasibility.

To build a bounded table from an existing recording, use
`capture.fit(curves, rig, beats=[(frame, label), ...])`. This adds keys
where interpolation on the target rig misses the recording. It checks the
pelvis, both wrists, both ankles and six unwrapped angles at every sample.
For a measured wrist beyond the neutral shoulder estimate, the file may
specify `"limit":false` to avoid clipping. This option never changes a
binding. Recheck the error after changing the rig or clock.

```bash
python -m motius.coarse invert take.npz measured.json --reach-rows --position .018 --angle 4 --detail
python -m motius.coarse compile measured.json replay.json --rig rig.json
python -m motius.coarse refine draft.json take.npz --checkpoint ema.pt --authored --literal-wrists
python -m motius.coarse.weak drafts.json train.npz --rig rig.json --literal-wrists
```

An input motion may contain just the named body joints. Here `--detail`
adds bend words. It does not invent missing finger labels. `draft.json`
contains one authored table and `drafts.json` maps keys to tables.
Refinement obtains the rig from the checkpoint. Use that same rig JSON
when compiling a collection of training drafts.

### Elbows and knees on the same pose clock

An optional `arcs` table controls bend direction around a shoulder-to-wrist
or hip-to-ankle line. It stays inside the program. The input to the flow
and the 73-joint skeleton are unchanged. The solver runs after the ordinary
contact projection. Two operations are available.

* `pose` describes the facing of the bend in the moving chest or pelvis
  frame. Use it for sampled motion or deliberate pose edits. It is a soft
  angular preference. A bad direction can change the pose.
* `change` transfers variation over time. Each chain discards its constant
  angular offset relative to the refiner, including the static part of a
  style. Use it when only the pattern of changes is meaningful. It needs
  at least two usable samples. An isolated pose calls for `pose`.

The optional table maps either name to a list of ordered rows
`[frame, left_elbow, right_elbow, left_knee, right_knee]`. Time is an
absolute zero-based 30 Hz frame index, including in a relative-clock pose
table. The same limb cannot use both operations. Code 255 leaves the
observation blank. A nearly straight, unobservable limb can use that code.
Each other word is an unsigned byte `64*axis + angle`. The axis is 0, 1
or 2 for body left, up or forward. Project that axis onto the plane normal
to the reach line and rotate it by `angle/64` turns about the directed
line, using the right-hand rule. Select the least parallel axis when
encoding captured poses. Four bytes per pose count the packed payload
only. Frame indices, names and JSON storage are extra.

```python
from motius.coarse.reference import materialize, compact, program, change_beat

# curves [T, 21 or 63], xyz [T, 73, 3] in metres in the same world.
# beats is a list of [frame, label] pairs including 0 and T-1.
rows = materialize(curves, beats, points=xyz, bounds=(.04, 8.))
doc = compact(rows)
edited = change_beat(doc, 1, elapsed=18)
take = program(edited)
```

Playback needs only the compiled document. Clock edits move the discrete
keys without interpolating integer codes. Gait replacement keeps upper
directions with the performance and lower directions with the gait.
Local bend points and authored elbow poles take precedence. A protected
upper-body edit skips this pass. The inverse kinematics preserve wrist
and ankle frames. Box and shaft clearance can reduce or cancel the change.
The contact checks cover joint centres and the supported rigid primitives
at integer frames. They do not provide a skin or continuous-time guarantee.

### Repair isolated stance errors after refinement

A short support may be out of reach after the ordinary projection. Set
`support_repair=0.095` on `refine` or `project` to allow up to 9.5 cm of
additional pelvis translation after that pass. The default is zero. This
option is for ordinary unbound motion on a horizontal floor. It skips
protected upper body or digit edits, explicit contacts and detail tracks,
and runs only with automatic supports, continuity, safety and floor checks
enabled and a soft weight strictly between zero and one.

The extra pass keeps the original stance targets. It checks every joint
centre and planted ankle after forward kinematics, including the frame
before and after each contact. If the budget is insufficient it leaves
the pose unchanged. In strict mode, an eligible repair with more than 1 mm
of remaining penetration or stance error raises `ValueError`. These are
checks at the motion frame rate. They do not certify skin clearance or
continuous motion between frames.

### Box contact and proportions

An optional `box` on a scene object gives its full XYZ dimensions in metres. The flat-palm solver supports one oriented box and one or two hand sockets at a time. Set the point on a face and the local wrist offset toward the plane. For example, for a level box of dimensions `[0.4,0.28,0.3]`, the left socket can use `point=[0.2,0,0]`, `grip=[0,0,0,1]` and `offset=[-0.018,0,0.075]`. Mirror the X coordinates for the right socket. An ordinary point binding alone supplies no prop volume. The scene operation preserves the entire carrier trajectory through temporal edits. It checks segment intersections, fingertip positions and floor clearance at sample times. It does not check continuous-time collision, force closure or skin geometry.

Use `edit.retarget(source, curves, program, original, target)` for a fixed world path. With explicit permission to translate the prop, add `movable=True, world_pins=[66]` to retain frame 66. The operation returns both the motion and the shared translation to apply to the prop. A box resting on the floor remains pinned there. An unreachable or colliding configuration fails strict export. Specifying a whole hand animation and a flat palm pose simultaneously raises an error.

For a two-handed box or shaft, `preserve_flexion=True` in `edit.retarget`
also tries to recover the original elbow bend using the clavicles. The
setting never grants permission to translate a prop. For a movable object,
put only the required world events in `world_pins`. Marking every frame of
a lift there fixes the entire path. All candidate poses use the same solved
prop path. The selection keeps one adjustment strength for the clip and
checks contact geometry, orientation, joint clearance, aggregate pose
change, angular speed and third differences of joint positions. It may
keep the initial solution or trade some clavicle rotation for closer elbow
angles. The checks compare clip statistics and cannot guarantee a closer
pose on each frame.

## Hand support on a horizontal floor

```bash
python -m motius.coarse compile draft.json contact.json --palm-support plant
python -m motius.coarse refine contact.json take.npz --authored --checkpoint adapted/ema.pt --bvh take.bvh
```

Use this opt-in conversion for a text author's hand supports on level ground. A hand relation such as `["Rhand",57,69]` must overlap a near-floor wrist path. A low hand alone never triggers a support. Existing scene bindings take precedence. `plant` holds one horizontal location throughout a compact span. `slide` follows the original horizontal path. Both attach a hand-local pad to the ground. Review the emitted `bindings` before assuming an event was identified. A physical tool or an elevated surface should supply an actual socket.

The program keeps the original editable tracks and inclusive frame numbers. Before denoising, the compiler adjusts translation and pitch for reach using the target bone lengths. This conversion can substantially change a physically impossible silhouette. After denoising, exact FK, hand orientation and finger clearance are checked on the sampled frames. The geometric proxy does not establish skin contact or dynamic balance.

Use the same coordinate convention in `weak` and `refine`. For legacy programs with a virtual handle above the hip midpoint, `--hip-drop` sets the vertical offset in metres. `--literal-wrists` preserves the corresponding wrist world positions. Palm supports use this conversion automatically. Export `Rig.as_dict()` as JSON for `weak --rig` when training with supported palms. The rig never becomes a conditioning token.

## Replay a text writer through the inference compiler

Use [native.py](native.py) when the deployed author writes independent JSON tracks.
It fixes the writer prompt, the conversion from its virtual hip handle, optional
palm policy, sampling chart and integrity checks. This prompt describes one
short shot at a time. Long programs can still be passed to the sampler directly.

For online generation, set `write` to a callable accepting a single string and
returning the unmodified response string in a fresh context. Supply a unique
writer ID for each model, decoding configuration and context policy.

For a row program with explicit toe pivots, push-off and landing guidance,
use `Recipe(writer_id, notation="footwork")` or `--notation footwork`.
This changes the text sent to the writer. The row grammar, units and
83-channel interface stay the same as `keyframes`. Use the same choice
for requests, bank compilation and deployment. Replaying a response under a
different prompt fails the request digest check. The bank receipt includes
the complete template digest, the clock and any stance calibration.
A new prompt needs a new distribution check on withheld captions, even
when both sets of rows can be decoded by the same compiler.

```python
from motius.coarse.native import Recipe

recipe = Recipe("my-writer-v1", repair=True)
animation, reply = recipe.run(caption, write, sampler, steps=8, seed=460)
animation.save("take.npz")
record = dict(reply, key=key, asset=asset, split="train", caption=caption)
```

For a writer that emits a mathematical minus sign before a digit, set
`normalize_minus=True` in the recipe and `--normalize-minus` when
building the bank. This opt-in conversion replaces U+2212 with ASCII
minus outside quoted strings. Quoted labels, the original response and
its digest stay unchanged. `numeric_minus_at` records zero-based character
offsets in the response. The JSON parser still rejects malformed numbers.
The option has its own recipe identity and is independent of array repair.

For a large offline job, start from a JSONL file with a unique motion key, source
asset ID, split and caption in every row. Use the same caption selection rule
as the intended deployment. For each job send **only** the prompt to the writer.
Keep the other fields locally. Add the raw reply as `response` and the SHA-256
of its UTF-8 bytes as `response_sha`. Keep unsuccessful attempts separately.
The following commands generate requests and validate completed replies locally.

```bash
python -m motius.coarse.native requests captions.jsonl requests.jsonl --writer my-writer-v1
python -m motius.coarse.native build replies.jsonl native-train --writer my-writer-v1 --repair-array --rig rig.json --index local/index.json
```

The index checks each key and its asset against the requested split. Use
`Rig.as_dict()` to write the output skeleton as JSON. If support on a flat floor
is part of the writer contract, set the same `palms` mode on the recipe and
`--palm-support` on the build command. Each bank contains the editable programs,
a receipt with digests, and a contiguous observation array. The train archive
can go directly into `--drafts`. Repeated draws use separate banks. The draft
loader rejects non-training splits marked in such an archive.

A byte match establishes that the same program gives the same observations.
It cannot establish that different authors or prompt populations give the
same distribution. Recheck the input population after changing the author,
prompt, support policy or caption mix. The response digests detect accidental
edits. Retain provider records to verify the actual writer identity.

## Optional tempo for untimed captions

Only enable a `CaptionClock` when total duration is left to the writer.
User timing, audio, film, existing clips and scene clocks have their own
timestamps. Use `retime` with explicit correspondences to edit those.
The free clock leaves author JSON with objects, bindings, explicit
`events` or fingers unchanged.

A text index built from the training split can give a prior on log duration.
The search must be the same at training and inference. For a paired study,
exclude the source assets and duplicate captions before computing the
prior. Freeze the resulting reference corpus and identify the index and
search policy together. Supply up to 32 hits from distinct assets in
descending similarity order.

```python
from motius.coarse.captions import Proposals
from motius.coarse.native import Recipe
from motius.coarse.tempo import CaptionClock

index = Proposals("reference/captions")


def neighbors(caption):
    for score, item in next(index.search([caption], top=32)):
        yield score, item["frames"]


clock = CaptionClock("reference-split-v1/lexical-32", neighbors)
recipe = Recipe("my-writer-v1", clock=clock)
```

Pass this recipe to both `native.build` and `recipe.run`. The prior proposes
one total duration. A minimum interval is computed from the rendered root,
body and four extremities. Integer isotonic regression moves the ordered
union of all knots, including phase and support boundaries. Coincidences
and every key value survive. The compiler rechecks interpolated peak speeds,
tries longer durations if necessary and can retain the original clock.
The default rate budgets are 4 m/s for the root, 12 rad/s for the norm
of the six authored angular rates, 10 m/s for wrists and 9 m/s for ankles.
The original peak is permitted when higher. This bounds the change in the
authored curves before the contact solve. It does not bound all local
joint velocities of the generated pose. The refiner receives only the
resulting tracks.

If the recipe also infers palm supports, it detects them once on the
original clock. Each accepted plant retains its world target and orientation.
A slide samples its original path at the inverse time map, including both
endpoints. A support spans at least three frames, even if this requires a
longer clip. This rule can adjust nearby intervals after the rate check.
Review the final velocities for very short contacts. Rebuild older banks
when using both options because their recipe fingerprint has changed.

## Replaying a phrase over a long timeline

For an online performance, pass `recurrence=0.95` to `Sampler.stream` or
`Sampler.generate` with `mode="cached"`. The same option is available as
`--recurrence` on the refine and long_eval commands. The default is zero.
Use it when repeatedly rendering a control phrase should reproduce the
same choices on underdetermined joints. Leave it off to sample new choices
on each visit. Short inputs up to one window are unaffected.

A bounded memory compares standardized controls at the current frame and
two causal lags of 4 and 12 frames. A similar phrase can borrow a Gaussian
draw from an earlier occurrence at the same patch phase. A closer occurrence
inside the active window can veto a poor phase match. The comparison reads
only the skeleton controls. It stores no poses, text features or style codes.
The mixture uses a similarity-dependent correlation capped by the specified
strength. Each slot has a cooldown of one full window. With independent
Gaussian inputs this preserves the input noise law inside each individual
window. Samples in disjoint windows may be correlated, and the generated
prefix can carry information from earlier windows.

When supplying explicit noise, provide independent draws for new frames
before this operation. Repeated overlap frames are taken from the cache.
The cache holds at most eight windows of draws and control descriptors.
The matching pass runs on the CPU and adds a transfer per chunk on CUDA.
A phrase can be evicted, and a change in timing can weaken its match.
This option gives neither a pose lock nor a fixed style for unrelated
movements. Author critical changes in the tracks themselves.

## Adaptation on generated histories

Use `--roll-steps 4` during adaptation to sample intermediate states along
the current model's Euler path for text drafts. The frozen reference and
the trainable prediction see the same noisy state. Only the last prediction
gets gradients. The default uses a straight chord to the reference model's
first endpoint. The native objective supervises the program coordinates
and keeps a soft prior on other degrees of freedom.

For long sequences, add `--stream-batch 32 --stream-overlap 48` to a paired
or mixed run with a 128-frame training window and at least 32 paired draws.
This replaces 32 draws inside the existing batch. Draw up to 208 frames from
one recording. If the crop extends past frame 127, roll the model on its
first 128 controls, then train the next window starting at frame 80. Short
examples still supervise all valid frames. For each eligible example, sample
one of two boundary conditions with equal probability.

* Mark the last 48 generated poses as the clean prefix of the next window.
* Reuse the first 24 frames of that overlap at the sampled flow time without
  a clean flag. The rest of the window receives ordinary flow supervision.

Both cases exclude the carried frames from endpoint regression. Derivatives
cross the seam using the previous generated endpoint, including its error.
The model can attend to the complete current window of controls. There is no
access to later windows when denoising its predecessor. This trains a single
rollover. It does not simulate full sequences during training or distill a
causal network. Use a pretrained flow and keep the rollout configuration
fixed across an interrupted run. Training with the native draft bank alone
allows the first option `--roll-steps` but has no paired history loss.

### Training on two executions of one program

Use this option when a change to pelvic height or travel modifies the
stance but leaves the authored upper tracks intact. Prepare two draft
banks with the same ordered take IDs, frame counts, torso channels,
yaw-local wrists, elbow tracks, head and hand directions. The loader
subtracts the pelvis velocity from the wrist velocities before checking
these tracks. Keep one sampling coordinate system across the pair.

Add the following options to the mixed training command.

```bash
--drafts local/lower-edit/train.npz --secondary-drafts local/original/train.npz \
--secondary-fraction 0.5 --draft-batch 24 --couple-upper 0.65
```

The batch contains 12 pairs. Both executions share the row, crop,
initial Gaussian draw and flow time. Later integration states are free to
diverge. The loss compares heading-relative positions, frame differences
and rotations on body joints 1 through 15 inclusive. It never compares
world translation, leg motion or digits. The coefficient is a training
choice. Set it to zero for a common-noise control or omit the option
for independent draws. This mode requires an even batch and is
incompatible with `--alignment`. Keep the setting and both banks fixed
when resuming. Inference uses the ordinary single program. Use the
explicit upper-body edit for exact preservation.

## Floor loss for generated programs

For drafts authored against a level floor at world y = 0, set a positive
`--ground` weight to penalize points below that plane during adaptation.
Regenerate all draft banks with `native build` or `weak` before enabling
this loss. The observations stay at 83 channels. The bank also records
the original hip height and world up in the sampling coordinates. These
four values are used only to evaluate the loss. This matters in rolls,
where a temporary coordinate change can also raise the sampling root.

Each frame contributes the largest smoothed penetration of its 24 body
joints plus the mean over them, in metres. The 2 mm clearance margin
has no effect on points above it. No frame is required to touch the
floor. The final contact solve still checks independent constraints.
Only enable the loss when a fixed flat ground is meaningful.
## Match local tempo to a caption

A `MotionClock` chooses total duration and the spacing of individual pose
keys. Use it for a free performance. Run the same clock and support compiler
when building the training archive and at inference. Disable it for user
timestamps, music, video and existing motion. The single-actor recipe keeps
explicit objects, events, fingers and bindings on their supplied timeline.
A pose label or a focus key denotes relative timing. It moves with its pose.

Fit the clock using two distinct sources of supervision.

1. Collect `motion_stats(world, xyz)` for each training clip in the 24-joint
   body order at 30 Hz. Use metres, world rotation matrices and positions.
   Filter held-out assets and duplicate evaluation captions before fitting.
   Each batch supplies text, frozen text embeddings and integer indices into
   the stats matrix. Multiple captions can refer to the same clip.
2. Run the reference sampler on training prompts. For each output, pair
   its own executed controls with the statistics of its own sampled motion.
   This fits a small regression from geometry to expected dynamics. No
   alignment to the original clip is needed. Keep prompts from the same
   asset together when validating this calibration.

```python
from pathlib import Path
import numpy as np
from motius.coarse.dynamics import fit_proxy
from motius.coarse.timing import TimingPrior

folder = Path("clock-v2")
folder.mkdir()
prior = TimingPrior.fit(targets, batches)
prior.save(folder / "prior.npz")
np.save(folder / "proxy.npy", fit_proxy(generated_pairs), allow_pickle=False)
```

At inference, the encoder and its preprocessing must match the fit. Use a
stable identifier that also covers the numeric precision and training
corpus. For a large offline job, the same callable can read frozen vectors
from an immutable caption cache. The clock records the coefficient and
proxy digests in the recipe.

```python
from motius.coarse.language import Encoder
from motius.coarse.native import Recipe

encoder = Encoder(encoder_path, device="cpu")
clock = TimingPrior.load(folder / "prior.npz").clock(
    encoder_id, encoder.embed, np.load(folder / "proxy.npy", allow_pickle=False)
)
recipe = Recipe(
    writer_id, palms="plant", repair=True, clock=clock, notation="keyframes"
)
animation, response = recipe.run(caption, write, sampler, steps=8, seed=460)
```

Generate requests using `--notation keyframes`. Build the replay bank with
the same author settings and encoder.

```bash
python -m motius.coarse.native build replies.jsonl train-clock \
  --writer "$WRITER_ID" --notation keyframes --repair-array --palm-support plant \
  --rig rig.json --index local/index.json --free-clock clock-v2 \
  --text-encoder "$ENCODER_PATH" --text-device cpu --encoder-id "$ENCODER_ID"
```

The search evaluates rendered curves, includes the original timeline and
tries small integer changes around the proposed time of each key. A dynamic
program trades changes in speed against accelerations, subject to the order
of all keys and the required length of supports. If a rendered interval
exceeds the rate budget, the compiler tries to expand it. For infeasible
proposals the result can still violate the budget. Audit peak rates with
`tempo.rates` and check the final FK residuals. The clock has no access to
the paired performance during inference. It estimates typical dynamics,
so different plausible takes can still have different durations.

### Optional adjustment for crouched writer drafts

Fit the standing posture correction once on a **training** bank built without
`--stance`. Use the same prepared motion index and skeleton as the bank.

```bash
python -m motius.coarse.posture train-clock local/index.json posture.json --limit 1000 --seed 42
```

The command checks bank hashes, replays each sampled program, rejects held-out
assets, and verifies the selected shards before reconstructing the reference
population. It prints the index, bank receipt, selection and output hashes.
Retain this output with the training log. The two populations share assets for
coverage. Their timelines need no alignment. Each eligible clip has equal mass.

Build a second bank at a new path with `--stance posture.json` added to the
original `native build` command. Use the same serialized map at inference.

```python
from dataclasses import replace
from motius.coarse.stance import StanceMap

calibrated = replace(recipe, stance=StanceMap.load("posture.json"))
```

This option changes only pelvis height before leveling and computing the
83-channel conditioning sequence. It limits lift by the reach of both legs,
smooths the implied knee angles and freezes frames with explicit bindings
or detail tracks. Ankle positions, local wrist tracks and authored times
remain intact. Raising the pelvis also raises unbound wrists in world space.
Use explicit bindings for hand contact. Review intentional crouches, arm
tracking, foot slip and posture on independent clips before enabling the
map for a new writer or motion population. The command does not learn which
clips should look tired or move with a low stance.

## Overlap checkpoint writes with training

Pass `--async-save` to `motius.coarse.train` on hosts with sufficient free
RAM for a full resume snapshot. Rank zero makes a frozen CPU copy of the
parameters, EMA, optimizer, optional teacher and RNG states. A single worker
publishes it while later steps run. The next checkpoint and training exit
wait for completion and propagate write errors. Each file is published
atomically. A read-only archived step can share an inode with the latest
EMA until the next atomic replacement. Resume from the self-contained
`resume.pt`. Always write derived weights to a separate filename.

## Exact elapsed time, prop events and unbound edits

Use an explicit frame clock for a specified duration. At 30 fps a four-second
clip starts at frame 0 and ends at frame 120, so both endpoints give 121
samples. The writer emits strictly increasing integer frame numbers in
`keys`. The compiler checks every row, then converts to the same pose
timeline used by `keyframes`. The offline builder accepts
`--notation fixed --elapsed 120` in both `requests` and `build`.
The elapsed value belongs to the request digest and the bank recipe.
For a legacy array of relative times, `fixed.recover` is a separate
migration tool. It returns a conversion label. No recovery is implicit
for the absolute clock.

```python
from motius.coarse.native import Recipe

cfg = Recipe(
    writer_id,
    notation="fixed",
    elapsed=120,
    palms="plant",
    annotator=event_writer_id,
)
take, log = cfg.run(caption, write, sampler, annotate=write_events, seed=73, steps=8)
take.final.check()
```

The optional event callback receives the caption and the pose rows with
their accumulated timestamps and expanded hand coordinates. Supply a
function that returns a JSON string. For a bank, add `annotator`,
`annotation`, `annotation_request_sha` and `annotation_response_sha`
to each response record. Compute the prompt with
`cfg.annotation_request(caption, response)` and use the same annotator
identifier with `build --annotator`. Omit the callback and identifier to
use a single pass. An empty JSON object requests no special handling.

* A `pulse` specifies zero-based row indices of stroke boundaries and the
  total elapsed frames between the first and last boundary. Subdivisions
  use integer frames. A simultaneous fixed total reallocates time outside
  the pulse. Incompatible event counts and endpoints raise an error.
  The default meter also checks alternating unbound wrists and adds
  up to four keys around a turning point. The edited component is the
  dominant reversing axis in the pelvis heading frame. The requested
  turn poses stay fixed. Short, ambiguous and geometrically inconsistent
  gestures can keep the original wrist path. The extra keys are stored
  in the editable program. Set `meter=False` to keep the original
  subdivision ratios and disable this adjustment. Measure the executed
  extremum after refinement when checking time precision. A wrist turn
  need not coincide with the tip of a held tool.
* A `box` specifies two grip rows and three side lengths in centimetres.
  A `bar` specifies a length and head radius in centimetres, which hand
  is closer to the head, and the rows bounding the impact. The program
  stores a shared rigid trajectory, offsets and socket orientations in
  metres. The compiler derives these from the draft for a new prop.
  For a supplied world trajectory, bind the actual object directly with
  `interaction.scene`.
* The network always receives `condition(staged)` with shape `[T,83]`.
  Edited timings, world attachments and hand paths change executed motion.
  Exact grip, foot and geometry requirements are also checked in the
  projection stage. Evaluate the raw model and the projected result
  separately. The box uses joint segments and the tool uses skeletal
  capsules. The shaft test excludes the gripping hands and distal
  forearms. These checks do not certify skin, clothing, dynamics or
  unobserved weapon contacts.

`edit.replace_gait(attack, walk)` copies root translation and both foot
tracks between independent, unbound core programs with equal clocks and
interpolation charts. It retains the upper tracks and returns a new
program that can be edited again. Refining it leaves room for the upper
body to change. For literal preservation of the original upper pose, call
`edit.walk_edit` with the original local rotations and `rotate_path=False`.
The latter copies all 63 upper joints and compensates the legs.

`edit.retarget` takes a projected performance, its executed curves, the
program and two Vicon73 rigs. By default every bound world trajectory
stays fixed. With `movable=True`, a shared displacement can follow the
new body between protected frames. Add explicit frame indices to
`world_pins` to protect additional positions. The returned displacement
must also be applied when displaying the object. The ground, the original
contact clock and fixed pins constrain the correction. If a binding cannot
be reached within the correction budgets, strict mode rejects it.

For mixed training, `--coherence` adds an optional loss on third differences
of unobserved joint motion. A regression fitted on paired training crops
accounts for the contribution of the commanded trunk axes and endpoints.
This leaves deliberate rapid motion available to the refiner. It requires
paired examples and text drafts, adds no learned inputs at inference, and
defaults to zero.

### Preserving the arm pose on a different body

For a box or a shaft, call `result, delta = retarget(source, curves, program,
rig, target, movable=True, world_pins=[pickup, drop])` only when the object
may translate between authored events. Apply `delta[t]` in metres to the
object and all its markers exactly once. Rotation and time stay fixed. In a
fixed scene omit `movable`. Height normalization alone does not correct
changes of arm reach, shoulder width or leg length.

For a movable carrier the compiler compares entire plays. It first checks
grips, support and clearance. It may retain a fixed path if this improves
both the arm and elbow angles. A banded third-difference solve on the
translation correction proposes a smoother alternative. It must preserve
arm angles, angular step limits, third differences and the displacement
budget relative to the incumbent. The checks concern skeletal proxies and
do not certify character-mesh collision. Use the returned world positions to
review the unpinned object path before integrating with scene geometry.

## Unaligned training and optional playback adjustments

For a measured clip and a second performance of the same caption, the two
timelines can have different lengths and event phases. With a mixed bank of
measurements and drafts, add `--articulation 0.02` to the training command to
compare angular motion over lags of 1, 5 and 12 frames. The training keys must
identify the same source asset on both sides. Use at least 14 frames per crop.
For the negative control, add `--shuffle-references` with the same seed.
This changes the matching within each source and keeps the sampling order.
The loss omits end rotations supplied by the program. With paired leg edits,
the changed feet of the edited take are excluded. No per-frame pose target
is generated for a caption-only performance.

Use the following command with a timed program and previously fitted priors.

```bash
python -m motius.coarse refine program.json output.npz \
  --authored --literal-wrists --stance posture.json \
  --checkpoint ema.pt --steps 8 --seed 460 --window 128 --overlap 48 \
  --reach --turn-prior turns.npz --bvh output.bvh --metrics metrics.json
```

The optional switches are independent.

* `--stance` applies the training-set height map before sampling. Pass the
  same map used by the author data compiler.
* `--reach` adjusts the spine and arm rotations if a free wrist misses its
  target by more than 21 mm on core tracks. The root and lower body stay
  fixed. The banded solve checks the full skeleton for ground clearance,
  contact, wrist error and motion smoothness before accepting a change.
  It can retain a residual on an unreachable free wrist.
* `--reach-all` extends `--reach` to swings and large remaining wrist errors.
  Use `reach="all"` through the Python API. It checks free endpoints above
  30 mm on bounded intervals after any turn calibration. The root trajectory,
  prescribed contacts, global end orientations and finger local rotations
  stay fixed. Changes must preserve clearance and pass the end error, speed,
  acceleration and jerk checks. Head motion from both reach passes is capped
  at 60 mm. The result can retain a nonzero free-end residual. Use `--reach`
  to keep lower-body rotations unchanged by this step.
* `--turn-prior` estimates the turning amplitude of the head, wrists and
  ankles from the generated pose. It preserves the controlled joint centers,
  authored orientation tracks, bound ends and stance intervals. It can
  change free rotations and the positions of their descendants. The
  amplitude estimate is clip-wide, so apply it after an offline rollout.
* For an upper-body lock, keyed fingers or rigid props, the respective
  task solvers take precedence. The playback switches are off by default.

For a new dataset, call `TurnPrior.fit(rows)` in `motius.coarse.turns`.
Each row contains generated body-local rotation matrices `[T,24,3,3]`,
executed authored curves `[T,63]`, reference amplitudes `[3,5]`, and a
boolean exclusion array `[5]`. Compute amplitudes from the original take
in its own time with `powers(_anchors(reference_local))`. For the exclusion
array use `guard_mask(curves, program, positions73)`. The order of the last
axis is head, right hand, left hand, right foot, left foot. Split by asset
before fitting and save with `prior.save("turns.npz")`. For packed arrays
the equivalent command is `python -m motius.coarse.turns training.npz turns.npz`.
The archive has unique `asset` IDs, frame counts `size`, concatenated
`body` local rotations in 6D, `curves` with at least the 21 core channels,
and per-asset `label` and `guard` arrays. The model weights and calibration
files are separate from the repository.

### A timed prop in one free hand

An authored wrist path determines the hand centre. A rigid extension of
that hand can still reverse early or late. For a held tool, name the
unbound wrist, the turn clock and one axis in the pelvis heading frame.
The tool socket and envelope are specified by the application.

```python
from motius.coarse.handheld import swing

# animation is the refined Animation. turns lists the start and the
# successive reversals, in frames. Pass the clock after all retiming.
s = swing(
    animation.program, animation.final.local, animation.final.root,
    animation.rig, "Rhand", turns, yaw=animation.curves[:, 3],
    axis=0, forward=0.61, tail=0.105, radius=0.015, envelope=0.021,
)
# Export s.local with animation.final.root. Draw from s.butt to s.tip.
```

The blade or rod stays in the hand for the entire clip. Use this before
copying or locking a layer that includes the selected wrist or fingers.
An explicit orientation track or hand binding prevents the operation.
The solver changes one wrist rotation and closes that hand around the
cylinder. It preserves the wrist centre, other local channels and all
turn times. The rotation budget and handle slant are in radians. The
solver constrains one component of the tool tip at each interior turn.
It can reject an infeasible angular range, a lost grip or a collision.

`clearance` is the smallest measured distance in metres to skeletal
capsules and the floor, sampled at quarter frames using local rotation
interpolation. `contact_error` is the greatest absolute nearest-segment
gap among the five digits and the cylindrical handle. These are proxies.
A timed turn alone provides no world-space impact constraint. Use world
bindings for external fixtures.

### World-space targets during a timed swing

For a transient crossing supply a fixed XYZ point or one point per stroke.
The midpoint of each pair of turns sets the default contact frame, rounded
down. Pass `hits` to move those times within their strokes.

```python
from motius.coarse.impact import strike

result = strike(
    animation.program, animation.final.local, animation.final.root,
    animation.rig, "Rhand", turns, targets=[0.0, 2.08, 0.8],
    yaw=animation.curves[:, 3], guard=0.10, forward=0.61,
    wrist_slack=0.035, elbow_slack=0.060,
)
# Export result.swing.local with animation.final.root.
print(result.frames, result.intersections, result.errors)
```

Use a target in the world frame of the refined and retargeted character.
The example coordinates are specific to a jump. A target must meet the
finite blade centre line between `guard` and `forward` metres along the
wrist socket. An unreachable target or an incompatible lock raises
`ValueError`. The default socket slant is 45 degrees. Compare with
`swing(..., slant=np.pi / 4)` to use the same handle in both modes.

Only the active arm, wrist and digits may change. The wrist position
stays fixed at the turns. Set both slack values to zero to preserve the
elbow and wrist positions throughout. Apply this operation before copying
any layer that contains the active arm. The returned errors measure
contact after skeletal forward kinematics. A point intersection does not
simulate material resistance, impact impulses or continuous collision
against a solid object.

For an edited performance, run `lock_arm` on unbound body motion first.
Solve `strike` on the transferred arm. It never edits the support foot or
opposite hand. If the first wrist trajectory is rejected, the solver
jointly adjusts the pole angle, arm twists and wrist while maintaining
each hit on the ray through its target. Geometric budgets and final
checks apply to both attempts. Infeasible radii report a necessary
displacement in millimetres. The solver never changes supplied times or
increases the budget automatically.

`result.swing.clearance` is the original quarter-frame sampled gap in
metres. `result.separation.lower` is a conservative lower bound over
whole intervals. `result.separation.sampled` records the smallest gap
seen by the adaptive check. It assumes linear root translation and
shortest-arc local rotations after rounding onto SO(3). The bound uses
the sum of ancestor angular speeds times each downstream bone length.
Only intervals where that estimate cannot rule out a collision are
subdivided. Intersections and unresolved intervals raise `ValueError`.
The proxies include the finite shaft against body capsules, the opposite
hand, a portion of the gripping forearm and the floor. They also check
the height of the gripping digits. Skin geometry, body self-collisions
and a different interpolation in an external player need separate tests.

### Change the number of strokes in one arm

Use `Recipe(writer_id, notation="timed", annotator=clock_id)` for a
keyframe response followed by an independent read of the caption and the
draft. A single `pulse` annotation refers to keyframe rows. The clock is in
elapsed frames. One stroke goes from one extreme to the next. A round
trip counts twice. Check this convention in the annotation before edits.
An empty annotation follows the ordinary keyframe path.

Given the decoded motion object `draft` and the decoded annotation `cue`,
make both performances on the same clock, before attaching an object.

```python
from dataclasses import replace
from motius.coarse.api import refine
from motius.coarse.arm_layer import lock_arm
from motius.coarse.pulse_edit import compile_phrase, confirm

def play(edit):
    take = refine(sampler, edit.program, **recipe.options, seed=73, steps=8)
    return replace(take, final=confirm(edit, take.final, take.rig))

before = compile_phrase(draft, cue, extend=True)
after = compile_phrase(draft, cue, count=5, first=-1, extend=True)
source = play(before)
donor = play(after)
result = lock_arm(after, source, donor)
result.final.check()
```

For an existing unbound seven-track program, call `phrase(program, turns)`
instead. Supply at least four reversal frames, spaced by three or more
frames. The optional first direction is the sign on the detected local
axis. With `extend=True`, the compiler can add entry and exit frames.
It derives both margins from the original clock. Add `edit.offset` to
original frame numbers. Leave extension off when duration is fixed.

The transfer preserves the root and every source local rotation outside
the edited clavicle, arm and digits. Read the edited performance from
`result.final`. The raw sample and input curves still describe the donor.
Wrist locations are soft because the source torso can put a donor wrist
outside reach. Timing checks use final forward kinematics. They check
local reversals and do not detect every possible extra stroke. This
operation requires a free wrist and matching rigs. Validate blade motion
and collisions separately after adding a tool.

### Optional finger readout

```bash
python -m motius.coarse refine draft.json take.bvh --authored \
  --checkpoint ema.pt --hand-head finger_arc.pt --steps 8
```

In Python use `Sampler.load("ema.pt", hand_head="finger_arc.pt")`. The
adapter declares its base checkpoint SHA-256, joint order and filter
weights. Loading fails for a different base, rig order or tensor layout.
Keep both files together. Omit the option for the original sampler.

The adapted branch predicts all 49 extra local rotations. It receives
the body features in one direction. Its temporal filter operates only
on the nonterminal finger joints. For a 6D local rotation x and centered
box averages over 3 and 15 frames, the filter projects
`x + smooth * (avg3 - x) + boost * (avg3 - avg15)` back to SO(3).
At the ends of the sequence, only available frames enter an average.
Streaming retains seven neighboring frames on each side and waits for
a complete output block before releasing it. Flush the iterator at the
end of a take.

The high-level `refine` call shares one transformer pass between the
original and adapted readouts at each denoising step. Both start from the
same extra-joint noise and follow independent updates. Only the original
readout enters the body and scene solve. The adapted readout can then
change the nonterminal finger joints, with the solved wrists held fixed.
Explicit finger keys, contact intervals and the reach envelope around
boxes and shafts take priority. The adapter blends back over seven
frames next to protected intervals. A side retains the original solve if
the new digits cannot clear the floor.

`Sampler.generate` and `Sampler.stream` return the raw adapted sample.
For a custom solver use `adapted, reference = sampler.generate_pair(c)`
on executed and staged curves, with the same sampling options as
`generate`. Running the full-body projector directly on adapted raw
samples can move a free wrist or the torso near the floor. Use
`refine` for preservation of the original body solve. The finger readout
does not synthesize facial channels.

### Reuse an upper performance while changing locomotion

Use two programs with the same frame clock. Keep the originals to edit their
key poses later. The composite evaluates the nonlinear shift at the first
spine joint on every frame, at 30 Hz. The walk supplies the path, heading,
pelvis, leg controls and any foot bindings. The performance supplies chest
and arm movement. The compiler rejects conflicting bindings.

```python
from motius.coarse.inherit import add_upper, lock_performance, replace_gait

# performance and walk are Programs. source_local is a solved [T, 73, 3, 3] take.
edited = replace_gait(performance, walk, rig)
cued = add_upper(edited, performance.execute(), source_local, rig)
```

Refine `cued` as a normal program. It adds sparse elbow positions, head axes
and wrist axes measured from the source take in the new frame. It leaves
existing detail and poles intact. The default tolerances of 15 mm and 7.5
degrees bound the interpolated controls on the frame grid. They give no
bound on the motion predicted by the model. The same controls can come
from a first pass through the model when there is no measured source.

For a request to keep the realized upper pose exactly, refine the locomotion
first. Supply the resulting local rotations as `gait_local`.

```python
take = lock_performance(source_local, gait_local, edited, rig, share=0.5)
take.check()
```

This preserves the upper pose relative to the first spine joint in the new
heading. World wrist positions can change. The share parameter admits a
fraction of the source pelvis pitch and roll before the foot solve. Use zero
to retain the gait pelvis. A wrist bound to the scene conflicts with a fully
locked upper layer. Free an arm or update the binding explicitly first.

### Check a writer reply before compiling it

`motius.coarse.keyfix.canonical_rows(text)` is optional. It accepts bare
English integer words in array value positions and one missing repeat cell
in a later row if all valid insertions yield the same row. It returns the
reply and an edit log. Ambiguous tables raise an error. Keep the original
reply and log, run the ordinary compiler and check scene feasibility after
this step. Track first-pass success separately when measuring writers.

### Train on generated histories and independent writer programs

Keep the measured motion paired with its own controls. Supply independent
authored controls separately in `--drafts`. There is no framewise pose label
for a text-only program. These options use the same model and input fields
during deployment. All are optional.

Example additional flags for a pretrained model with 128 frames per crop
and a local batch of 32 paired clips

```sh
--roll-steps 3 --stream-batch 8 --stream-overlap 48 --expose 12 \
--drafts train.npz --draft-batch 8 --couple-time 0.65
```

* Streaming replay generates a preceding window for up to eight paired
  examples. It conditions the next window on the generated overlap.
* `--expose` selects the last twelve ordinary paired crops in this example.
  A detached rollout from the original noise supplies the body input at the
  sampled flow time. The correction fades between 0.70 and 0.90. Clean
  targets, known frames, padding and finger channels stay unchanged.
* With `--couple-time`, each half of the weak batch samples valid windows
  from the same bank. On a long draft the partner start is a permutation
  within blocks of at most 81 starts in this example. Shared absolute frames
  share noise. A consistency loss compares body positions, velocities and
  rotations only where distinct windows overlap. A short clip gets another
  draw from the short population. Self-pairs receive no overlap loss.
  A zero coefficient keeps paired sampling for a controlled ablation.
  Omit the flag to draw independent drafts.

Temporal pairing requires one draft bank, an even draft batch and a
positive overlap shorter than a window. Train upper-layer pairing,
alignment and reference articulation in separate runs. The checkpoint
records the rollout and exposure settings with the training inputs.

### Repeating a gesture after a long interval

Pass `--mode cached --window 128 --overlap 48 --steps 2 --recurrence 0.989 --noise-memory archive`
to couple noise on remote returns of the same coarse movement. In Python
use the same arguments with underscores in `Sampler.generate` or
`Sampler.stream`. The default memory is `recent`. A recurrence of zero
disables noise sharing and window alignment.

For each new frame, the archive quantizes standardized controls at the
current frame and 4 and 12 frames in the past. It searches up to 48
windows of recent descriptors. A sufficiently close match can reuse a
seeded Gaussian component. An identical quantized descriptor can also
regenerate an address after it leaves the ring. The address is unavailable
for the next window minus one frame, so overlapping windows retain
independent noise within each window. Similar matches mix in additional
independent noise. The archive stores no predicted joint poses.

With `--mode cached --noise-memory aligned` and the same nonzero
recurrence, the sampler also shifts window boundaries when a phrase
returns at a different time. A consensus of at least 28 of the last 48
addresses can shorten the next stride. An address reused within two
windows abstains on that occurrence and its next match. This avoids
using a held pose as a timing cue. The sampler reads no future window,
retains the same 24-frame blend and never revises committed frames.
Window positions can change, so streaming clients should concatenate
the returned blocks without assuming a fixed block size. These counts
assume a 128-frame window and 48 frames of overlap. Custom schedules
require at least four frames of overlap and at most half a window.

Use the same seed and policy when replaying a stream. If supplying
independent noise explicitly, keep the seed as well. The address generator
uses it separately. Increasing recurrence favors consistency of a
repeated phrase. It cannot infer a character style missing from the
program. Explicit grips and contacts still use the geometry solver.

### Check motion between keyframes

Use `motius.coarse.swept.Motion` on the final local joint rotations
as 3×3 matrices and the world root in metres. For an exported
animation, check the rotations and root read back from the file.

```python
from motius.coarse.swept import Motion
from motius.coarse.surface import geometry

path = Motion(rig, local, root)
self_gap = path.self_clearance()
floor_gap = path.floor()
box = geometry(program)
if box is not None:
    prop_gap = path.box(box.center, box.rotation, box.extent)
```

Lengths are in metres. A `Gap` provides a conservative `lower` bound over
all intervals. `clear` requires this bound to exceed the requested tolerance.
A sampled negative gap has a `witness` with a possibly fractional frame and
one or two child indices. If both `clear` and `penetrates` are false, the
test is inconclusive. Increasing `depth` can help for a near miss.
Observations are for diagnosis. Subdivision stops when a witness is found
or separation has been certified.

The default self test covers 1,563 pairs of segments in the Vicon73 order.
`pairs()` returns the exact list. Each row names the two child joints.
`radii()` gives the default ball radii of a reference adult. Override
`radius` for a different body or use a custom `query` to restrict the
pairs. Each segment is the convex hull of its endpoint balls. The floor
test uses joint centres. The tests omit skin, within-hand contacts,
support forces and other pairs outside the specified list.

For a constant local marker offset, call
`path.markers(joint_ids, active, goals, offset=offset)` with a list of K
indices, a boolean mask of shape [T,K], world goals [T,K,3] and local
offsets [K,3]. The result contains per-marker sample errors in `knots`,
the largest measured errors in `observed`, conservative error bounds in
`upper` and the number of continuous `intervals`. Only consecutive active
samples form a constrained interval. A single active sample contributes its
own error. Check the interval count before interpreting a zero bound.

All bounds apply to local shortest-arc interpolation and linear root,
marker-goal and box-centre translation. A rotating box follows its own
shortest arc. The box track must have the same time samples as the motion.
Resample both together if their rates differ. Euler-channel interpolation
can follow a different path. If a contact should follow a rotating socket
exactly, the linear world goal is only its chord.

### Estimate travel before writing a program

`motius.coarse.travel` estimates horizontal ankle excursion, support changes,
turning and related statistics from the words in a caption. It inserts a
rough range or a suggestion about foot placement into the writer's request.
The prompt says to follow the caption in case of disagreement. A suggestion
is not a constraint on execution. The network still receives 83 condition
channels. The writer receives no paired clip, rig, asset identifier or
measured duration.

Measure full 30 Hz training clips with `travel.measure(curves)` before
cropping or augmenting them. The input is the executed 21- or 63-channel
track in metres and radians. Horizontal excursion is the greater of the
two ankles' maximum horizontal displacements from their respective initial
locations. Fit once on training assets. Keep a disjoint training subset
for calibration and separate validation and test assets for evaluation.

```python
from motius.coarse.travel import TravelPrior
from motius.coarse.native import Recipe

# batches yields (captions, frozen_embeddings, integer_indices_into_targets).
# targets is [N, len(travel.FIELDS)]. calibration is a boolean vector of length N.
prior = TravelPrior.fit(targets, assets, calibration, batches)
prior.save("travel.npz")
travel = prior.bind(encoder_id, encoder.embed)
recipe = Recipe(writer_id, notation="keyframes", travel=travel)
prompt = recipe.prompt(caption)
```

To reproduce a bank, keep the writer and decoding settings, prompt version,
encoder weights, tokenization, precision, prior and compiler options fixed.
For exact replay a caption keyed lookup can implement the same batch
embedding interface. Use `--notation keyframes --travel-prior travel.npz
--text-encoder ENCODER_PATH --encoder-id ENCODER_ID` on both `native
requests` and `native build`. The builder recomputes the prompt before
verifying the logged request and reply hashes. An optional free clock
uses the same text encoder. The two priors have separate weights.

### Recover malformed pose rows explicitly

By default a malformed row fails compilation. To inspect an elapsed-frame
response with the recovery convention, pass `recover_rows=True` to
`Recipe` or `--recover-rows` to `native build`. Call
`data, array_offset, edits = recipe.parse(response)` before execution to
review the edits. The bank records them under `row_edits` without changing
the logged reply. Recovery can convert individual unquoted English
integer words in pose vectors, remove an empty ninth column and insert a
repeat when the column widths determine a unique reconstruction. A trailing
repeat after four literal vectors can extend over both ankles. This last
convention assumes that both feet stay where they were at the preceding
key. It can change the intended action. Keep first-pass and recovered
success rates separate.

The second revision of `--recover-rows` also handles an extra repeat sign
at a stepping ankle. The hip, torso and both wrist vectors must be literal.
The row must provide one ankle vector and two adjacent repeats. The next
row must explicitly repeat that same side and provide a vector for the
moving foot. The repair removes the duplicate sign, records the column
and the confirming row, and keeps every number. It rejects an ambiguous
pair or an extra field at the end of the clip. The third revision also
accepts ASCII letter case variants of single English integer words in
numeric pose cells. For example, bare `Fifty` and `fifty` both mean 50.
The edit record retains the spelling and character offset. Quoted text
stays unchanged. The fourth revision also handles a single empty ankle string before a
step. A previous row must specify both ankles at the same height. The
other ankle must repeat throughout this row and the two following rows.
The moving ankle must then rise and return to its original height, with
both poses given explicitly. In that context the empty slot becomes
`=`, with the three witness rows recorded in the edit log. This
convention makes no change to elapsed time or contact spans. Other
empty strings in coordinate fields are still invalid. The recipe
records `recover_rows=4` to distinguish these grammar versions.

Clock values, contact spans, object tracks and labels do not participate
in this repair. A request for a missing closing bracket uses the separate
`--repair-array` option. Decoding checks only the program grammar. Check
reach, support, stance and the solved output before accepting a motion.

### Normalize spelled integers in an elapsed pose table

For a separate opt-in normalization before compilation, call
`from motius.coarse.row_numbers import normalize_numbers` and then
`text, changes = normalize_numbers(reply, elapsed=True)`.
The function accepts single integer words and hyphenated cardinals
through ninety-nine in pose vectors, with an optional minus sign.
The `elapsed` option also allows unsigned words in the relative frame
count. It defaults to false. Quoted labels, absolute times, event
markers, contact intervals and object parameters are never repaired.
Every other field has to satisfy the normal elapsed-pose decoder.
Keep the unmodified reply, the edit list and the normalized text.
This is a separate processing step. It leaves existing recovery
versions and their recorded input digests unchanged.

## Extract and edit a recorded trajectory

The reference compiler consumes a measured core trajectory and a short list
of named poses. Each pair in the list contains an absolute zero-based frame
and a label. A writer can select the poses from a numerical motion summary
without predicting the floating-point coordinates. The compiler looks up
the selected poses once. Save the expanded program to play it independently.

```python
import json
from motius.coarse import reference
from motius.coarse.program import condition

# curves is a [T, 21] or [T, 63] observation at 30 Hz, with T > 15.
keys = [[0, "ready"], [14, "strike"], [len(curves) - 1, "recover"]]
rows = reference.materialize(curves, keys, bounds=(0.04, 8.0))
document = reference.compact(rows)
executable = reference.program(json.loads(json.dumps(document)))
controls = condition(executable.execute())  # [T, 83], optional 42 channels zero

# Double the time to strike and preserve the subsequent recovery interval.
slower = reference.change_beat(document, 1, elapsed=28)
edited = reference.program(slower)
```

The first and last frames are required. Without `bounds`, the output contains
only the sampled poses. With bounds, extra poses have empty labels. The
example checks the hip and four extremities in world metres and each of the
six unwrapped torso angles in degrees at every original frame. Bounds apply
before editing, retargeting, sampling or contact projection. Preserve any
authored scene or binding separately when extracting a core table.

`compact` works on the default one-decimal grid. Its optional ninth field
contains the passing poses since the previous named beat. It uses a local
frame offset and integer corrections in millimetres and tenths of a degree.
`reference.expand(document)` restores the ordinary eight-field rows.
`depth=0` previews just the named poses. A preview can exceed the error
bounds, especially during turns. Changing a single beat keeps the other
named poses intact. The editor resizes its incoming interval and rejects
edits that would merge two passing poses.

An optional call to `reference.smooth(curves, document)` before editing
selects a blend of shape-preserving and natural cubic interpolation for
each track. It compares the candidate with the measured trajectory at
extraction time. The seven digits in `blend` refer to the hip, two torso
tracks, two wrists and two ankles, in that order. A digit gives the natural
spline weight in quarters. Use `reference.program` for playback. The flow
receives only the executed curves. Pose names, interpolation choices and
the measurement stay outside the network.

## Use a total duration in the caption

For free keyframe or footwork rows, set `Recipe(..., duration_header=True)`
or pass `--duration-header`. Start the caption with a separate clause such
as `约2.43秒，屈膝转身` or `Duration: 2.43s. Turn left.`. Both request 73
samples at 30 Hz. Seconds here refer to playback length, including the
first frame. The fixed notation separately counts elapsed frame intervals.

The option changes compilation only. Without a header, the usual clock
applies. A local time such as `0.3秒时抬手` does not select a total duration.
The compiler rescales named poses together, retains each hand contact
in world coordinates and rejects durations that would merge distinct
poses or truncate support. Explicit event or scene tracks need their own
matching clock. Use a separate recipe for external event annotation.

## Bind interactions to a named beat

In elapsed pose rows a label can locate an event or a contact. Pick unique
names for referenced rows. Unreferenced rows may repeat. Moving a row,
inserting a preparatory pose or adjusting the elapsed intervals changes the
resolved frame times when the program is compiled again.

```python
from motius.coarse.keyframes import decode

data = {"rows": rows, "palms": [["R", "plant", "release"]]}
tracks = decode(data)
```

Both endpoints of a palm span are inclusive. Use either two labels or two
zero-based row indices. In events, binding intervals, grip intervals, and
the time column of detail, pole, binding and object trajectories, integers
continue to refer to frames. A string in those positions refers to a beat.
For example, a box translation key and both grips can use the same lift
beat. The decoder rejects a missing or ambiguous reference. The original
pose table is unchanged, so keep it for further edits.

Beat labels resolve timing only. Supply the actual socket trajectory and
local offsets to define a rigid interaction. No string or additional mask
is passed to the network.

## Evaluate wrist contacts between frames

Use fractional frame numbers to sample a resolved Vicon73 take. The two
wrist tracks come from the program. The refiner receives the same 41
control channels. This calculation runs after sampling and uses no reference
motion from another clip.

```python
import numpy as np
from motius.coarse.subframe import sample_wrists

times = np.arange(4 * (len(result.local) - 1) + 1) / 4
sample = sample_wrists(
    result.local, result.root, times, rig, result.required, result.goals,
    program=program,
)
```

This gives 120 Hz samples on the closed interval between the first and
last 30 Hz pose. Integer poses remain unchanged. Supply the program to
keep adjacent bindings separate. Without it, adjacent marked wrist
samples form one continuous interval. Each target follows the straight
segment between its resolved positions. The two arms share the spine
solve. The solver preserves the interpolated world rotation of each bound
wrist and checks joint centres against the floor.

The output holds local rotations, root positions, a two-wrist activity
mask, residuals in metres and minimum joint heights. By default an
unreachable wrist or violated floor check raises an exception. Use
`strict=False` to inspect residuals. The checks apply at queried times.
This function addresses wrist points. For a rotating prop evaluate its
socket trajectory separately. Use the foot solver for ankle bindings.

When comparing a path edit with its source, pass the other take's root
with `other_root=` to both calls. It shares the tighter upper-body floor
clearance. This assumes the edit already preserves the upper body, frame
clock and world contact locations.

## Refining a hand support edit

Use `motius.coarse.ledge` on a 30 Hz Vicon73 take after posing the
hands and feet. Each true entry in `support[T,4]` protects an existing
world transform at that frame. The columns are left wrist, right
wrist, left ankle and right ankle. The contact log is an editing input.
The flow still receives only the compiled coarse curves.

```python
from motius.coarse.ledge import Platform, polish

top = Platform(origin, rotation, near=-0.025, far=0.25,
               width=1.8, height=origin[1])
result = polish(rig, posed_local, posed_root, top, support,
                reference=(original_local, original_root),
                guide=(guide_local, guide_root), offsets=marker_offsets)
if result.clear and (result.drift.upper <= marker_tolerances).all():
    local, root = result.local, result.root
```

Lengths are in metres. The frame origin lies on the top surface.
Rotation columns give the width, vertical and depth directions. The top
spans the specified depth range and half the width to each side. Supply
marker offsets of shape `[4,3]` in the joint frames. Use zero offset to
check a joint centre. The drift bound covers departure from **linear
interpolation of the seed marker positions** on uninterrupted contacts.
Check the original marker placement separately. A sliding input can
still slide.

The solver adjusts the torso and limbs together. It preserves local
finger articulation and restores the arm endpoints analytically. It
raises `ValueError` for unreachable or singular endpoint corrections.
The default uses 86 iterations with extra costs at release. With
`release=False` it uses 70 iterations and relaxes angular regularization.
For a different body shape supply a calibrated radius per joint.

Check `body`, `floor`, `platform` and `drift` before using the returned
proposal. The bounds apply to the swept proxies described above under
local shortest-arc interpolation. A negative lower bound can also mean
the test was inconclusive. Recheck the exported motion after any change
of frame rate, interpolation or quantization. Exact wrist knots alone
do not guarantee subframe contact or mesh clearance.

## Scoring the two-step sampler during training

The optional `--ensemble 6 --proper 0.75 --repulsion 1` branch scores
six ordinary paired windows per rank at each update. Choose a positive
count no larger than `batch - stream_batch`. Omit these flags for the
baseline. Setting `--repulsion 0` keeps the same sampling work and uses
only the distance to the reference. The settings are recorded in the
resumable checkpoint.

Each window supplies three independent noises and a single shared
coarse condition. All three samples use two Euler evaluations at 0 and
0.5 with an empty history. Only the second evaluation carries gradients.
The target is used to compute the score after sampling. No additional
input is needed at inference. This branch keeps the paired training
augmentation, including any jitter or optional detail.

`quality` is the mean distance from the samples to the reference.
`spread` is the mean distance over the three distinct sample pairs.
At unit repulsion, `distribution = quality - 0.5 * spread`. The loss
combines trajectory RMS, mean joint distance, velocity and distances
between rotation matrices. Extra joints contribute only on labelled
clips. These logged values combine different units. Evaluate physical
errors, control accuracy, motion diversity and edit retention separately
before choosing a model.

### Estimate control tolerance from a paired recording

With the ensemble enabled, the following settings score three two-step
samples on the last six ordinary paired windows of each local batch.

```sh
--ensemble 6 --proper 0.75 --repulsion 0.55 --precise --tether 0.9
```

`--precise` restores the 41 mandatory observations before jitter and gravity
dropout on the ensemble branch. The 42 optional channels retain their detail
dropout. The main flow loss still uses the augmented inputs. In a streaming
batch, only ordinary windows provide the clean controls.

For each wrist and ankle, measure how far the recorded joint is from the
coarse trajectory in the original yaw frame. Each sample pays only the
positive excess over that distance. Repeat the same comparison for
consecutive differences of the residual vectors with a weight of one half.
Ignore padded frames and differences across invalid frames. The training
log reports this mean as `excess`. The extra loss is
`proper * (distribution + tether * excess)`. The tolerance comes from
the recording during training. Text-only programs use the existing weak
objective. No tolerance field is needed during generation or editing.

Omit `--precise` and `--tether` to retain the original training path.
The checkpoint records the paired scoring settings for exact resumption.

## Combine caption shards for training

Build one directory per shard with `native build` and the same writer and
compiler settings. Use the same prompt builder for deployment. Keep the
source directories for replay and editing. To train from the combined set

```sh
python -m motius.coarse.compact work/text.npz work/shard-001 work/shard-002
```

Supply `--drafts work/text.npz` to the trainer. Shard and clip order is
preserved. The packer verifies the train split, recipe, source digests,
unique keys, plane normals and per-clip observation hashes. Only the
41 mandatory channels and four ground values occupy frame storage. The
loader restores the 42 zero channels on the sampled windows, preserving
the flow interface, overlap maps and random draws. Retain the ordinary
full-width bank for explicit bend or orientation tracks.

Packing reads one source shard at a time and needs temporary disk space
for both a flat array and the output. The final training bank is resident
on each worker. For one million frames the two float32 arrays require
180 MB per worker, excluding indices. A full-width bank with ground
information requires 348 MB for the same frame count.

### Contacts between original frames

Use this step after solving contacts and before exporting for slow motion.
It does not change a stored 30 Hz pose or ask the network for new samples.

```python
from motius.coarse.playback import bake, parts
clip = bake(animation, subdivisions=8)
clip.check(support=True)
clip.save("contact-240.bvh")
for block in parts(animation, subdivisions=4, intervals=128):
    consume(block.times, block.local, block.root)
```

Each source interval becomes an integer number of equal steps. Times
are in units of 30 Hz frames. There is one copy of each boundary, including
the last. Local rotations use shortest-arc interpolation. Only a shared
stance or the interior of one explicit binding activates contact correction.
Two separate events on adjacent frames do not create a hold. For a moving
socket the carrier translates and rotates before its local point is applied.
The solved translation offsets at the two endpoints are interpolated.
The solver uses damped root displacement, two-bone IK and a floor correction
that vanishes at each original frame. Use `floor=False` for motion away
from the Y=0 ground plane. The correction uses Vicon73 joint centres,
so it cannot certify skinned surfaces or all collisions.

The default `strict=True` checks the original solution and the sampled
authored marker positions (1 mm) and orientations (0.1 degrees). An
unreachable attachment raises an error. Inspect `errors()` with
`strict=False` for diagnostics. Use `check(support=True)` to include
automatically inferred feet. These checks apply at the emitted samples.
For interval bounds on BVH playback with linear root interpolation and
local SLERP, use `swept.Motion` on the result and evaluate moving
references at the same clock. An engine using Euler angle interpolation
may produce another trajectory.
