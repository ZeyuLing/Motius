# WiLoR crop reproduction

[Upstream checkout](https://github.com/rolpotamias/WiLoR/tree/fcb911312a38fa8badd30d9656a167485d61b8f9)
at `fcb911312a38fa8badd30d9656a167485d61b8f9`. The local path reimplements normalized crop
inference and requires a user-supplied release artifact. This is an integration
record under the [monocular capture verification rules](../tasks/monocular_motion_capture.md).
No public checkpoint or leaderboard entry is distributed here.

## Loading and inputs

Use the original `wilor_final.ckpt` with SHA-256
`3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2`. Obtain the assets
from the linked project under its usage terms. MANO is separately licensed.
The loader checks the supplied file and strictly matches every inference
layer. Training discriminators are excluded. Keep the original file private.

```python
from motius.pipelines.wilor import WilorPipeline
from motius.motion.representation.mano_checkpoint import CheckpointMano

path = "wilor_final.ckpt"
digest = "3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2"
pipe = WilorPipeline.from_pretrained(path, bundle_kwargs={"checkpoint_sha256": digest})
mano = CheckpointMano(path, digest)
prediction = pipe.infer_monocular_motion_capture(crops, mano=mano)
```

Pass normalized RGB float tensors [N,3,256,256] or their center 192 columns.
Canonicalize the left hand before inference. The output contains right-crop
MANO rotation matrices, betas and crop cameras. Use the checkpoint's own MANO buffers for both coarse projection and refined geometry.
Keep side and source frame IDs with each detection. For left-hand world or
camera evaluation, change the rotation basis exactly once and use the matching
left-hand geometry. The crop camera does not provide a world trajectory.

## Source parity

Use the pinned source's `wilor/models/backbones/vit.py`,
`wilor/models/heads/refinement_net.py` and their dependencies.
Set `PYTHONPATH` to the Motius root and the original source root. The check
loads official source modules directly and needs no renderer. Place
`model_config.yaml`, `mano_mean_params.npz` and the checkpoint together
in the reference directory. Pass a local NumPy array of normalized crops to
exercise real input parity. Without it the check uses a deterministic random
batch. Missing external assets skip the release check.

```bash
export WILOR_REFERENCE="$ASSETS"
export WILOR_SHA=3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2
export MOTIUS_MANO_PARITY_CROPS="$CROPS_NPY"
python -m pytest tests/test_wilor.py
python tools/audit_method_architecture.py --method wilor --check
```

Compare final rotations, shape, camera, vertices and joints after vertex resampling. The comparison uses the same MANO geometry layer on both sides.
The CPU FP32 test requires exact equality. Only model outputs are compared.
The release applications' detection, hand associations and camera fitting have
separate dependencies.

## Benchmark scope

A paired-crop evaluation uses DexYCB S0 official test tracks and HO3D v3
evaluation order. The DexYCB crop encloses the 21 annotated 2D joints at
1.25 times the larger side, at least 20 pixels. A completely absent hand
uses a full-frame crop. HO3D uses the supplied handBoundingBox with the
same expansion. Preserve all frame IDs. Scores on these crops are conditional
on boxes, without detector or tracking cost. The common DexYCB comparison
uses neutral shape, explicit left-hand reflection and wrist-relative joints.
Report complete split coverage and a Motius metric run before any ranked entry.
HO3D scores require the official evaluator. No external submission is implied.

## Recorded verification

On 15 December 2026 the pinned source and Motius agreed bit for bit on a
four-crop CPU FP32 batch. Two crops came from DexYCB S0 subject 03, one
left and one right. The other two are the first and last HO3D v3 evaluation
frames. The normalized float32 NumPy file [4,3,256,192] had SHA-256
`4be26b26bfb9babdd01be4171f6b9621f1d31b341133222039120233e968c1f6`.
No image, label, or licensed body asset accompanies this record. This verifies
the crop implementation, independently of full-split scores.
