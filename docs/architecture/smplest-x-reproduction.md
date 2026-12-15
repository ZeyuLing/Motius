# SMPLest-X-H image regression

## Reproduction status

This is an inference-only implementation of the [SMPLest-X-H encoder and decoder](https://github.com/SMPLCap/SMPLest-X/tree/fdebd887a317f9004b435c57812d1a8936295360).
The pinned [author-linked release](https://huggingface.co/waanqii/SMPLest-X/tree/78d2992e71c639b0ef319e0e53bc254f36398d70)
is subject to the [S-Lab non-commercial terms](https://huggingface.co/waanqii/SMPLest-X/blob/78d2992e71c639b0ef319e0e53bc254f36398d70/LICENSE).
Obtain the assets from the authors, including any separate SMPL-X license
needed for mesh evaluation. The package includes no weights or meshes.

The release's `smplest_x_h.pth.tar` has SHA-256
`80f8273ccf287b537c116d5169d3b1728342b500e14c2837eb31599ddef59c6f`.
The configuration `config_base.py` has SHA-256
`39383dde0e806b9537377f6f8e18e54cce96e09da524cb987d7adade95e976bf`.
The loader verifies the weight digest, then strictly loads the encoder
and decoder. The auxiliary training state and mesh buffers are excluded.

## Input and output

Supply float RGB crops in [0,1] with height 512 and width 384. The default
network downsamples the crop to 256×192 using nearest-neighbor sampling.
The pipeline consumes the crop directly. Report box selection, padding,
tracking and camera conventions separately for each benchmark.

```python
from motius.models.smplest_x import SMPLestXBundle
from motius.pipelines.smplest_x import SMPLestXPipeline

pipeline = SMPLestXPipeline(
    SMPLestXBundle.from_pretrained(checkpoint, checkpoint_sha256=digest))
outputs = pipeline(crops)
```

The returned `global_orient`, `body_pose`, `left_hand_pose`,
`right_hand_pose`, and `jaw_pose` have 1, 21, 15, 15 and 1 rotation
matrices per frame. To reproduce the author's mesh layer, convert each
matrix to axis-angle and use neutral SMPL-X with `use_pca=False` and its
default hand mean. In particular, the hand rotations encode pose offsets.
The body camera output uses a virtual focal length of 5000 pixels. The
translation is crop-relative. It does not recover a world trajectory.

## Independent numerical check

Set `SMPLEST_X_SOURCE` to the pinned upstream checkout and
`SMPLEST_X_CHECKPOINT` to the checkpoint file. Run
`python -m pytest -q -s tests/test_smplest_x.py` from Motius. The released
encoder and decoder execute separately on the same seeded crop as Motius.
The check supplies only joint counts and shape/expression dimensions in
place of the mesh layer. All 14 raw parameter arrays matched exactly on CPU
in float32. This check excludes detection, the licensed geometry, and
world-space evaluation. Keep those stages separate in the reproduction
record.
