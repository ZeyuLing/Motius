# TRAM ViMo reproduction

## Evidence and scope

The [TRAM source](https://github.com/yufu-wang/tram/tree/4861c112f3c148201326680a50c9199650da6088)
predicts camera-space SMPL pose, shape and translation. The Motius pipeline
implements the ViT-H encoder, space-time memory, SMPL decoder and temporal
motion refinement. It accepts a normalized track and image geometry.
It does not run tracking, DROID-SLAM or camera calibration.

The CPU FP32 reference used the [third-party checkpoint mirror](https://huggingface.co/lithiumice/tram_data/blob/dd052879fad99265d75e0de86b54f34b0a076722/pretrain/vimo_checkpoint.pth.tar)
at step 108000, SHA-256
`197c333255dced98f48b67c0c2f6c630a5d1fe246fa9131f95aa4f15fb4080e0`.
The original model loaded every key, including the SMPL buffers. Motius
checks all inference parameters and omits the unused mesh and training
state. This comparison establishes local numerical parity on the first
window of one real video. Full-track parity, a redistributable checkpoint,
and an end-to-end world-space reproduction remain unverified.

## Inputs and aggregation

Use one track, at least 16 contiguous RGB frames. The reference
`lib.datasets.image_dataset.ImageDataset` uses the shared square detections,
unit dilation, 256×256 crops, channel normalization, focal length equal to
the image diagonal, and image center as principal point. For each observation
supply the square side length in pixels as `200 * scale`. The backbone takes
the central 192 columns. For tracks longer than 16 frames the first window
emits frames 0–8, each interior window emits index 8, and the last emits
indices 8–15. This uses future information.


```python
from motius.models.tram import TramBundle
from motius.pipelines.tram import TramPipeline

bundle = TramBundle.from_pretrained(checkpoint, checkpoint_sha256=digest)
pipe = TramPipeline(bundle)
result = pipe(rgb, center=center, side=200 * scale, focal=focal, principal=principal)
```

## Numerical check

Run `python -m pytest -q tests/test_tram.py` in the Motius checkout.
For the real-data test, add the pinned TRAM checkout to PYTHONPATH and set
`TRAM_CHECKPOINT`, `TRAM_DETECTIONS` (the per-ID directory root), and
`TRAM_REFERENCE` (the upstream NPZ). Create the NPZ from the source
`get_hmr_vimo` model in evaluation mode with each contiguous 16-frame
window and the aggregation above. Store `pred_rotmat`, `pred_shape` and
`trans_full` under those names. The adjacent JSON must contain the track
`id`, `frames`, source `revision`, `checkpoint` digest, NPZ `output` digest,
and `proof` digest of `provenance.json`. The latter binds the SHA-256 values
of `<id>_bbox.npz` and `<id>_30fps.mp4` under `files`.

For 3DPW `downtown_walkUphill_00_0`, the first nine retained predictions
from frames 0–15 had maximum absolute differences of 3.28e-7 in rotation,
1.38e-6 in shape and 1.91e-6 m in translation. The test also checks output
coverage for lengths 16, 17, 33 and 42 independently of the licensed data.
