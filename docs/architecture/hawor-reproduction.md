# HaWoR camera-space hand tracks

This implementation covers the calibrated 16-frame crop network from
[HaWoR](https://github.com/ThunderVVV/HaWoR/tree/66c7d4108d58a716deccd192cb7645170cdc7bd7).
It is a local numerical verification under the
[monocular capture rules](../tasks/monocular_motion_capture.md).
Detection, gap filling, SLAM, world placement and the final video demo
remain separate. The architecture uses future frames within each window.

## Model and environment

Obtain the official
[weights and model configuration](https://huggingface.co/ThunderVVV/HaWoR/tree/da6335f47f9806308992d5ae1002a4cc5f7252c2/hawor)
under the project terms. Read the original Lightning checkpoint only in a
trusted reference environment with PyTorch and OmegaConf. The export tool
checks SHA-256 before unpickling and keeps the four neural modules. MANO
buffers are excluded. The standalone pipeline uses only tensor weights.

```bash
python tools/export_hawor.py hawor/checkpoints/hawor.ckpt hawor/track.pt
export HAWOR_TRACK="$PWD/hawor/track.pt"
export HAWOR_SHA256="$(sha256sum "$HAWOR_TRACK" | cut -d' ' -f1)"
export PYTHONPATH="$HAWOR_SOURCE:$PYTHONPATH"
python -m pytest -s tests/test_hawor.py
python tools/audit_method_architecture.py --method hawor --check
```

Use a licensed MANO directory in `MANO_DIR` for the upstream reference
test. Place the pinned model_config.yaml alongside track.pt.
The released checkpoint digest is
`4d1cc43853c190d6f2c10d9b6295c73109f0faf9ef41ac817a2b31d94b4823f2`.

## Input contract

Call `HaworPipeline.from_pretrained(path, bundle_kwargs={"checkpoint_sha256": digest})`
on a tensor-only export. Provide a single normalized RGB track [T,3,256,256].
Pass keyword arguments `center` and `principal` of shape [T,2], and `side`
and `focal` of shape [T]. All are in pixels. Use the final crop side
after dilation. For a left hand, reflect the image and crop center before
cropping, retain the upstream principal point convention and set
`mirror_camera=True`. Reflect canonical right-hand rotations once for
left MANO. Each 16-frame window is independent. The last image and
calibration are repeated to fill the final window, then excess outputs
are discarded.

## Reproduction record

On 15 December 2026, two CPU tests passed. A fixed 16-frame normalized
FP32 input (seed 71) was compared against the official forward path.
Maximum absolute differences were 5.97e-7 for pose, 3.88e-7 for rotation
matrices, 1.91e-6 for camera and 2.15e-6 for shape. A separate test verifies
a 17-frame track, padding, camera reflection and invalid input handling.
The dense export used in the comparison had SHA-256
`0d59818182bf296b21fc66a6b70d78e0930b3cb582b7ed8d78c2a4f13ddde81e`.
Tests of this component do not establish world-space or benchmark accuracy.
