# FAH-S paired hand references

This entry combines the [official FAH-S image network](https://github.com/noahcao/FAH/tree/4c0902aab99edc3d2d20f0faa95b255783dd3913),
a Motius implementation of the learned MANO initializer, and the upstream
finite-difference Gauss–Newton solver. This is a component reproduction
under the [capture verification rules](../tasks/monocular_motion_capture.md).
A fixed box and intrinsics are supplied for every frame. Detector verification,
mask-based fingertip refinement, camera motion and temporal refinement are
outside this setting. Use `tools/run_mocap_reference.py` for the original
video demo. Keep the two protocols separate in any comparison.

## Assets

Use the [source ZIP](https://codeload.github.com/noahcao/FAH/zip/4c0902aab99edc3d2d20f0faa95b255783dd3913)
and the matching reference environment. Obtain the upstream
[FAH weights](https://huggingface.co/noahcao/FAH/tree/351b27d1c181c0fe12a7986034b1f3510837a271)
and permitted SAM 3D and MANO assets following the upstream instructions.
Place the following files beneath a private assets directory.

- `fah-s/config.json`, `fah-s/model.pt`, `shared/mesh_fitter.pt`
- `inputs/sam3d/model_config.yaml`, `inputs/sam3d/assets/mhr_model.pt`
- `inputs/mano/MANO_LEFT.pkl` and `MANO_RIGHT.pkl` converted with upstream
  `bench/convert_mano.py`

The runner checks the archive and network assets before loading and records
MANO checksums. Only use trusted licensed models and Python environments.
The source archive, benchmark frames and model assets remain local.

## Running one track

Provide a local NPZ with `rgb` uint8 [T,H,W,3], unique `ids` [T],
`intrinsics` [T,3,3], `center` [T,2] and final square crop side `side`
[T] in pixels. The scalar boolean `right` identifies the hand side.
The upstream recropping operation remains enabled. Predictions are canonical
right-hand rotation matrices [T,16,3,3] and shape parameters [T,10]. Reflect
left-hand rotations in X once when using a left MANO layer. Shape estimates
are retained even if the scoring protocol evaluates a neutral shape.

```bash
export PYTHONPATH="$PWD"
export TORCH_COMPILE_DISABLE=1
python tools/run_fah_paired.py --archive "$ARCHIVE" --assets "$ASSETS" \
  --track "$TRACK" --output "$PREDICTIONS"
export PYTHONPATH="$PWD:$FAH_SOURCE"
export FAH_MESH_FITTER="$ASSETS/shared/mesh_fitter.pt"
python -m pytest -q tests/test_fah_mesh_initializer.py
python tools/audit_method_architecture.py --method fah --check
```

## Numerical checks

The pinned upstream initializer and Motius agree exactly on all four outputs
of a five-example tensor batch. Three CPU tests cover the original weights,
mesh subsampling and input checks. The official detector and hand verifier
are bypassed for this measured-box protocol. The returned matrices precede
post-fit display alignment, with the fitted MANO shape retained.

On 15 December 2026 the paired runner matched the original FAH-S rotation
matrices and shape parameters bit for bit on all 72 frames of the DexYCB
S0 test sequence `20200820-subject-03/20200820_135508/836212060125`.
The reference uses the same calibrated intrinsics and a box centered on the
2D joints with side 1.25 times the larger span (minimum 16 px). The all-missing
fallback uses the full image extent. This comparison verifies the released
network plus the new initializer on a track. Full-split evaluation remains a
separate requirement.
