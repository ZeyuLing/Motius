# Monocular capture and G1 reference checks

These are local reproduction paths. No checkpoint, licensed geometry, rendered
demo or benchmark result ships with these methods. Do not publish a native
release or leaderboard entry based on numerical checks alone.

## Neural inference

| Method | API and input | Output and numerical check |
|---|---|---|
| [WHAM](https://github.com/yohanshin/WHAM/tree/2b54f7797391c94876848b905ed875b154c4a295) | `WHAMPipeline.infer_features` takes original 37-D keypoints, initial state, visibility mask, 1024-D ViT features, initial root, angular velocity and a compatible SMPL layer. Pass the checkpoint file and `bundle_kwargs={"checkpoint_sha256": digest}` to `from_pretrained`. | World and camera parameters, feet and mesh. The source tests use a geometry substitute. A separate verifier supports licensed SMPL, mirrored feature tracks and trajectory refinement. Detector, SLAM and RGB preprocessing remain outside this check. |
| [HaPTIC](https://github.com/JudyYe/haptic/tree/f9362c1bdf2c1ea2bfa695be2d4e6f362371e7df) | `HapticPipeline.from_pretrained(assets)` takes the extracted ViT-H and MANO state. Pass paired normalized hand and scene RGB crops [B,T,3,256,256] or their center 192 columns. | Offline bidirectional decoder. Canonical right-hand MANO matrices, shape, crop camera and depth. The optional MANO layer must use the release landmark map. CPU parity uses the same PyTorch SDPA in both implementations. |
| [MorphMimic](https://github.com/lzyang2000/morphmimic) | `MorphMimicPipeline.from_pretrained(directory)` reads verified policy.onnx and g1_amber.json. Feed 930-D history and either the 670-D robot target or 2160-D human target with explicit point and frame masks. | Compare both normalized 29-D action branches to raw ONNX Runtime. This does not establish control stability, tracking accuracy, latency or contact quality. |

Use the original source at the commits above for comparison. For WHAM place
its source on PYTHONPATH and set `WHAM_REFERENCE=1` and `WHAM_VIT_3DPW`
to the file with SHA-256
`9835bcbc952221ad72fa72e768e1f4620e96788b12cecd676a3b1dbee057dd66`.
Set `HAPTIC_REFERENCE` to the release assets directory, put the matching
extracted `_vendor` parent on PYTHONPATH, and set `MORPHMIMIC_G1` to the
policy directory. Without external assets the corresponding tests skip.
Run from the Motius root.

```bash
python -m pytest tests/test_wham.py tests/test_haptic.py tests/test_morphmimic.py tests/test_mocap_references.py
python tools/audit_method_architecture.py --method wham --method haptic --method morphmimic --check
```

## Independent upstream execution

`tools/run_mocap_reference.py` pins official application sources for WHAM,
TRAM, OnlineHMR, DuoMo, SAM 3D Body, SMPLest-X, HaMeR, WiLoR, FAH-S,
HaWoR and HaPTIC. Use a dedicated, trusted checkout, its own Python environment,
approved assets and an unused output directory. Provide a JSON object of
checkpoint paths relative to that checkout and their SHA-256 digests. Put
the primary weight first. The launcher checks declared bytes and tracked
revisions. It cannot attest to automatically downloaded dependencies or
untracked application code. Camera, detection and hand assets need their
own provenance. Image-only demos are instrumented to retain metric returns.
The default JPEG extraction is unsuitable for a lossless input protocol.
Verify the input, identity association and all frame IDs before scoring.
The launcher is external reference tooling, never a latency measurement.

```bash
python tools/run_mocap_reference.py wham --source "$WHAM" --video "$VIDEO" --weights "$WEIGHTS_JSON" --output "$OUTPUT"
python tools/run_gmr_reference.py --source "$GMR" --motion "$SMPLX_NPZ" --output "$IK_OUTPUT"
```

The GMR reference uses the pinned [SMPL-X to G1 solver](https://github.com/YanjieZe/GMR/tree/25f56db79ac411258b377b6d4ccba0c8ff3372ac).
It includes aligned frame zero, skipped by the original rendering loop.
The body-only bridge requires a validated SMPL-X conversion first. The
viewer and reported timing are excluded.

## Replay and scoring boundaries

`motius.motion.representation.video_hmr` decodes WHAM, TRAM, DuoMo and the
published OnlineHMR EMDB-2 archive. `hand_reconstruction` in the same package
requires explicit hand sides and frame IDs. HaMeR and WiLoR left crops are
unmirrored once by the capture script. Do not reflect them a second time.
Neither replay nor offline wrist-centering supplies camera calibration,
whole-body fusion, hand association or a timestamped streaming measurement.

```bash
PYTHONPATH=. python tools/verify_onlinehmr_replay.py --source "$ONLINEHMR" --smpl "$NEUTRAL_SMPL" --predictions emdb2_results --checkpoint-sha256 c8d82aeb99cd8732eb0a10506ac6965b37696af78ab3eca5a7701b0b5f4072aa
```

The checkpoint argument identifies the current reference release for the
Motius record. It does not establish the archive's producing checkpoint.
Rank the replay only as published predictions, identified by the
[EMDB-2 archive](https://drive.google.com/file/d/1XIoaUSTK_3QYgJuZXph_xIdrUxtii17n/view)
with SHA-256 `f43d26c6558619eaae4410b6792c16020bcbec7d93763953a9a25e0b20c258e7`.
The [camera regression path](onlinehmr-reproduction.md) has its own tests.

Pass a relative predictions directory containing human/ and camera/. The
reference oracle verifies source hashes before executing the original
prediction block. Frame zero is absent. Mean shape and two-sided root
smoothing use future data. Agreement at 1e-5 m checks geometry before
dataset-specific joint regression. It does not reproduce RGB inference.


## WHAM feature-track verification

The optional `flipped` mapping supplies an aligned second track with
`x`, `inits`, `img_features`, `mask`, `init_root` and `cam_angvel`.
The original window supplies the camera and trajectory context. Before
the SMPL and trajectory passes, the pipeline swaps left and right indices,
mirrors the rotations in X, projects the matrix mean back to rotations,
and averages the shape and contact predictions. The branch consumes
precomputed flipped features. Reversing image features along a tensor
dimension would give a different input.

Use a trusted checkout of the pinned WHAM release and licensed neutral SMPL
geometry. For 3DPW, use its `3dpw_test_vit.pth` release with SHA-256
`cccd6023e0dce846a8b9376445fd977fe2caa5868f841821a816a6cb4e37b17e`.
Set Motius and the WHAM checkout on PYTHONPATH, then run from WHAM.

```bash
python "$MOTIUS/tools/verify_wham_features.py" --reference "$REFERENCE" --output "$REPORT"
```

Each reference pair `i.npz` and `i.json` uses the source dataset index.
The NPZ contains `ids`, `poses_body`, `poses_root_world`, `trans_world`,
`betas`, `poses_root_cam` and `trans_cam`. The JSON binds `name`, `output`
(SHA-256 of the NPZ) and `prov` with `checkpoint` and `features` digests.

In both paths, duplicate the first observation to fill the initialization
slot and keep every original frame, zero the ground-truth camera, pose and
shape arrays before input preparation, initialize the root from the observed
image estimate, set camera angular velocity to zero, and run both normal
and flipped features. The motion estimate is refined after averaging and
uses Y up. These numerical comparisons measure the Motius network under
the above input protocol. They do not measure RGB detection or SLAM.
