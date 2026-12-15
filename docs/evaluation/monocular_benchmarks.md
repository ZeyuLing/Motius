# Monocular RGB benchmark preparation

Use a private checkout with the upstream licenses in the [Dataset Hub](../datasets/README.md).
The [task register](../tasks/monocular_motion_capture.md#rgb-benchmarks) describes
the settings. A protocol may be installed before a result pack is published.

## Install

Run from the Motius checkout. A single JSONL row describes a track, except
that HO3D follows the official frame order.

```bash
python tools/prepare_monocular_benchmark.py
python tools/prepare_monocular_benchmark.py \
  --protocol emdb2_world24_v1 \
  --manifest /private/index/emdb2_world24_v1.jsonl \
  --rgb-root /private/videos \
  --reference-root /private/references
python tools/evaluation_artifacts.py \
  --task monocular_motion_capture \
  --benchmark monocular_motion_capture_emdb_2 \
  --protocol emdb2_world24_v1 validate --require-manifest
python -B tests/test_monocular_rgb_benchmarks.py
```

On a control host without mounted inputs, use `--index-only`. This sets
`local_files_verified=false`. Recheck the same index on the worker with
both roots before scoring. A missing annotation, duplicate ID or changed
file hash fails admission. Keep `outputs/evaluation/` private. Never copy
licensed media, labels, raw filenames or model weights to a public result pack.

## Input contract

Each row requires a relative `sample_id`, integer `first_frame`, positive
`frames`, `valid_frames`, measured `fps`, and `rgb_path`, `rgb_sha256`,
`reference_path`, `reference_sha256`. Hashes are lowercase SHA-256 digests
of complete files. Paths resolve relative to their respective roots. Shared
archives can use one hash across tracks. Keep annotations and cached predictions
out of the model input. If labels are indexed in the same archive as video,
pass only the named RGB members to the estimator. For the body settings the
reference NPZ uses `video_frame_id`, `target_j3d` and, for world evaluation,
`target_j3d_glob`. For RICH all indexed frames are annotated. On the other
body settings `mask` identifies annotated frames. Store `mask_sha256` over
one uint8 validity value per frame in time order.

| Protocol | Scope and selection |
| --- | --- |
| `wham_pa14_v1` | 37 person tracks, 34,561 scored frames. Use the WHAM validity mask. Score 14-joint PA-MPJPE only. |
| `emdb1_pa24_v1` | 17 sequences and 24,117 valid frames. Evaluate the 24-joint pose after per-frame similarity alignment. |
| `emdb2_world24_v1` | 25 sequences and 43,129 valid frames in the pinned support package. Use the released mask counts for this revision. |
| `rich_test_body191_v1` | 191 test views and 106,446 labeled frames. Select each view's annotation IDs before aligning the poses. Do not trim RGB to a prefix. |
| `rich_test_smplx_v1` | Original test meshes with both hand poses. Set `articulated_hands` only after checking the source parameters. |
| `arctic_val_exo_v1` and `arctic_val_ego_v1` | Use [ARCTIC raw recordings](https://github.com/zc-alexfan/arctic/blob/master/docs/data/data_doc.md) with synchronized MANO, SMPL-X, image offsets and camera calibration. Keys have the form `s05/take/view`. Keep the external and ego results separate. |
| `moyo_smplx_v1` | Use `split=val` and the boolean `with_hands` from the release for every view. Report articulated metrics only on marked recordings. Check the BEDLAM2 motion sources against this split before using it for generalization. |
| `dexycb_s0_test_v1` | Keys are subject/sequence/camera. Include all 100 sorted sequence names in `subject_index` for each subject before applying the [official S0 test rule](https://github.com/NVlabs/dex-ycb-toolkit/blob/master/dex_ycb_toolkit/dex_ycb.py). Eight subjects, 20 sequences and eight views give 1,280 tracks. Exclude training overlap by subject and sequence across all views before interpreting results. |
| `ho3d_v3_evaluation_v1` | Preserve 20,137 evaluation.txt rows exactly. Use the official [HO3D v3 evaluator](https://github.com/shreyashampali/ho3d). Input metadata alone cannot produce ground-truth geometry scores. |

Follow [EMDB flags](https://github.com/eth-ait/emdb/blob/main/dataset.md)
independently. The three overlapping recordings count once per split.
The four body protocols pin membership and per-track masks. The other settings
validate structural coverage. For these, retain the upstream split file digest,
annotation checks and training intersection report with the private run. The
manifest tool does not infer split independence or grant leaderboard status.
