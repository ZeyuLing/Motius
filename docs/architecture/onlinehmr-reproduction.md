# OnlineHMR camera-space single-frame updates

This component follows [the released inference path](https://github.com/Tsukasane/Video-OnlineHMR/tree/5236d2206068027e1b73480e34903092728f84f5).
It regresses camera-space SMPL pose, shape, crop camera and the full-image
translation from a sequence of normalized RGB crops. It keeps two previous
frames of patch keys and values in each of four layers. The first observation
attends to itself. Later frames attend to cached image tokens before the current
tokens are appended. The caller owns the cache, which permits independent
person tracks and explicit resets at cuts.

## Assets and invocation

Use the upstream download script and obtain its official release under the
project terms. The [model file](https://drive.google.com/file/d/1bbMhJyk9Qk5Ub01y7MJG5xFzRRkKB2Mm/view)
had SHA-256
`c8d82aeb99cd8732eb0a10506ac6965b37696af78ab3eca5a7701b0b5f4072aa`
on 15 December 2026. Its training metadata uses NumPy scalar types.
The loader verifies the file digest and reads weights with restricted unpickling.
It loads the ViT-H, image projection, four attention blocks and SMPL decoder
strictly. Neither learned position encoder is used by the released inference step.

```python
from motius.pipelines.onlinehmr import OnlineHMRPipeline

pipe = OnlineHMRPipeline.from_pretrained(path, bundle_kwargs={"checkpoint_sha256": digest})
cache = None
for image, center, side, focal, principal in track:
    output, cache = pipe.step(image, center=center, side=side, focal=focal,
                              principal=principal, cache=cache)
```

Pass normalized RGB [B,3,256,256] crops, [B,2] pixel centers and principal
points, plus [B] final square crop side lengths and focal lengths in pixels.
Keep the row-to-track association stable. Reset with `cache=None`. Output
includes [B,24,3,3] SMPL rotations, [B,10] shape and [B,1,3] camera-space
translation. The crop network requires the caller to supply tracking and
calibration. World placement and SLAM are separate stages.

## Numerical checks

Set `ONLINEHMR_SOURCE` to the pinned official checkout and `ONLINEHMR_CKPT`
to the downloaded checkpoint, then run these commands in Motius.

```bash
python -m pytest -s tests/test_onlinehmr.py
python tools/audit_method_architecture.py --method onlinehmr --check
```

On 15 December 2026, two CPU tests passed. With seed 180, the official
backbone and incremental SMPL decoder agreed with Motius on four consecutive
normalized random inputs. All pose, shape and camera arrays were equal
elementwise. Every key and value tensor was checked at each step. This tests
initialization, growing history and FIFO replacement. The separate
[EMDB-2 archive](https://drive.google.com/file/d/1XIoaUSTK_3QYgJuZXph_xIdrUxtii17n/view)
contains published predictions. A geometry replay of that archive cannot
identify the training checkpoint that produced it or validate online speed.
