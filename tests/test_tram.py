"""TRAM ViMo clip boundaries and optional RGB parity against a pinned source run."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from motius.models.tram import TramBundle
from motius.pipelines.tram import TramPipeline


def test_digest(tmp_path):
    bad = tmp_path / "bad"
    bad.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="digest"):
        TramBundle.from_pretrained(bad, checkpoint_sha256="0" * 64)


@pytest.mark.parametrize("length", [16, 17, 33, 42])
def test_boundary(length, monkeypatch):
    with torch.device("meta"):
        model = TramBundle()
    pipe = TramPipeline(model)
    monkeypatch.setattr(model.backbone, "forward",
                        lambda x: x[:, :1, :1, :1].expand(-1, 1280, 16, 12))
    def mock_window(features, **geometry):
        ids = features[:, 0, 0, 0]
        assert torch.equal(ids, geometry["side"])
        return {"id": ids, "position": torch.arange(16)}

    monkeypatch.setattr(pipe, "estimate_window", mock_window)
    ids = torch.arange(length, dtype=torch.float32)
    clip = ids[:, None, None, None].expand(-1, 3, 256, 256)
    result = pipe(clip, center=ids, side=ids, focal=ids, principal=ids)
    assert torch.equal(result["id"], ids)
    assert result["position"].tolist() == list(range(8)) + [8] * (length - 15) + list(range(9, 16))
    with pytest.raises(ValueError, match="at least 16"):
        pipe(clip[:15], center=ids, side=ids, focal=ids, principal=ids)


@pytest.mark.skipif(not os.getenv("TRAM_REFERENCE"), reason="requires archived TRAM track")
def test_3dpw_reference(monkeypatch):
    import cv2
    from lib.datasets.image_dataset import ImageDataset

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    archive = Path(os.environ["TRAM_REFERENCE"])
    receipt = json.loads(archive.with_suffix(".json").read_text())
    assert digest(archive) == receipt["output"]
    assert receipt["revision"] == "4861c112f3c148201326680a50c9199650da6088"
    assert receipt["checkpoint"] == "197c333255dced98f48b67c0c2f6c630a5d1fe246fa9131f95aa4f15fb4080e0"
    src = Path(os.environ["TRAM_DETECTIONS"]) / receipt["id"]
    proof = src / "provenance.json"
    assert digest(proof) == receipt["proof"]
    files = json.loads(proof.read_text())["files"]
    video = src / (receipt["id"] + "_30fps.mp4")
    boxes = src / (receipt["id"] + "_bbox.npz")
    assert digest(video) == files[video.name] and digest(boxes) == files[boxes.name]
    n = receipt["frames"]
    assert n > 16
    with np.load(boxes) as z:
        ds = ImageDataset(list(range(n)), z["bbox"], normalization=True)
    cap = cv2.VideoCapture(str(video))
    items = []
    try:
        with monkeypatch.context() as patch:
            for i in range(16):
                ok, img = cap.read()
                assert ok
                patch.setattr(cv2, "imread", lambda _, image=img: image)
                items.append(ds[i])
    finally:
        cap.release()
    sample = torch.utils.data.default_collate(items)
    pipe = TramPipeline(TramBundle.from_pretrained(os.environ["TRAM_CHECKPOINT"],
                                                  checkpoint_sha256=receipt["checkpoint"]))
    result = pipe(sample["img"], center=sample["center"], side=sample["scale"] * 200,
                  focal=sample["img_focal"], principal=sample["img_center"])
    with np.load(archive) as z:
        # Only the first nine outputs survive aggregation from window 0.
        for name in ("pred_rotmat", "pred_shape", "trans_full"):
            actual = result[name][:9]
            expected = torch.from_numpy(z[name][:9])
            print(name, float((actual - expected).abs().max()))
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
