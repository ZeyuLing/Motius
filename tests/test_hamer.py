"""Verify the single-image HaMeR implementation against its official ViT and MANO head."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from motius.models.hamer import HamerBundle
from motius.pipelines.hamer import HamerPipeline


def test_crops_and_weights(tmp_path):
    with torch.device("meta"):
        pipe = HamerPipeline(HamerBundle())
    with pytest.raises(ValueError, match="normalized"):
        pipe(torch.zeros(1, 3, 224, 224))
    sample = tmp_path / "badfile"
    sample.write_bytes(b"bad")
    with pytest.raises(ValueError, match="digest"):
        HamerBundle.from_pretrained(sample, checkpoint_sha256="0"*64)


@pytest.mark.skipif("HAMER_REFERENCE" not in os.environ, reason="requires the official modules")
@torch.inference_mode()
def test_release():
    from omegaconf import OmegaConf
    from hamer.models.backbones.vit import vit
    from hamer.models.heads.mano_head import build_mano_head

    assets = Path(os.environ["HAMER_REFERENCE"])
    cfg = OmegaConf.load(assets / "model_config.yaml")
    cfg.MANO.MEAN_PARAMS = str(assets / "mano_mean_params.npz")
    reference = vit(cfg)
    reference.eval()
    head = build_mano_head(cfg).eval()
    pipe = HamerPipeline.from_pretrained(assets / "hamer.ckpt",
                                         bundle_kwargs={"checkpoint_sha256": os.environ["HAMER_SHA"]})
    reference.load_state_dict(pipe.bundle.backbone.state_dict(), strict=True, assign=True)
    head.load_state_dict(pipe.bundle.mano_head.state_dict(), strict=True, assign=True)
    torch.manual_seed(20261215)
    if os.environ.get("MOTIUS_MANO_PARITY_CROPS"):
        crops = np.load(os.environ["MOTIUS_MANO_PARITY_CROPS"], allow_pickle=False)
        assert crops.ndim == 4 and crops.shape[1:] == (3, 256, 192)
        images = torch.nn.functional.pad(torch.from_numpy(crops), (32, 32))
    else:
        images = torch.randn(2, 3, 256, 256)
    pred = pipe(images)
    features = reference(images[..., 32:-32])
    expected, camera, _ = head(features)
    torch.testing.assert_close(features, pipe.bundle.backbone(images[..., 32:-32]), atol=0, rtol=0)
    torch.testing.assert_close(camera, pred["pred_cam"], atol=0, rtol=0)
    for name, value in expected.items():
        torch.testing.assert_close(value, pred["pred_mano_params"][name], atol=0, rtol=0)
