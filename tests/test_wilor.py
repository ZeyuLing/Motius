"""Compare release inference on paired hand crops, including vertex resampling."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from motius.models.wilor import WilorBundle
from motius.motion.representation.mano_checkpoint import CheckpointMano
from motius.pipelines.wilor import WilorPipeline


def test_guard(tmp_path):
    path = tmp_path / "bad"
    path.write_bytes(b"bad checkpoint")
    with pytest.raises(ValueError, match="digest"):
        WilorBundle.from_pretrained(path, checkpoint_sha256="0"*64)
    with pytest.raises(ValueError, match="digest"):
        CheckpointMano(path, "0"*64)


@pytest.mark.skipif("WILOR_REFERENCE" not in os.environ, reason="requires original release")
@torch.inference_mode()
def test_release():
    from omegaconf import OmegaConf
    from wilor.models.backbones.vit import vit
    from wilor.models.heads.refinement_net import RefineNet

    assets = Path(os.environ["WILOR_REFERENCE"])
    path = assets / "wilor_final.ckpt"
    cfg = OmegaConf.load(assets / "model_config.yaml")
    cfg.MANO.MEAN_PARAMS = str(assets / "mano_mean_params.npz")
    sha = os.environ["WILOR_SHA"]
    pipe = WilorPipeline.from_pretrained(path, bundle_kwargs={"checkpoint_sha256": sha})
    mano = CheckpointMano(path, sha)
    ref = vit(cfg)
    ref.eval()
    ref.load_state_dict(pipe.bundle.backbone.state_dict(), strict=True, assign=True)
    head = RefineNet(cfg, feat_dim=1280, upscale=3).eval()
    head.load_state_dict(pipe.bundle.refine_net.state_dict(), strict=True, assign=True)
    torch.manual_seed(20261215)
    if os.environ.get("MOTIUS_MANO_PARITY_CROPS"):
        crops = np.load(os.environ["MOTIUS_MANO_PARITY_CROPS"], allow_pickle=False)
        assert crops.ndim == 4 and crops.shape[1:] == (3, 256, 192)
        images = torch.nn.functional.pad(torch.from_numpy(crops), (32, 32))
    else:
        images = torch.randn(2, 3, 256, 256)
    initial, cam, feats, tokens = ref(images[..., 32:-32])
    coarse = mano(**initial, pose2rot=False)
    params, cam = head(tokens, coarse.vertices, cam, feats, torch.full((len(images), 2), 5000.))
    mesh = mano(**params, pose2rot=False)
    result = pipe(images, mano=mano)
    torch.testing.assert_close(cam, result["pred_cam"], atol=0, rtol=0)
    for key, expected in params.items():
        torch.testing.assert_close(expected, result["pred_mano_params"][key], atol=0, rtol=0)
    torch.testing.assert_close(mesh.vertices, result["pred_vertices"], atol=0, rtol=0)
    torch.testing.assert_close(mesh.joints, result["pred_keypoints_3d"], atol=0, rtol=0)
