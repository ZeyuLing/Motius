"""Independent numerical checks against the released HaPTIC inference modules."""
import os
from pathlib import Path
import sys
import types

import pytest
import torch

from motius.models.haptic import HapticBundle
from motius.pipelines.haptic import HapticPipeline
from motius.pipelines.haptic.pipeline import rotation


def test_shape_and_artifact_guards(tmp_path):
    torch.testing.assert_close(rotation(torch.eye(3)[:2].repeat(16, 1).reshape(1, 96)),
                               torch.eye(3).expand(1, 16, 3, 3))
    (tmp_path / "haptic_vit_mano.pt").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="digest"):
        HapticBundle.from_pretrained(tmp_path)
    with torch.device("meta"):
        pipe = HapticPipeline(HapticBundle())
    with pytest.raises(ValueError, match="1 to 30"):
        pipe(torch.empty(1, 31, 3, 1, 1), torch.empty(1, 31, 3, 1, 1))


@pytest.mark.skipif("HAPTIC_REFERENCE" not in os.environ, reason="needs external release weights and source")
@torch.inference_mode()
def test_release(monkeypatch):
    from omegaconf import OmegaConf

    # xFormers' CUDA-only kernel is replaced on both sides with PyTorch CPU SDPA.
    def attention(q, k, v, scale, attn_bias):
        y = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale, attn_mask=attn_bias)
        return y.transpose(1, 2)

    ops = types.ModuleType("xformers.ops")
    ops.memory_efficient_attention = attention
    monkeypatch.setitem(sys.modules, "xformers.ops", ops)
    from _vendor.backbones.vit import vit
    from _vendor.heads.mano_head import build_mano_head

    assets = Path(os.environ["HAPTIC_REFERENCE"])
    cfg = OmegaConf.load(assets / "config.yaml")
    cfg.MANO.MEAN_PARAMS = str(assets / "mano_mean_params.npz")
    pipe = HapticPipeline.from_pretrained(assets)
    backbone = vit(cfg)
    head = build_mano_head(cfg)
    for ref, native in [(backbone, pipe.bundle.backbone), (head, pipe.bundle.mano_head)]:
        ref.load_state_dict(native.state_dict(), strict=True, assign=True)
        ref.eval()
    torch.manual_seed(42)
    pair = torch.randn(2, 3, 256, 256)
    feature = pipe.encode(pair)
    official = backbone(pair[..., 32:-32])
    torch.testing.assert_close(feature, official, atol=0, rtol=0)
    for b, t in [(2, 1), (1, 8), (2, 8)]:
        local = torch.randn(b*t, 1280, 16, 12)
        global_ = torch.randn(b, t, 1280, 16, 12)
        local[0] = feature[0]
        global_[0, 0] = feature[1]
        pred = pipe.decode(local, global_)
        params, cam, aux, _ = head(local, global_, num_frames=t)
        for name, other in params.items():
            torch.testing.assert_close(pred["pred_mano_params"][name], other, atol=0, rtol=0)
        torch.testing.assert_close(pred["pred_cam"], cam, atol=0, rtol=0)
        torch.testing.assert_close(pred["pred_depth"], aux, atol=0, rtol=0)
