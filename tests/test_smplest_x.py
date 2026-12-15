"""Test SMPLest-X-H decoder outputs independently of the licensed mesh layer."""
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from motius.models.smplest_x import SMPLestXBundle
from motius.pipelines.smplest_x import SMPLestXPipeline
from motius.pipelines.smplest_x.pipeline import rotations


def test_rotation_layout_and_range(tmp_path):
    identity = torch.tensor([[1., 0., 0., 1., 0., 0.]])
    torch.testing.assert_close(rotations(identity)[0, 0], torch.eye(3))
    with torch.device("meta"):
        model = SMPLestXBundle()
    pipe = SMPLestXPipeline(model)
    with pytest.raises(ValueError, match="finite RGB"):
        pipe(torch.full((1, 3, 512, 384), 255.))
    with pytest.raises(ValueError, match="512"):
        pipe(torch.zeros(1, 3, 256, 192))
    bad = tmp_path / "bad"
    bad.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="digest"):
        SMPLestXBundle.from_pretrained(bad, checkpoint_sha256="0" * 64)


@pytest.mark.skipif(not os.getenv("SMPLEST_X_SOURCE"), reason="requires SMPLest-X-H and source")
def test_reference(monkeypatch):
    src = Path(os.environ["SMPLEST_X_SOURCE"]) / "models/module.py"
    path = os.environ["SMPLEST_X_CHECKPOINT"]
    official = importlib.util.spec_from_file_location("sx_reference", src)
    module = importlib.util.module_from_spec(official)
    # The reference head imports two licensed body models only for these sizes.
    geometry = ModuleType("human_models.human_models")
    geometry.SMPL = object
    geometry.SMPLX = lambda: SimpleNamespace(
        orig_joint_part={"body": range(22), "rhand": range(15)},
        shape_param_dim=10, expr_code_dim=10)
    monkeypatch.setitem(sys.modules, geometry.__name__, geometry)
    official.loader.exec_module(module)
    model = SMPLestXBundle.from_pretrained(path, checkpoint_sha256="80f8273ccf287b537c116d5169d3b1728342b500e14c2837eb31599ddef59c6f")
    pipe = SMPLestXPipeline(model)
    encoder = module.ViT(img_size=(256, 192), embed_dim=1280, depth=32,
                         num_heads=16, qkv_bias=True, drop_path_rate=.55)
    encoder.eval()
    decoder = module.TransformerDecoderHead(feat_dim=1280).eval()
    encoder.load_state_dict(model.encoder.state_dict(), strict=True, assign=True)
    decoder.load_state_dict(model.decoder.state_dict(), strict=True, assign=True)
    images = torch.rand(1, 3, 512, 384, generator=torch.Generator().manual_seed(1215))
    with torch.inference_mode():
        patches, queries = encoder(torch.nn.functional.interpolate(images, (256, 192)))
        expected = decoder(queries, patches)
        actual = pipe.regress(images)
    assert actual.keys() == expected.keys()
    for key in expected:
        print(key, float((actual[key] - expected[key]).abs().max()))
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-5, atol=1e-5)
