"""Validate streaming memory and the optional pinned OnlineHMR implementation."""
import os
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch

from motius.models.onlinehmr import OnlineHMRBundle
from motius.models.onlinehmr.bundle import PatchMemory
from motius.pipelines.onlinehmr import OnlineHMRPipeline


def test_cache_and_input(tmp_path):
    layer = PatchMemory().eval()
    x = torch.randn(1, 192, 512)
    with torch.inference_mode():
        _, a = layer(x, x, None)
        first = a[0].clone()
        _, b = layer(x, x * 2, a)
        _, c = layer(x, x * 3, b)
    assert torch.equal(a[0], first)
    assert torch.equal(c[0][:, :192], b[0][:, -192:])
    assert tuple(c[0].shape) == (1, 384, 512)
    path = tmp_path / "wrong.tar"
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="digest"):
        OnlineHMRBundle.from_pretrained(path, checkpoint_sha256="0" * 64)
    with torch.device("meta"):
        pipe = OnlineHMRPipeline(OnlineHMRBundle())
    with pytest.raises(ValueError, match="normalized"):
        pipe(torch.zeros(1, 3, 128, 128), center=None, side=None, focal=None, principal=None)


@pytest.mark.skipif(not os.environ.get("ONLINEHMR_SOURCE"), reason="requires official source and weights")
def test_source(tmp_path, monkeypatch):
    root = Path(os.environ["ONLINEHMR_SOURCE"]).resolve()
    key = '_onlinehmr_reference'
    package = types.ModuleType(key)
    package.__path__ = [str(root / 'lib/models')]
    monkeypatch.setitem(sys.modules, key, package)
    from _onlinehmr_reference.casual_kvcache import SMPLDecoderModel
    from _onlinehmr_reference.vit import vit_huge

    model = OnlineHMRBundle.from_pretrained(
        os.environ['ONLINEHMR_CKPT'],
        checkpoint_sha256='c8d82aeb99cd8732eb0a10506ac6965b37696af78ab3eca5a7701b0b5f4072aa')
    pipe = OnlineHMRPipeline(model)
    monkeypatch.chdir(tmp_path)
    mean = Path('data/smpl')
    mean.mkdir(parents=True)
    head = model.smpl_decoder.smpl_head
    np.savez(mean / 'smpl_mean_params.npz', pose=head.init_body_pose[0].numpy(),
             shape=head.init_betas[0].numpy(), cam=head.init_cam[0].numpy())
    backbone = vit_huge()
    backbone.load_state_dict(model.backbone.state_dict(), strict=True, assign=True)
    backbone.eval()
    decoder = SMPLDecoderModel(max_cache=384, device='cpu').eval()
    missing, extra = decoder.load_state_dict(model.smpl_decoder.state_dict(), strict=False)
    assert not extra
    assert all(name.startswith(('timepos_encoder.', 'spacepos_encoder.')) for name in missing)
    torch.manual_seed(180)
    past = ref_cache = None
    center = torch.tensor([[310., 215.]])
    principal = torch.tensor([[320., 240.]])

    with torch.inference_mode():
        for i in range(4):
            image = torch.randn(1, 3, 256, 256)
            actual, past = pipe(image, center=center, principal=principal, side=torch.tensor([270.]),
                                focal=torch.tensor([850.]), cache=past)
            feature = backbone(image[..., 32:-32]).flatten(2).transpose(1, 2)
            pose, shape, camera, ref_cache = decoder.inference_step(
                feature[:, None], q_tokens=feature, cache=ref_cache, t=i)
            for name, value in [('pred_pose', pose), ('pred_shape', shape), ('pred_cam', camera)]:
                print(i, name, float((actual[name] - value).abs().max()))
                torch.testing.assert_close(actual[name], value, atol=1e-5, rtol=1e-5)
            for pair, original in zip(past, ref_cache['layers']):
                for tensor, name in zip(pair, ('mem_k', 'mem_v')):
                    torch.testing.assert_close(tensor, original[name], atol=1e-5, rtol=1e-5)
