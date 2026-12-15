"""Window boundaries, camera conventions and optional upstream numerical comparison."""
import os
from pathlib import Path

import pytest
import torch

from motius.models.hawor import HaworBundle
from motius.pipelines.hawor import HaworPipeline


def inputs(n):
    return dict(center=torch.zeros(n, 2), side=torch.full((n,), 100.),
                focal=torch.full((n,), 500.), principal=torch.zeros(n, 2))


def test_track(tmp_path, monkeypatch):
    with torch.device('meta'):
        pipe = HaworPipeline(HaworBundle())
    observed = []

    def window(images, boxes):
        observed.append(images[:, 0, 0, 0].tolist())
        return (torch.tensor([1., 0., 0., 0., 1., 0.]).repeat(16, 16),
                torch.zeros(16, 10), torch.ones(16, 3))

    monkeypatch.setattr(pipe, '_window', window)
    frames = torch.arange(17.).view(-1, 1, 1, 1).expand(-1, 3, 256, 256)
    result = pipe(frames, mirror_camera=True, **inputs(17))
    assert observed == [list(range(16)), [16] * 16]
    assert result['pred_rotmat'].shape == (17, 16, 3, 3)
    assert (result['pred_cam'][:, 1] == -1).all()
    with pytest.raises(ValueError, match='dimensions'):
        pipe(frames, **inputs(1))
    with pytest.raises(ValueError, match='positive'):
        pipe(frames, **dict(inputs(17), focal=torch.zeros(17)))
    bad = tmp_path / 'broken.pt'
    bad.write_bytes(b'invalid checkpoint')
    with pytest.raises(ValueError, match='digest'):
        HaworBundle.from_pretrained(bad, checkpoint_sha256='0' * 64)


@pytest.mark.skipif(not os.environ.get('HAWOR_TRACK'), reason='requires upstream release')
def test_reference(tmp_path):
    from lib.models.hawor import HAWOR
    from yacs.config import CfgNode
    import numpy as np

    path = Path(os.environ['HAWOR_TRACK'])
    model = HaworBundle.from_pretrained(path, checkpoint_sha256=os.environ['HAWOR_SHA256'])
    cfg = CfgNode.load_cfg((path.parent / 'model_config.yaml').read_text())
    cfg.MANO.MODEL_PATH = os.environ['MANO_DIR']
    head = model.mano_head
    cfg.MANO.MEAN_PARAMS = str(tmp_path / 'mean.npz')
    np.savez(cfg.MANO.MEAN_PARAMS, pose=head.init_hand_pose[0].numpy(),
             shape=head.init_betas[0].numpy(), cam=head.init_cam[0].numpy())
    upstream = HAWOR(cfg).eval()
    missing, extra = upstream.load_state_dict(model.state_dict(), strict=False)
    assert not extra
    assert all(k.startswith('mano.') or k == 'initialized' for k in missing)
    torch.manual_seed(71)
    frames = torch.randn(16, 3, 256, 256)
    meta = inputs(16)
    meta['center'] = torch.randn(16, 2) * 32
    meta['side'] = torch.arange(110., 126.)
    batch = dict(img=frames[None], center=meta['center'][None], scale=meta['side'][None] / 200,
                 img_focal=meta['focal'][None], img_center=meta['principal'][None])
    with torch.inference_mode():
        expected = upstream(batch)['out']
        actual = HaworPipeline(model)(frames, **meta)
    for key in ('pred_pose', 'pred_rotmat', 'pred_cam', 'pred_shape'):
        print(key, float((expected[key] - actual[key]).abs().max()))
        torch.testing.assert_close(expected[key], actual[key], rtol=1e-5, atol=1e-5)
