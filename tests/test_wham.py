"""CPU migration checks, with an optional independent official source comparison."""
import hashlib
import os
from types import SimpleNamespace

import pytest
import torch

from motius.models.wham import WHAMBundle
from motius.pipelines.wham import WHAMPipeline
from motius.pipelines.wham.pipeline import rotation


class Geometry(torch.nn.Module):
    """Deterministic test double for the licensed SMPL layer, shared by both implementations."""

    def get_output(self, body_pose, global_orient, betas, pose2rot=False):
        points = (global_orient @ body_pose[:, :4, :, :1]).squeeze(-1)
        return SimpleNamespace(feet=points, body_pose=body_pose, global_orient=global_orient,
                               betas=betas, vertices=points)

    def forward(self, pose, shape, cam, **kwargs):
        R = rotation(pose.reshape(-1, 24, 6))
        out = self.get_output(R[:, 1:], R[:, :1], shape.reshape(-1, 10))
        out.full_cam = cam.reshape(-1, 3)
        return out


def inputs(b, t):
    x = torch.randn(b, t, 37)
    initial = torch.randn(b, 1, 88), torch.randn(b, 1, 24, 6)
    data = dict(x=x, inits=initial, mask=torch.rand(b, t, 17) > .55,
                img_features=torch.randn(b, t, 8), init_root=torch.randn(b, 1, 6),
                cam_angvel=torch.randn(b, t, 6))
    data["img_features"][0, 0] = 0
    return data


SMALL = dict(d_embed=16, n_layers=2, d_feat=8)


def test_wham_roundtrip(tmp_path):
    path = tmp_path / "wham.pt"
    bundle = WHAMBundle(**SMALL)
    torch.save({"model": bundle.state_dict()}, path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    pipe = WHAMPipeline.from_pretrained(path, bundle_kwargs=dict(**SMALL, checkpoint_sha256=sha))
    data = inputs(2, 5)
    before = data["x"].clone()
    out = pipe(**data, smpl=Geometry())
    assert torch.equal(before, data["x"])
    assert out["trans_world"].shape == (2, 5, 3)
    assert torch.isfinite(out["trans_world"]).all()
    with pytest.raises(ValueError, match="digest"):
        WHAMBundle.from_pretrained(path, checkpoint_sha256="0"*64)
    torch.save({"model": {"smpl.betas": torch.zeros(10)}}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        WHAMBundle.from_pretrained(path, checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   **SMALL)


@pytest.mark.skipif(not os.environ.get("WHAM_REFERENCE"), reason="requires pinned official WHAM")
@pytest.mark.parametrize("batch,frames,refine,y_up", [(1, 7, False, False), (2, 4, True, False),
                                                     (1, 9, True, True)])
def test_source(batch, frames, refine, y_up):
    from lib.models.wham import Network
    torch.manual_seed(20261215)
    body = Geometry()
    source = Network(body, **SMALL).eval()
    model = WHAMBundle(**SMALL)
    model.load_state_dict(source.state_dict(), strict=True)
    data = inputs(batch, frames)
    options = dict(refine_traj=refine, return_y_up=y_up)
    with torch.inference_mode():
        out = WHAMPipeline(model)(**data, **options, smpl=body)
        ref = source(**data, **options)
    assert out.keys() == ref.keys()
    for name in out:
        torch.testing.assert_close(out[name], ref[name], atol=0, rtol=0, msg=name)


@pytest.mark.skipif(not os.environ.get("WHAM_VIT_3DPW"), reason="requires released WHAM checkpoint")
def test_wham_vit_checkpoint():
    from lib.models.wham import Network
    torch.manual_seed(20261215)
    body = Geometry()
    net = WHAMBundle.from_pretrained(os.environ["WHAM_VIT_3DPW"],
                                     checkpoint_sha256="9835bcbc952221ad72fa72e768e1f4620e96788b12cecd676a3b1dbee057dd66")
    source = Network(body, d_feat=1024).eval()
    source.load_state_dict(net.state_dict(), strict=True)
    data = inputs(1, 31)
    data["img_features"] = torch.randn(1, 31, 1024)
    with torch.inference_mode():
        out = WHAMPipeline(net)(**data, smpl=body, refine_traj=True, return_y_up=True)
        ref = source(**data, refine_traj=True, return_y_up=True)
    assert out.keys() == ref.keys()
    for key in out:
        torch.testing.assert_close(out[key], ref[key], atol=0, rtol=0, msg=key)



def test_paired_flip():
    from motius.pipelines.wham.pipeline import average_flipped

    eye = torch.eye(3)[:2].reshape(6)
    pose = eye.repeat(1, 4, 24)
    normal = dict(pose=pose, betas=torch.ones(1, 4, 10), contact=torch.zeros(1, 4, 4))
    paired = dict(pose=pose.clone(), betas=-normal['betas'], contact=torch.arange(4.).expand(1, 4, 4))
    combined = average_flipped(normal, paired)
    torch.testing.assert_close(combined['pose'], pose)
    assert combined['betas'].count_nonzero() == 0
    torch.testing.assert_close(combined['contact'][0, 0], torch.tensor([1., 1.5, 0., .5]))
    with pytest.raises(ValueError, match='align'):
        average_flipped(normal, dict(paired, pose=pose[:, :-1]))
    out = WHAMPipeline(WHAMBundle(**SMALL).eval())(**inputs(2, 5), smpl=Geometry(),
                                                 flipped=inputs(2, 5))
    assert torch.isfinite(out['trans_world']).all()
