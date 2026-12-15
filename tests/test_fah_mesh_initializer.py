import os

import pytest
import torch

from motius.models.fah import FahMeshInitializer


def test_initializer(tmp_path):
    model = FahMeshInitializer().eval()
    vertices = torch.zeros(2, 778, 3)
    joints = torch.zeros(2, 21, 3)
    rotations = torch.eye(3).repeat(2, 1, 1)
    vertices[:, 4] = torch.tensor([1., 2., 3.])
    inputs = model.canonicalize(vertices + 3, joints + 3, rotations)
    assert inputs.shape == (2, 648)
    assert torch.equal(inputs[:, 3:6], vertices[:, 4])
    result = model(inputs, torch.zeros(2, 45))
    assert [v.shape[-1] for v in result] == [45, 10, 3, 3]
    with pytest.raises(ValueError, match='surface'):
        model(inputs[:, :647], torch.zeros(2, 45))
    broken = tmp_path / 'x.pt'
    broken.write_bytes(b'bad')
    with pytest.raises(ValueError, match='digest'):
        model.from_checkpoint(broken)


@pytest.mark.skipif(not os.environ.get('FAH_MESH_FITTER'), reason='requires release fitter')
def test_original():
    from train.mesh_fitter import Fitter

    path = os.environ['FAH_MESH_FITTER']
    model = FahMeshInitializer.from_checkpoint(path)
    reference = Fitter(648).eval()
    reference.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    data, pose = torch.randn(5, 648), torch.randn(5, 45)
    for a, b in zip(model(data, pose), reference(data, pose)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)



def test_paired_boxes(tmp_path):
    import numpy as np
    from runpy import run_path
    from pathlib import Path

    read_track = run_path(str(Path(__file__).parents[1] / 'tools/run_fah_paired.py'))['read_track']

    track = tmp_path / 'clip.npz'
    data = dict(rgb=np.zeros((2, 16, 16, 3), np.uint8), center=np.full((2, 2), 8.),
                side=np.full(2, 10.), right=False, intrinsics=np.tile(np.eye(3), (2, 1, 1)),
                ids=np.arange(2))
    np.savez(track, **data)
    assert read_track(track)[3] is False
    with pytest.raises(ValueError, match='unique'):
        np.savez(track, **dict(data, ids=np.zeros(2, int)))
        read_track(track)
    with pytest.raises(ValueError, match='positive'):
        np.savez(track, **dict(data, side=np.zeros(2)))
        read_track(track)
