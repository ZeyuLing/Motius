"""Verify WHAM on all upstream 3DPW test feature tracks, with paired flip augmentation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from motius.models.wham import WHAMBundle
from motius.pipelines.wham import WHAMPipeline

CKPT = '9835bcbc952221ad72fa72e768e1f4620e96788b12cecd676a3b1dbee057dd66'
FEATURES = 'cccd6023e0dce846a8b9376445fd977fe2caa5868f841821a816a6cb4e37b17e'


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


@torch.inference_mode()
def main():
    from configs.config import cfg
    from lib.data.datasets.dataset_eval import EvalDataset
    from lib.models import build_body_model
    from lib.utils.utils import prepare_batch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg.merge_from_file('configs/yamls/demo.yaml')
    cfg.DEVICE = 'cpu'
    ck = Path('checkpoints/wham_vit_w_3dpw.pth.tar')
    data = Path('dataset/parsed_data/3dpw_test_vit.pth')
    if digest(ck) != CKPT or digest(data) != FEATURES:
        raise ValueError('Unexpected WHAM release bytes')

    body = build_body_model('cpu', cfg.TRAIN.BATCH_SIZE * cfg.DATASET.SEQLEN)
    pipe = WHAMPipeline(WHAMBundle.from_pretrained(ck, checkpoint_sha256=CKPT))
    data = EvalDataset(cfg, '3dpw', 'test', 'vit')
    records = []

    def feed(i, flip):
        x, init, f, kwargs, _ = prepare_batch(data.load_data(i, flip), 'cpu', True)
        kwargs['init_root'] = init[1][:, 0:1, 0].clone()
        kwargs['cam_angvel'].zero_()
        return dict(x=x, inits=init, img_features=f, **kwargs)

    for i in range(len(data)):
        # The original dataset drops one initialization frame. Duplicate the first
        # observation so that every released frame gets a prediction.
        for key, tracks in data.labels.items():
            if key not in ('vid', 'gender'):
                tracks[i] = torch.cat([tracks[i][:1], tracks[i]])
        for key in ('cam_poses', 'pose', 'betas'):
            data.labels[key][i].zero_()
        output = pipe(**feed(i, False), smpl=body, flipped=feed(i, True))
        archive = args.reference / f'{i}.npz'
        record = json.loads(archive.with_suffix('.json').read_text())
        assert digest(archive) == record['output']
        assert record['prov']['checkpoint'] == CKPT and record['prov']['features'] == FEATURES
        assert record['name'] == data.labels['vid'][i]

        errors = {}
        with np.load(archive) as reference:
            ids = np.asarray(data.labels['frame_id'][i][1:])
            np.testing.assert_array_equal(ids, reference['ids'])
            for key in ('poses_body', 'poses_root_world', 'trans_world', 'betas',
                        'poses_root_cam', 'trans_cam'):
                actual = output[key].numpy()
                expected = reference[key]
                if actual.shape != expected.shape or not np.isfinite(actual).all():
                    raise ValueError(key)
                errors[key] = float(np.abs(actual - expected).max())
        print(i, len(ids), errors, flush=True)
        records.append(dict(index=i, frames=len(ids), digest=record['output'], errors=errors))
    with args.output.open('x') as stream:
        json.dump(dict(tracks=records, checkpoint=CKPT, features=FEATURES), stream)
    assert max(max(row['errors'].values()) for row in records) < 1e-4


if __name__ == '__main__':
    main()
