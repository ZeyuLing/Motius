"""Isolate tensor weights from the pinned trusted Lightning release."""
import argparse
import hashlib
from pathlib import Path

import torch

RELEASE = '4d1cc43853c190d6f2c10d9b6295c73109f0faf9ef41ac817a2b31d94b4823f2'


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if checksum(args.checkpoint) != RELEASE:
        raise ValueError('Expected exact official HaWoR checkpoint')
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    weights = {k: v for k, v in payload['state_dict'].items()
               if k.startswith(('st_module.', 'backbone.', 'motion_module.', 'mano_head.'))}
    if not weights or not all(isinstance(x, torch.Tensor) for x in weights.values()):
        raise ValueError('Expected tensor parameters')
    with args.output.open('xb') as stream:
        torch.save(weights, stream)
    print(checksum(args.output))


if __name__ == '__main__':
    main()
