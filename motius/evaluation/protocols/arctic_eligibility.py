"""Map ARCTIC's released evaluation subset onto the uninterrupted RGB timeline.

Call validation_masks(rows, split) with a Motius ARCTIC manifest and the
trusted, locally loaded p1_val or p2_val dictionary. Feed all RGB frames to
the model. Only use the returned masks when scoring. The masks never depend
on a method's ability to detect a hand.
"""
from collections import defaultdict
from typing import Iterable

import numpy as np


# Counts were verified on the released s05 files, not on resampled training crops.
# Order is input frames, listed, is_valid, left, right, both.
COUNTS = {
    'p1': (207064, 201624, 201537, 156917, 171006, 142451),
    'p2': (25883, 25203, 24551, 18916, 20005, 16791),
}


def track_masks(row: dict, image_ids: list[int], camera: dict) -> dict:
    """Keep image indices, reference array indices and view indices distinct."""
    view = int(row['sample_id'].split('/')[-1])
    n = row['frames']
    if view not in range(9) or n <= 0:
        raise ValueError('Invalid ARCTIC camera or track length')
    ids = np.asarray(image_ids)
    if ids.ndim != 1 or ids.dtype.kind not in 'iu' or not len(ids):
        raise ValueError('Expected integer image IDs in the official split')
    local = ids.astype(np.int64) - row['first_frame']
    if np.any(local < 0) or np.any(local >= n) or len(np.unique(local)) != len(ids):
        raise ValueError('Repeated or out-of-bounds ARCTIC image')
    ref = row.get('reference_start', 0)
    if ref < 0:
        raise ValueError('Invalid annotation start')
    listed = np.zeros(n, dtype=bool)
    listed[local] = True

    def flags(key):
        matrix = np.asarray(camera[key])
        if matrix.ndim != 2 or matrix.shape[0] < ref + n or matrix.shape[1] != 9:
            raise ValueError(f'Invalid annotation dimensions for {key}')
        side = matrix[ref:ref + n, view]
        if not np.all((side == 0) | (side == 1)):
            raise ValueError(f'Non-binary ARCTIC mask in {key}')
        return side.astype(bool)

    valid = listed & flags('is_valid')
    left = valid & flags('left_valid')
    right = valid & flags('right_valid')
    return dict(listed=listed, valid=valid, left=left, right=right, both=left & right)


def validation_masks(rows: Iterable[dict], split: dict, protocol: str) -> dict:
    """Return per-view masks indexed by the original sample ID and frame."""
    if protocol not in COUNTS:
        raise ValueError('Expected ARCTIC p1 or p2 validation')
    grouped = defaultdict(list)
    for image in split['imgnames']:
        subject, take, view, filename = str(image).split('/')[-4:]
        if not filename.endswith('.jpg') or not filename[:-4].isdigit():
            raise ValueError('Invalid ARCTIC image name')
        grouped[f'{subject}/{take}/{view}'].append(int(filename[:-4]))

    masks = {}
    for row in rows:
        key = row['sample_id']
        take, view = key.rsplit('/', 1)
        if key in masks or not take.startswith('s05/') or (view == '0') != (protocol == 'p2'):
            raise ValueError('Unexpected ARCTIC validation track')
        masks[key] = track_masks(row, grouped.pop(key, []), split['data_dict'][take]['cam_coord'])
    if grouped or len(masks) != (272 if protocol == 'p1' else 34):
        raise ValueError('RGB views do not match the official ARCTIC split')
    totals = (sum(len(m['listed']) for m in masks.values()),) + tuple(
        sum(int(m[k].sum()) for m in masks.values())
        for k in ('listed', 'valid', 'left', 'right', 'both')
    )
    if totals != COUNTS[protocol]:
        raise ValueError(f'Unexpected ARCTIC {protocol} eligibility counts {totals}')
    return masks
