"""Private, split-locked manifests for monocular RGB evaluation.

The framework's public camera leaderboard uses a separate sample contract.
This module uses only the standard library so manifest preparation works on
machines without a GPU runtime or licensed model files.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Iterable

TASK = 'monocular_motion_capture'
# SHA-256 of the sorted sample_id:mask_sha256 lines, with no trailing newline.
# This also pins the three tracks that participate in both EMDB benchmarks.
BODY = {
    'wham_pa14_v1': (37, 34561, 'a17d9532dd1dd36f62dcfc34d96b89994c425be9e26148f7521be9dba7c3d74a'),
    'emdb1_pa24_v1': (17, 24117, '692447217371d3c14159280f330d98b2fca2764d830acbcc3fe6bf7e8e8b8979'),
    'emdb2_world24_v1': (25, 43129, 'f1d95c0af0cedc08c8882800773b682914ee39b38e52f71c18e0ddef17889b6e'),
    'rich_test_body191_v1': (191, 106446, '9267e25f8a737c32d0de9e816da58c2df7134a3de016fbdb182009bf706ee26b'),
}
SERIALS = (
    '836212060125', '839512060362', '840412060917', '841412060263',
    '932122060857', '932122060861', '932122061900', '932122062010',
)
HO3D_INDEX = '9d1cfba802fdcd5f34b29998f351d97046e4d7888ca2512d8918e6b226312aaa'


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def dex_s0_test(sequences: Iterable[str]) -> list[str]:
    """Apply NVlabs' sequence_ind rule before filtering any frames or views."""
    keys = sorted(sequences)
    if len(set(keys)) != 100 or len(keys) != 100:
        raise ValueError('S0 requires the complete 100-sequence subject index')
    if not all(re.fullmatch(r'\d{8}_\d{6}', key) for key in keys):
        raise ValueError('Invalid DexYCB sequence name')
    return keys[4::5]


def ho3d_order(path: Path) -> list[str]:
    if digest(path) != HO3D_INDEX:
        raise ValueError('Use the unmodified HO3D v3 evaluation.txt')
    keys = path.read_text().splitlines()
    if len(set(keys)) != 20137 or len(keys) != 20137:
        raise ValueError('Incomplete HO3D v3 evaluation')
    return keys


def safe_key(value: str) -> str:
    if not isinstance(value, str) or any(
        not re.fullmatch(r'[A-Za-z0-9_@.+-]+', part) or part in ('.', '..')
        for part in value.split('/')
    ):
        raise ValueError(f'Expected a relative dataset key, got {value!r}')
    return value


def check_rows(protocol: str, rows: list[dict]) -> None:
    if not rows:
        raise ValueError('Empty benchmark')
    keys = [safe_key(row['sample_id']) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate sample')
    for row in rows:
        if any(type(row[k]) is not int for k in ('frames', 'valid_frames', 'first_frame')):
            raise ValueError('Frame counts and indices must be integers')
        if not 0 < row['valid_frames'] <= row['frames'] or row['first_frame'] < 0:
            raise ValueError('Invalid frame interval or validity count')
        if not math.isfinite(row['fps']) or row['fps'] <= 0:
            raise ValueError('Missing source rate')
        for field in ('rgb', 'reference'):
            safe_key(row[f'{field}_path'])
            if not re.fullmatch('[0-9a-f]{64}', row[f'{field}_sha256']):
                raise ValueError(f'Missing {field} checksum')
    if protocol in BODY:
        count, valid, signature = BODY[protocol]
        entries = sorted(row['sample_id'] + ':' + row['mask_sha256'] for row in rows)
        actual = hashlib.sha256('\n'.join(entries).encode()).hexdigest()
        if (len(keys), sum(r['valid_frames'] for r in rows), actual) != (count, valid, signature):
            raise ValueError('Body sample membership, validity or frame masks changed')
    elif protocol == 'dexycb_s0_test_v1':
        subjects = {}
        for row in rows:
            subject, sequence, serial = row['sample_id'].split('/')
            if not re.fullmatch(r'\d{8}-subject-(?:0[3-9]|10)', subject):
                raise ValueError('Wrong S0 subject')
            if serial not in SERIALS or sequence not in dex_s0_test(row['subject_index']):
                raise ValueError('Wrong S0 split or camera')
            previous = subjects.setdefault(subject, row['subject_index'])
            if previous != row['subject_index']:
                raise ValueError('Inconsistent DexYCB subject index')
        if len(keys) != 1280 or {s[-2:] for s in subjects} != {f'{i:02}' for i in range(3, 11)}:
            raise ValueError('Incomplete S0 test')
    elif protocol == 'ho3d_v3_evaluation_v1':
        if len(rows) != 20137 or any(r['frames'] != 1 for r in rows):
            raise ValueError('Incomplete HO3D frames')
        if hashlib.sha256(('\n'.join(keys)+'\n').encode()).hexdigest() != HO3D_INDEX:
            raise ValueError('Preserve official submission order')
    elif protocol in {'arctic_val_exo_v1', 'arctic_val_ego_v1'}:
        views = range(1, 9) if 'exo' in protocol else [0]
        takes = {key.rsplit('/', 1)[0] for key in keys}
        if len(takes) != 34 or any(not t.startswith('s05/') for t in takes):
            raise ValueError('Use all s05 validation takes')
        if set(keys) != {f'{t}/{v}' for t in takes for v in views}:
            raise ValueError('Missing or incorrect ARCTIC view')
    elif protocol == 'moyo_smplx_v1':
        if not all(r['split'] == 'val' and type(r['with_hands']) is bool for r in rows):
            raise ValueError('MOYO needs the release-defined validation and hand flags')
        if not any(r['with_hands'] for r in rows):
            raise ValueError('No MOYO hand-marker cohort')
    elif protocol == 'rich_test_smplx_v1':
        if not all(k.startswith('test@') and r['articulated_hands'] is True
                   for k, r in zip(keys, rows)):
            raise ValueError('RICH requires articulated SMPL-X test annotations')
    else:
        raise ValueError('Unknown benchmark protocol')


def check_files(rows: list[dict], rgb_root: Path, reference_root: Path) -> None:
    """Recheck staged bytes once per unique asset, including shared archives."""
    seen = {}
    for row in rows:
        for field, root in [('rgb', rgb_root), ('reference', reference_root)]:
            path = (root / safe_key(row[f'{field}_path'])).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError('Symlink escapes data root')
            if path not in seen:
                seen[path] = digest(path)
            if seen[path] != row[f'{field}_sha256']:
                raise ValueError(f"Stale {field} for {row['sample_id']}")


def install(layout, spec: dict, rows: list[dict], *, verified_files: bool) -> Path:
    """Write only under the canonical artifact root. Never replace another cohort."""
    check_rows(spec['protocol_id'], rows)
    if (layout.task_id, layout.benchmark_id, layout.protocol_id) != (
        TASK, spec['id'], spec['protocol_id']
    ):
        raise ValueError('Wrong benchmark directory')
    blob = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows).encode()
    signature = hashlib.sha256(blob).hexdigest()
    path = layout.protocol_manifest
    if path.exists() and path.read_bytes() != blob:
        raise ValueError('Immutable manifest already exists')
    layout.init_protocol(dict(dataset=spec['dataset'], split=spec['split'],
                              selection=spec['selection'], metrics=spec['metrics'],
                              samples=len(rows), frames=sum(r['frames'] for r in rows),
                              valid_frames=sum(r['valid_frames'] for r in rows),
                              manifest_sha256=signature, local_files_verified=verified_files,
                              publishable=False))
    if not path.exists():
        with path.open('xb') as dst:
            dst.write(blob)
    errors = layout.validate(require_manifest=True)
    if errors:
        raise ValueError(errors)
    return path
