"""No private samples are required to validate protocol registration."""
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('prepare', ROOT / 'tools/prepare_monocular_benchmark.py')
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)
rgb = prepare.rgb


class TestBenchmarks(unittest.TestCase):
    def setUp(self):
        self.sample = dict(sample_id='s05/sequence/1', first_frame=0, frames=3,
                           valid_frames=3, fps=30, rgb_path='a', reference_path='b',
                           rgb_sha256=hashlib.sha256(b'a').hexdigest(),
                           reference_sha256=hashlib.sha256(b'b').hexdigest())

    def test_registered_paths_and_ownership(self):
        owners = json.loads((ROOT / 'docs/datasets/catalog.json').read_text())['datasets']
        protocols = prepare.registry()
        self.assertEqual(len(protocols), 10)
        for key, spec in protocols.items():
            matches = [d['id'] for d in owners if key in d.get('benchmark_protocol_ids', [])]
            self.assertEqual(matches, [spec['dataset']])
            layout = prepare.Layout(rgb.TASK, spec['id'], key)
            self.assertEqual(str(layout.protocol_root), spec['artifact_root'])

    def test_missing_and_invalid(self):
        with self.assertRaises(ValueError):
            rgb.check_rows('wham_pa14_v1', [])
        with self.assertRaises(ValueError):
            rgb.check_rows('emdb2_world24_v1', [dict(self.sample, mask_sha256='0'*64)])
        for field, invalid in [('first_frame', -1), ('valid_frames', 4),
                               ('fps', float('nan')), ('rgb_path', '/a/b'),
                               ('reference_path', '../../a'), ('sample_id', 'a/../b')]:
            with self.assertRaises(ValueError):
                rgb.check_rows('moyo_smplx_v1',
                               [dict(self.sample, split='val', with_hands=True, **{field: invalid})])

    def test_dex_s0(self):
        keys = [f'20200101_{i:06d}' for i in range(100)]
        self.assertEqual(rgb.dex_s0_test(reversed(keys)), keys[4::5])
        with self.assertRaises(ValueError):
            rgb.dex_s0_test(keys[:-1])
        with self.assertRaises(ValueError):
            rgb.check_rows('dexycb_s0_test_v1', [dict(self.sample, sample_id='20201002-subject-08/20200101_000001/'+rgb.SERIALS[0],subject_index=keys)])

    def test_ho3d_wrong_version(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'evaluation.txt'
            p.write_text('ND2/0000\n')
            with self.assertRaises(ValueError):
                rgb.ho3d_order(p)

    def test_artifacts_and_pinning(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            for f in 'ab':
                (p / f).write_bytes(f.encode())
            key = 'arctic_val_ego_v1'
            rows = [dict(self.sample, sample_id=f's05/test_{i}/0') for i in range(34)]
            rgb.check_files(rows, p, p)
            spec = prepare.registry()[key]
            layout = prepare.Layout(rgb.TASK, spec['id'], key, p)
            rgb.install(layout, spec, rows, verified_files=True)
            self.assertEqual(layout.validate(require_manifest=True), [])
            with self.assertRaises(ValueError):
                rgb.install(layout, spec, rows[::-1], verified_files=True)
            with self.assertRaises(ValueError):
                rgb.check_rows('arctic_val_exo_v1', rows)
            with self.assertRaises(ValueError):
                rgb.check_rows(key, rows+rows)
            (p / 'a').write_bytes(b'x')
            with self.assertRaises(ValueError):
                rgb.check_files(rows, p, p)


if __name__ == '__main__':
    unittest.main()
