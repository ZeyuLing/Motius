import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'arctic_eligibility', ROOT / 'motius/evaluation/protocols/arctic_eligibility.py'
)
arctic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(arctic)


class ArcticEligibilityTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(sample_id='s05/take/3', first_frame=1, frames=5)
        self.cam = {k: np.ones((5, 9)) for k in ('is_valid', 'left_valid', 'right_valid')}

    def test_visibility_keeps_original_frame_axis(self):
        self.cam['is_valid'][2, 3] = 0
        self.cam['left_valid'][1, 3] = 0
        self.cam['right_valid'][3, 3] = 0
        masks = arctic.track_masks(self.row, [2, 3, 4, 5], self.cam)
        np.testing.assert_equal(masks['listed'], [0, 1, 1, 1, 1])
        np.testing.assert_equal(masks['valid'], [0, 1, 0, 1, 1])
        np.testing.assert_equal(masks['left'], [0, 0, 0, 1, 1])
        np.testing.assert_equal(masks['right'], [0, 1, 0, 0, 1])
        np.testing.assert_equal(masks['both'], [0, 0, 0, 0, 1])

    def test_bad_split_or_mask(self):
        for ids in ([0], [6], [1, 1], [1.5], []):
            with self.assertRaises(ValueError):
                arctic.track_masks(self.row, ids, self.cam)
        self.cam['is_valid'][2, 3] = np.nan
        with self.assertRaises(ValueError):
            arctic.track_masks(self.row, [3], self.cam)

    def test_wrong_view_or_incomplete_protocol(self):
        split = dict(imgnames=['s05/take/3/00001.jpg'],
                     data_dict={'s05/take': {'cam_coord': self.cam}})
        for protocol in ('p1', 'p2', 'test'):
            with self.assertRaises(ValueError):
                arctic.validation_masks([self.row], split, protocol)


if __name__ == '__main__':
    unittest.main()
