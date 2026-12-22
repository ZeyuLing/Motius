import unittest

import numpy as np

import control_flow as cf
from contact_edit import pin_wrists, transfer_upper_body


class EditTests(unittest.TestCase):
    def setUp(self):
        self.g = np.tile(np.eye(3), (12, 73, 1, 1))
        self.root = np.zeros((12, 3))
        self.b = np.zeros((73, 3))
        self.b[10:13, 0] = [0.16, 0.3, 0.26]
        self.b[37:40, 0] = [-0.16, -0.3, -0.26]
        self.point = np.tile([0.46, 0.10, 0.19], (12, 1))

    def test_two_hands(self):
        paths = {12: self.point, 39: -self.point}
        g = pin_wrists(self.g, self.b, self.root, 3, 8, paths, fade=2)
        x = cf.source_positions(g, self.b, self.root)
        for wrist, target in paths.items():
            np.testing.assert_allclose(x[3:9, wrist], target[3:9], atol=1e-6)
        np.testing.assert_array_equal(g[[0, 11]], self.g[[0, 11]])
        np.testing.assert_array_equal(
            g[:, [0, 4, 12, 39, 70]], self.g[:, [0, 4, 12, 39, 70]]
        )

    def test_unreachable(self):
        with self.assertRaises(ValueError):
            pin_wrists(self.g, self.b, self.root, 2, 3, {12: 10 * self.point})

    def test_transfer(self):
        q = self.g.copy()
        q[:, 0] = cf.exp(np.tile([0, 0.8, 0], (12, 1)))
        b = transfer_upper_body(self.g, q)
        np.testing.assert_allclose(b[:, 0] @ b[:, 1], self.g[:, 1], atol=1e-7)
        np.testing.assert_array_equal(b[:, 0], q[:, 0])
        np.testing.assert_array_equal(b[:, 63:], q[:, 63:])
