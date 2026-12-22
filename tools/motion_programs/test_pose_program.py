import unittest

import numpy as np

from pose_program import pack, play, read


class PoseProgramTests(unittest.TestCase):
    def setUp(self):
        self.p = np.r_[-1, 0, 0, 0, np.arange(3, 23)]
        self.b = np.tile([0.0, 0.0, 0.1], (24, 1))
        self.q = np.zeros((19, 24, 4))
        self.q[:, :, 3] = 1
        self.q[8:] *= -1
        self.root = np.zeros((19, 3))
        self.root[:, 0] = np.arange(19) * 0.01

    def bake(self):
        return pack(
            self.p,
            self.b,
            np.arange(24),
            19,
            np.array([0, 8, 18]),
            self.root,
            self.q,
            {"edit": {"start": 2, "focus": 8, "end": 15}},
        )

    def test_edit(self):
        buf = self.bake()
        base = play(buf)
        delay = play(buf, amount=0.45)
        turned = play(buf, angle=30)
        np.testing.assert_allclose(base["local"], np.tile(np.eye(3), (19, 24, 1, 1)))
        np.testing.assert_allclose(delay["xyz"][delay["focus"]], base["xyz"][8])
        self.assertGreater(delay["focus"], 8)
        np.testing.assert_allclose(turned["xyz"][:, :4], base["xyz"][:, :4])
        self.assertGreater(
            np.linalg.norm(turned["xyz"][8, -1] - base["xyz"][8, -1]), 0.1
        )
        for result in [delay, turned]:
            np.testing.assert_array_equal(
                result["xyz"][[0, 2, 15, 18]], base["xyz"][[0, 2, 15, 18]]
            )
        self.assertEqual(len(play(buf, slow=4)["xyz"]), 23)

    def test_invalid(self):
        buf = self.bake()
        with self.assertRaises(ValueError):
            read(buf[:-1])
        with self.assertRaises(ValueError):
            play(buf, slow=-5)
        with self.assertRaises(ValueError):
            play(buf, amount=0.99)
        self.p[4] = 4
        with self.assertRaises(ValueError):
            read(self.bake())
