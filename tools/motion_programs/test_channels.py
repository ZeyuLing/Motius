"""Tests use synthetic offsets and generated tracks only."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from channels import bindings, poses, render, splice, transforms
from runtime import run
from scene import I, P, rot


class ChannelTests(unittest.TestCase):
    def setUp(self):
        self.n = 20
        self.eye = np.tile(I, (self.n, 1, 1))
        self.root = np.tile([0.0, 0.93, 0.0], (self.n, 1))
        self.b = np.tile([0.1, 0.0, 0.0], (len(P), 1))
        self.b[[4, 5, 7, 8], 0] = 0.43
        self.b[[18, 19, 20, 21], 0] = 0.28
        self.b[0] = 0
        self.spec = {
            "root": [[0, 0, 0.93, 0]],
            "body": [[0, 0, 0, 0]],
            "arms": [[[0, 0.2, 0, 0]], [[0, -0.2, 0, 0]]],
            "feet": [[[0, 0.1, 0.07, 0]], [[0, -0.1, 0.07, 0]]],
            "frames": [
                {
                    "id": "x",
                    "parent": "world",
                    "p": [[0, 0, 1, 0.3]],
                    "r": [[0, 0, 0, 0], [19, 0, 0, 360]],
                },
                {
                    "id": "y",
                    "parent": "x",
                    "p": [[0, 0.1, 0, 0]],
                    "r": [[0, 0, 0, 0]],
                    "size": [0.1, 0.2, 0.1],
                },
                {"id": "z", "parent": "R", "p": [[0, 0, 0, 0]], "r": [[0, 0, 0, 0]]},
            ],
            "pins": [
                {"hand": "R", "to": "x", "at": [0, 0, 0], "span": [1, 3]},
                {"hand": "R", "to": "y", "at": [0, 0, 0], "span": [15, 18]},
            ],
        }

    def test_frame_composition(self):
        f = transforms(self.spec, self.root, self.eye)
        self.assertNotIn("z", f)
        a, _, target, _ = bindings(self.spec["pins"], f, 20)["R"]
        np.testing.assert_array_equal(np.flatnonzero(a), [1, 2, 3, 15, 16, 17, 18])
        np.testing.assert_allclose(target[2], [0, 1, 0.3])
        np.testing.assert_allclose(target[16], f["y"][0][16])
        np.testing.assert_allclose(np.linalg.norm(f["x"][0] - f["y"][0], axis=1), 0.1)
        motion = render(self.spec, 20, self.b)
        np.testing.assert_allclose(motion["transforms"]["z"][0], motion["xyz"][:, 21])
        self.assertTrue(motion["budget"])
        self.assertEqual(len(motion["errors"]), 2)

    def test_bad_programs(self):
        self.spec["pins"][0]["to"] = "z"
        with self.assertRaises(ValueError):
            render(self.spec, 20, self.b)
        self.spec["pins"][0].update(to="x", span=[2, 12])
        with self.assertRaises(ValueError):
            render(self.spec, 20, self.b)
        self.spec["pins"] = []
        self.spec["frames"][0]["parent"] = "y"
        with self.assertRaises(ValueError):
            render(self.spec, 20, self.b)
        self.spec["frames"] = []
        self.spec["body"] = [[0, 0, 0]]
        with self.assertRaises(ValueError):
            render(self.spec, 20, self.b)

    def test_splice(self):
        p = [-1, 0, 1, 2, 0]
        b = self.b[:5]
        a = np.tile(I, (20, 5, 1, 1))
        base = poses(self.root, a, b, p)
        a[:, 0] = rot(1, 75)
        a[:, 1] = rot(2, 10)
        a[:, 2] = rot(0, 19)
        src = poses(2 * self.root, a, b, p)
        for space in ["local", "world"]:
            m = splice(base, src, [1, 2, 3], b, p, space=space)
            key = space.replace("world", "global") + "_rot"
            np.testing.assert_allclose(m[key][:, 1:4], src[key][:, 1:4], atol=1e-9)
            np.testing.assert_allclose(m["xyz"][:, 4], base["xyz"][:, 4])
        with self.assertRaises(ValueError):
            poses(self.root, a, b, [-1, 0, 2, 2, 1])
        with self.assertRaises(ValueError):
            poses(self.root, -a, b, p)

    def test_runtime(self):
        with TemporaryDirectory() as tmp:
            b = Path(tmp) / "offsets.txt"
            np.savetxt(b, self.b)
            program = {"channels": self.spec, "frames": 20, "fps": 30}
            _, m, s = run(program, b)
            self.assertEqual(m["object_positions"].shape, (20, 3, 3))
            self.assertEqual(m["object_rotations"].shape, (20, 3, 3, 3))
            self.assertTrue(all(v.dtype != object for v in m.values()))
            self.assertEqual(len(s["pin_errors_mm"]), 2)
            program["channels"] = dict(self.spec, pins=[], frames=[])
            _, m, s = run(program, b)
            self.assertEqual(m["object_positions"].shape, (20, 0, 3))
