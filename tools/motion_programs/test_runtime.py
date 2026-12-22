"""Synthetic tests. Run in this directory using python -m unittest."""

import unittest
from copy import deepcopy

import numpy as np

from edit_motion import apply_channels, compose, evaluate_edit, fk73, program
from geometry import hits
from plan import variants
from scene import aim, constraints, curve, rot


class RuntimeTests(unittest.TestCase):
    def test_clamped_knots(self):
        x = curve(np.arange(8), [[1, 1], [4, 2], [6, 0]])[:, 0]
        np.testing.assert_allclose(x[[0, 1, 4, 6, 7]], [1, 1, 2, 0, 0])
        with self.assertRaises(ValueError):
            curve(np.arange(3), [[1, 0], [1, 2]])

    def test_ray(self):
        np.testing.assert_allclose(
            aim([0, 1, 0], [0, -1, 0]) @ [0, 1, 0], [0, -1, 0], atol=1.0e-9
        )

    def test_rigid_grasp(self):
        p = {
            "frames": 10,
            "root": [[0, 0, 1, 0]],
            "objects": {
                "load": {
                    "type": "box",
                    "angles": [[0, 0, 0], [9, 90, 0]],
                    "size": [0.6, 0.2, 0.2],
                    "grip_z": 0,
                    "offset": [[0, 0, 0, 0]],
                }
            },
            "links": [
                {
                    "hand": "L",
                    "object": "load",
                    "anchor": "L",
                    "frames": [2, 6],
                    "kind": "rigid",
                    "grip_xyz": [0, 0, 0],
                }
            ],
        }
        objects, links = constraints(p)
        active, _, pt, rotations = links["L"]
        self.assertEqual(active.sum(), 5)
        np.testing.assert_allclose(
            pt[[0, -1]], [[0.3, 1, 0], [0, 1, -0.3]], atol=1.0e-9
        )
        np.testing.assert_allclose(rotations, objects["load"][1])
        self.assertEqual(len(list(variants(p))), 1)
        p["links"].append(deepcopy(p["links"][0]))
        with self.assertRaises(ValueError):
            constraints(p)

    def test_segment_interior(self):
        x = np.zeros((1, 24, 3))
        x[:, :, 0] = 1
        transform = np.concatenate([np.eye(3), np.zeros((3, 1))], axis=1)[None]
        p = {"objects": {"load": {"type": "box", "size": [1, 1, 1]}}}
        m = {"xyz": x, "load": transform}
        self.assertFalse(hits(p, m).any())
        x[:, 1, 0] = -1
        self.assertTrue(hits(p, m)[0, 0])
        x[:, :, 1] = 0.5
        self.assertFalse(hits(p, m).any())

    def test_face(self):
        t = np.arange(6) * 0.1
        self.assertIsNone(apply_channels(None, t))
        x = np.zeros((6, 2))
        y = apply_channels(x, t, {"channel": 1, "keys": [[0.1, 0.3], [0.4, 0.6]]})
        np.testing.assert_allclose(y[:, 1], [0, 0.3, 0.4, 0.5, 0.6, 0])
        self.assertFalse(x.any())

    def test_travel_frame(self):
        n = 40
        p = np.arange(73) - 1
        p[63] = p[68] = 0
        b = np.zeros((73, 3))
        b[1] = [0, 0, 0.11]
        b[2:63, 2] = 0.008
        b[3, 1] = 0.2
        for hip, sign in [(63, 1), (68, -1)]:
            b[hip] = [0.1 * sign, 0, 0]
            b[hip + 1 : hip + 3, 2] = -0.43
            b[hip + 3 : hip + 5, 1] = 0.08
        g = np.tile(np.array([[-1.0, 0, 0], [0, 0, 1], [0, 1, 0]]), (n, 73, 1, 1))
        g = rot(1, np.linspace(-28, 35, n))[:, None] @ g
        g[:, 16] = g[:, 16] @ rot(0, np.linspace(0, 40, n))
        d = {
            "b": b,
            "p": p,
            "t": np.arange(n) / 30,
            "g": g,
            "xyz": fk73(np.zeros((n, 3)), g, p, b),
        }
        spec = program("test")
        spec["replace"]["heading"] = 45
        m = compose(spec, d)
        score = evaluate_edit(spec, m, d)
        self.assertNotIn("face", m)
        self.assertLess(score["upper_max_mm"], 1.0e-6)
        self.assertLess(score["stance_slip_mm_s"], 1.0e-6)
        self.assertLess(score["fingers_max_deg"], 1.0e-6)
        self.assertGreater(
            evaluate_edit(spec, compose(spec, d, "local"), d)["wrist_mean_mm"], 1.0e-6
        )

    def test_finger_edit_is_local(self):
        from edit_motion import edit_digits, geodesic

        t = np.linspace(0, 1, 11)
        local = np.tile(np.eye(3), (11, 73, 1, 1))
        original = local.copy()
        spec = {
            "finger_curve": {
                "joint": 29,
                "axis": 0,
                "keys": [[0.2, 0], [0.4, 15], [0.7, 0]],
            }
        }
        edit_digits(spec, local, t)
        angle = geodesic(local, original)
        self.assertAlmostEqual(angle[:, 29].max(), 15)
        self.assertFalse(np.delete(angle, 29, axis=1).any())
        spec["finger_curve"]["joint"] = 12
        with self.assertRaises(ValueError):
            edit_digits(spec, local, t)

    def test_optional_curves(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from runtime import run

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rig.txt"
            b = np.zeros((24, 3))
            b[1:, 0] = 0.09
            b[4:6, 0] = 0.4
            b[7:9, 0] = 0.42
            b[18:22, 0] = 0.29
            np.savetxt(path, b)
            p = {
                "frames": 11,
                "fps": 10,
                "objects": {},
                "links": [],
                "root": [[0, 0, 0.88, 0]],
                "body": [[0, 0, 0, 0]],
                "feet": [[[0, 0.12, 0.12, 0]], [[0, -0.12, 0.12, 0]]],
                "arms": [[[0, 0.2, 0, 0.3]], [[0, -0.2, 0, 0.3]]],
            }
            _, a, _ = run(p, path)
            self.assertNotIn("face", a)
            p["face_curves"] = {"blink": [[0.1, 0], [0.2, 1], [0.3, 0]]}
            _, m, _ = run(p, path)
            self.assertEqual(m["face"][2, 0], 1)
            np.testing.assert_array_equal(m["xyz"], a["xyz"])
