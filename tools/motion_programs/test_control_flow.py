"""Tests using synthetic controls and no checkpoints."""

import io
import unittest

import numpy as np

from control_flow import compile_program, context, decode, digits, six, unsix


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((17, 73, 3))
        self.x[:, 4, 1] = 0.45
        self.x[6, 12, 0] = 0.3
        self.R = np.tile(np.eye(3), (17, 73, 1, 1))
        self.plan = {
            "keys": [0, 16],
            "poses": [1, 3, 4, 9, 12, 14],
            "focus": 8,
            "intent": "reach",
            "phases": [[0, "start"], [6, "reach"]],
            "relations": [["Lfoot", 2, 6]],
        }

    def compile(self, hints):
        z = compile_program(self.x, self.R, self.plan, with_hints=hints)
        f = io.BytesIO()
        np.savez_compressed(f, **z)
        f.seek(0)
        return decode(f)

    def test_shared_controls(self):
        d, e = self.compile(False), self.compile(True)
        self.assertIsNone(d["pose"])
        self.assertIn(6, d["h"])
        self.assertIn(8, e["pose_frames"])
        self.assertEqual(e["pose"].shape, (6, 22, 3, 3))
        self.assertEqual(d["X"].shape, (17, 13, 3))
        self.assertEqual(e["V"].shape, (17, 7, 3))
        self.assertEqual(context(d["cond"]).shape, (17, 332))
        np.testing.assert_array_equal(d["cond"][:, :-133], e["cond"][:, :-133])
        self.assertEqual(e["rel"][:, 0].sum(), 5)
        np.testing.assert_allclose(unsix(six(e["pose"])), e["pose"])

    def test_no_digit_condition(self):
        a = self.compile(True)
        self.x[:, digits] = 12
        self.R[:, digits] = np.diag([-1, -1, 1])
        b = self.compile(True)
        np.testing.assert_array_equal(a["cond"], b["cond"])

    def test_reject_overflow_and_degenerate_reference(self):
        self.x[0, 0, 0] = 33
        with self.assertRaises(ValueError):
            self.compile(True)
        self.x[:] = 0
        with self.assertRaises(ValueError):
            self.compile(False)

    def test_bad_key(self):
        self.plan["keys"] = [17]
        with self.assertRaises(ValueError):
            self.compile(True)
