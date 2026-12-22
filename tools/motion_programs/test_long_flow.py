"""Synthetic tests for arbitrary length, edit preservation and tiling."""

import io
import unittest

import numpy as np
import torch

import control_flow as cf
from long_flow import Config, LongFlow, expand_locks, style_loss
from long_motion import decode_motion, encode_contacts, encode_motion


class FlowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.net = LongFlow(
            Config(width=32, heads=2, layers=3, radius=2, core=13, plan_chunk=2)
        )
        self.c = torch.randn(2, 53, 212)
        self.r = torch.randn(2, 73, 3)
        self.z = torch.randn(2, 53, 441)
        self.path = torch.zeros(2, 53, 4, 4)
        self.path[:, 11:17, 0] = torch.tensor([0.3, 0.2, 0.1, 1.0])
        self.lock = torch.zeros(2, 53, 74, dtype=torch.bool)
        self.lock[:, 8:24, [0, 7, 8, 10]] = True
        self.q = torch.randn_like(self.z)

    def test_tiled_field(self):
        opts = {
            "noise": self.z,
            "steps": 3,
            "keep": self.lock,
            "known": self.q,
            "targets": self.path,
        }
        baseline = self.net.sample(self.c, self.r, core=53, **opts)
        tiled = self.net.sample(self.c, self.r, **opts)
        other = self.net.sample(self.c, self.r, core=9, reverse=True, **opts)
        torch.testing.assert_close(baseline, tiled, rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(baseline, other, rtol=1e-5, atol=2e-6)
        mask = expand_locks(self.lock)
        self.assertTrue(torch.equal(tiled[mask], self.q[mask]))
        hidden = self.q.masked_fill(~mask, 100)
        self.assertTrue(
            torch.equal(
                tiled, self.net.sample(self.c, self.r, **{**opts, "known": hidden})
            )
        )

    def test_style_and_plan(self):
        big = LongFlow(
            Config(width=32, heads=2, layers=3, radius=2, core=13, plan_chunk=20)
        )
        big.load_state_dict(self.net.state_dict())
        u = self.net.style(self.c)
        self.assertEqual(u.shape, (2, 8, 32))
        torch.testing.assert_close(u, big.style(self.c))
        control = torch.cat([self.c, self.path.flatten(2)], -1)
        torch.testing.assert_close(self.net.plan(control), big.plan(control))
        a = self.net.sample(self.c, self.r, style=u, noise=self.z, steps=2)
        b = self.net.sample(self.c, self.r, style=u.flip(0), noise=self.z, steps=2)
        self.assertTrue((a - b).abs().mean(-1).min() > 1e-5)

    def test_gradient_and_mask(self):
        u = self.net.style(self.c)
        v = self.net.style(self.c[:, :17])
        loss = self.net.flow_loss(
            self.q, self.c, self.r, targets=self.path, style=u
        ) + 0.1 * style_loss(u, v, torch.arange(2))
        loss.backward()
        for name, p in self.net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertEqual(
            self.net.flow_loss(
                self.q, self.c, self.r, known=self.q, keep=~torch.zeros_like(self.lock)
            ).item(),
            0,
        )

    def test_short_last_bin(self):
        for n in (1, 2, 7, 8, 9, 12, 13, 14, 27):
            a = self.net.sample(self.c[:, :n], self.r, steps=1)
            self.assertEqual(a.shape, (2, n, 441))
            self.assertTrue(torch.isfinite(a).all())


class ProgramTests(unittest.TestCase):
    def decoded(self, n):
        x = np.zeros((n, 73, 3))
        x[:, :, 0] = np.linspace(0, 50, n)[:, None]
        x[:, 4, 1] = 0.45
        g = np.broadcast_to(np.eye(3), (n, 73, 3, 3))
        hints = list(range(0, n, max(1, n // 12)))
        a = {
            "keys": [0, n - 1],
            "focus": 0,
            "phases": [[0, "start"]],
            "poses": hints,
            "relations": [],
            "intent": "test",
        }
        pr = cf.compile_program(x, g, a, extended=True)
        f = io.BytesIO()
        np.savez(f, **pr)
        f.seek(0)
        return cf.decode(f)

    def test_long_index(self):
        d = self.decoded(32771)
        self.assertEqual(d["h"][-1], 32770)
        self.assertEqual(d["X"][-1, 0, 0], 50)
        self.assertTrue(np.isfinite(d["cond"]).all())
        self.assertEqual(self.decoded(1)["cond"].shape, (1, 212))

    def test_pose_filter(self):
        t = np.arange(121)
        keys = np.array([0, 2, 10, 15, 17, 57, 73, 80, 101])
        x = np.random.default_rng(311).normal(size=(len(keys), 22, 6))
        w = np.exp(-abs(t[:, None] - keys) / 9)
        expected = (w @ x.reshape(len(keys), 132)) / w.sum(1, keepdims=True)
        np.testing.assert_allclose(
            cf._pose_filter(t, keys, x).reshape(-1, 132), expected, atol=1.0e-10
        )

    def test_roundtrip_and_contact(self):
        n = 31
        d = self.decoded(n)
        root = d["X"][:, 0] + [0, 0.9, 0]
        q = np.tile(np.eye(3), (n, 73, 1, 1))
        b = np.zeros((73, 3))
        b[10:13, 0] = [0.16, 0.3, 0.26]
        b[64:66, 1] = -0.4
        state = encode_motion(d, root, q)
        raw = decode_motion(d, state, b)
        np.testing.assert_allclose(raw["root"], root, atol=1.0e-6)
        np.testing.assert_allclose(raw["local_rot"], q, atol=1.0e-6)
        paths = np.zeros((n, 4, 3))
        active = np.zeros((n, 4), bool)
        paths[:, 1] = root + [0.45, 0.14, 0.06]
        paths[:, 3] = root + [0.04, -0.7, 0.1]
        active[8:21, [1, 3]] = True
        cond = encode_contacts(d, paths, active)
        self.assertEqual(cond.shape, (n, 4, 4))
        self.assertTrue((cond[~active] == 0).all())
        out = decode_motion(d, state, b, world=paths, active=active)
        np.testing.assert_allclose(out["xyz"][8:21, 12], paths[8:21, 1], atol=1.0e-6)
        np.testing.assert_allclose(out["xyz"][8:21, 65], paths[8:21, 3], atol=1.0e-6)
        with self.assertRaises(ValueError):
            decode_motion(
                d, state, b, world=paths, active=active, keep=np.ones((n, 74), bool)
            )


class StyleTests(unittest.TestCase):
    def test_style_gradient(self):
        from long_flow import FineStyle

        torch.manual_seed(31)
        model = LongFlow(Config(width=32, heads=2, layers=2, radius=2, core=22))
        judge = FineStyle()
        goal = torch.randn(3, 49, 441)
        ref = torch.randn(3, 35, 441)
        labels = torch.tensor([0, 1, 0])
        judge.pair_loss(goal, ref, labels).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in judge.parameters()))
        judge.zero_grad(set_to_none=True)
        judge.eval().requires_grad_(False)
        moved = goal.clone()
        moved[:, :, :9] += 5.0
        torch.testing.assert_close(judge(moved), judge(goal))
        t = torch.tensor([0.75, 0.25, 0.65])
        loss, estimate = model.flow_loss(
            goal,
            torch.randn(3, 49, 212),
            torch.randn(3, 73, 3),
            t=t,
            return_estimate=True,
        )
        estimate.retain_grad()
        drift = judge.drift_loss(estimate, ref, t, window=20)
        drift.backward()
        self.assertGreater(estimate.grad[0].abs().sum(), 0)
        self.assertEqual(estimate.grad[1].abs().sum(), 0)
        self.assertEqual(estimate.grad[:, 20:29].abs().sum(), 0)
        self.assertGreater(model.read[1].weight.grad.abs().sum(), 0)
        self.assertTrue(all(p.grad is None for p in judge.parameters()))
        self.assertTrue(torch.isfinite(loss))


class GeometryTests(unittest.TestCase):
    def test_relative_fk_and_losses(self):
        from long_losses import geometry_loss, relative_positions

        rng = np.random.default_rng(118)
        n = 22
        state = rng.normal(size=(n, 441))
        b = rng.normal(size=(73, 3)) * 0.04
        basis = cf.exp(rng.normal(size=(n, 3)))
        root = rng.normal(size=(n, 1, 3))
        xyz = decode_motion({"X": root, "B": basis}, state, b)["xyz"]
        target = torch.tensor(state, dtype=torch.float32)[None]
        rig = torch.tensor(b, dtype=torch.float32)[None]
        out = relative_positions(target, rig)[0].numpy()
        np.testing.assert_allclose(out, (xyz - root) @ basis, atol=2e-6)
        cond = torch.full((1, n, 4, 4), float("nan"))
        cond[..., 3] = 0
        cond[:, 5:11, 1] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        x = target.clone().requires_grad_(True)
        loss = geometry_loss(
            x, target, rig, torch.tensor(basis)[None], cond, torch.tensor([0.7])
        )
        self.assertEqual(loss[0].item() + loss[1].item(), 0)
        sum(loss).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum(), 0)
