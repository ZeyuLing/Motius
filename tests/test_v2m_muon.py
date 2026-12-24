import copy
import unittest

import torch
from torch import nn

from motius.optimizers.v2m_muon import MatrixMuon, V2MMuon, orthogonalize


class TestV2MMuon(unittest.TestCase):
    def test_zero_and_transpose(self):
        self.assertFalse(orthogonalize(torch.zeros(8, 12)).any())
        x = torch.randn(8, 12)
        self.assertTrue(torch.equal(orthogonalize(x), orthogonalize(x.T).T))

    def test_groups_and_resume(self):
        for branch in ['body', 'hand']:
            model = nn.Module()
            if branch == 'body':
                model.double_blocks = nn.Sequential(nn.Linear(8, 12), nn.LayerNorm(12))
            else:
                model.transformer = nn.Module()
                model.transformer.transformer = nn.Sequential(nn.Linear(8, 12), nn.LayerNorm(12))
            model.head = nn.Linear(12, 3)
            model.head.bias.requires_grad_(False)
            opt = V2MMuon(model, branch, 1e-4)
            self.assertEqual(len(opt.names['muon']), 1)
            self.assertIn('head.weight', opt.names['adamw'])
            self.assertNotIn('head.bias', opt.names['adamw'])
            for p in model.parameters():
                if p.requires_grad:
                    p.grad = torch.randn_like(p)
            opt.step()
            restored = copy.deepcopy(model)
            fresh = V2MMuon(restored, branch, 1e-4)
            fresh.load_state_dict(copy.deepcopy(opt.state_dict()))
            for o in [opt, fresh]:
                o.set_lr(3e-5)
                for group in o.param_groups:
                    for p in group['params']:
                        p.grad = torch.ones_like(p)
                o.step()
            for p, q in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(p, q))
            bad = opt.state_dict()
            bad['names'] = {}
            with self.assertRaises(ValueError):
                fresh.load_state_dict(bad)

    @unittest.skipUnless(hasattr(torch.optim, 'Muon'), 'Native Muon unavailable')
    def test_native_parity(self):
        rng = torch.Generator().manual_seed(221223)
        for shape in [(32, 16), (16, 32), (16, 16)]:
            p = nn.Parameter(torch.randn(shape, generator=rng))
            ref = nn.Parameter(p.detach().clone())
            actual = MatrixMuon([p], lr=3e-5, weight_decay=0.01)
            native = torch.optim.Muon([ref], lr=3e-5, weight_decay=0.01,
                                      adjust_lr_fn='match_rms_adamw')
            for _ in range(5):
                p.grad = torch.randn(shape, generator=rng)
                ref.grad = p.grad.clone()
                actual.step()
                native.step()
                torch.testing.assert_close(p, ref, rtol=0, atol=0)
                torch.testing.assert_close(actual.state[p]['momentum_buffer'],
                                           native.state[ref]['momentum_buffer'], rtol=0, atol=0)
