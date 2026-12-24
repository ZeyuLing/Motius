"""Muon for V2M transformer matrices with a separate AdamW parameter group.

PyTorch 2.6 compatibility for the 2.9 Muon match_rms_adamw convention.
See https://github.com/pytorch/pytorch/blob/v2.9.0/torch/optim/_muon.py
"""
import math

import torch


def orthogonalize(direction):
    """Five quintic Newton-Schulz iterations on the smaller Gram matrix."""
    tall = direction.shape[0] > direction.shape[1]
    x = (direction.T if tall else direction).to(torch.bfloat16, copy=True)
    x.div_(x.norm().clamp_min(1e-7))
    for _ in range(5):
        gram = x @ x.T
        polynomial = torch.addmm(gram, gram, gram, alpha=2.0315, beta=-4.775)
        x = torch.addmm(x, polynomial, x, beta=3.4445)
    return x.T if tall else x


class MatrixMuon(torch.optim.Optimizer):
    def __init__(self, params, lr, weight_decay):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=0.95))
        if any(p.ndim != 2 for g in self.param_groups for p in g['params']):
            raise ValueError('Muon expects 2D parameters')

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, momentum = group['lr'], group['momentum']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(p)
                velocity = state['momentum_buffer']
                velocity.lerp_(p.grad, 1 - momentum)
                update = orthogonalize(p.grad.lerp(velocity, momentum))
                p.mul_(1 - lr * group['weight_decay'])
                p.add_(update, alpha=-lr * 0.2 * math.sqrt(max(p.shape)))
        return loss


class V2MMuon:
    """Single scheduled LR and checked checkpoint mapping for the two optimizers."""

    def __init__(self, module, branch, lr, weight_decay=0.01):
        roots = {'body': ('double_blocks.', 'single_blocks.'),
                 'hand': ('transformer.transformer.',)}[branch]
        trainable = {k: p for k, p in module.named_parameters() if p.requires_grad}
        matrices = [k for k, p in trainable.items()
                    if k.startswith(roots) and k.endswith('.weight') and p.ndim == 2]
        other = [k for k in trainable if k not in matrices]
        if not matrices or not other:
            raise ValueError('Unexpected V2M module or parameter layout')
        self.names = dict(muon=matrices, adamw=other)
        self.muon = MatrixMuon([trainable[k] for k in matrices], lr, weight_decay)
        self.adamw = torch.optim.AdamW([trainable[k] for k in other], lr=lr,
                                       weight_decay=weight_decay, fused=all(p.is_cuda for p in trainable.values()))

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adamw.param_groups

    def set_lr(self, lr):
        for group in self.param_groups:
            group['lr'] = lr

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.muon.step()
        self.adamw.step()

    def state_dict(self):
        return dict(names=self.names, muon=self.muon.state_dict(), adamw=self.adamw.state_dict())

    def load_state_dict(self, state):
        if state['names'] != self.names:
            raise ValueError('Checkpoint parameter groups differ')
        self.muon.load_state_dict(state['muon'])
        self.adamw.load_state_dict(state['adamw'])
