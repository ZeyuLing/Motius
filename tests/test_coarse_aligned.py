import numpy as np
import torch
from test_coarse_motion import synthetic

from motius.coarse.aligned_flow import AlignedFlow, align
from motius.coarse.flow import Config
from motius.coarse.intent import encode, sketch
from motius.coarse.intent_guidance import guide
from motius.coarse.kinematics import BODY73, to_global
from motius.coarse.program import observed
from motius.coarse.weak_intent import Objective


def test_alignment_and_padding():
    clock = torch.tensor([[0, 4, -1], [0, 2, 3]])
    c = torch.tensor([[[0.0], [8.0], [float("nan")]], [[1.0], [3.0], [5.0]]])
    expected = torch.tensor(
        [[0.0, 2.0, 4.0, 6.0, 8.0, 8.0], [1.0, 2.0, 3.0, 5.0, 5.0, 5.0]]
    )
    torch.testing.assert_close(align(c, clock, 6).squeeze(-1), expected)
    valid = torch.arange(6)[None, :] <= clock.amax(1, keepdim=True)
    net = AlignedFlow(Config(width=64, depth=2, head=16, patch=2))
    z = torch.randn(2, 6, 441)
    y = net(z, torch.ones(2), c.expand(2, 3, 21), clock, valid)
    assert y[~valid].count_nonzero() == 0
    assert torch.isfinite(y).all()
    y.square().mean().backward()
    assert net.adapter[-1].weight.grad.norm() > 0


def test_guided_event_is_soft():
    rig, local, r, _ = synthetic()
    local = local[:12]
    r = r[:12]
    c = observed(to_global(local[:, BODY73]), r, rig.body)
    t, x = sketch(c)
    seed = torch.tensor(encode(local, r, c[0, 3]))[None]
    obj = Objective(rig.body)
    b, f, j = torch.tensor([[0], [6], [15]])
    point = obj.fk(seed[..., 3:147])[b, f, j].clone()
    point[:, 1] += seed[b, f, 2] + 0.12
    valid = torch.ones((1, len(r)), dtype=torch.bool)
    args = (torch.tensor(x)[None], torch.tensor(t)[None], valid)
    target = (b, f, j, point)
    init = seed.clone()
    out = guide(obj, seed, *args, steps=12, contacts=target, flat=False)
    assert torch.equal(seed, init) and torch.equal(out[..., 147:], seed[..., 147:])
    assert obj(out, *args, contacts=target)[1]["touch"] < 0.12
    assert torch.isfinite(out).all()
    assert not np.allclose(seed, out)
