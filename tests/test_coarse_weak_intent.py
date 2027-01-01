import numpy as np
import pytest
import torch
from test_coarse_motion import synthetic

from motius.coarse.flow import Config
from motius.coarse.intent import encode, sketch
from motius.coarse.intent_flow import IntentFlow
from motius.coarse.kinematics import BODY73, heading, to_global
from motius.coarse.program import observed
from motius.coarse.weak_intent import Objective, unpaired_loss


def example():
    rig, local, r, _ = synthetic()
    local = local[:12].copy()
    r = r[:12].copy()
    local[:, 0] = heading(np.linspace(0, 1.0, len(r))) @ local[:, 0]
    c = observed(to_global(local[:, BODY73]), r, rig.body)
    t, x = sketch(c, quantum=0.0)
    z = encode(local, r, c[0, 3])
    y = rig.positions(local, r)[6, BODY73[15]]
    point = heading(-c[0, 3]) @ (y - r[0] * [1, 0, 1])
    return (
        Objective(rig.body),
        torch.tensor(z)[None],
        torch.tensor(x)[None],
        torch.tensor(t)[None],
        torch.ones((1, len(z)), dtype=torch.bool),
        torch.tensor(point, dtype=torch.float32)[None],
    )


def test_world_event_and_unpaired_terms():
    fn, z, c, t, valid, point = example()
    b, f, j = torch.tensor([[0], [6], [15]])
    loss, terms = fn(z, c, t, valid, mode="rhythm", contacts=(b, f, j, point))
    assert loss.item() < 1e-5, terms
    z[:, 6, 2] += 0.08
    z.requires_grad_()
    loss, terms = fn(z, c, t, valid, contacts=(b, f, j, point))
    assert terms["touch"].item() == pytest.approx(0.08, abs=1e-5)
    terms["touch"].backward()
    assert z.grad[0, 6, 2] > 0.9 and z.grad[..., 147:].count_nonzero() == 0
    with pytest.raises(ValueError):
        fn(z, c, t, valid, contacts=(b, -f, j, point))


def test_weak_padding_and_sampling():
    fn, z, c, t, valid, _ = example()
    torch.manual_seed(72)
    noise = torch.randn_like(z)
    net = IntentFlow(Config(width=64, depth=2, head=16, patch=2))
    loss0, _ = unpaired_loss(net, fn, noise, c, c, t, valid)

    def pad(a, n, value):
        return torch.cat([a, a.new_full((len(a), n, *a.shape[2:]), value)], 1)

    c = pad(c, 3, float("nan"))
    loss, terms = unpaired_loss(
        net, fn, pad(noise, 4, 2.0), c, c, pad(t, 3, -1), pad(valid, 4, False)
    )
    torch.testing.assert_close(loss, loss0)
    assert "slip" in terms
    loss.backward()
    for layer in [net.output[-1], net.sketch]:
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.norm() > 0
    assert net.digits[-1].weight.grad.count_nonzero() == 0
