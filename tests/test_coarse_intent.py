import numpy as np
import pytest
import torch
from test_coarse_motion import synthetic

from motius.coarse.flow import Config
from motius.coarse.intent import capture_pair, decode, resolve, sketch
from motius.coarse.intent_flow import IntentFlow, flow_loss, sample
from motius.coarse.kinematics import BODY, BODY73, PARENT, heading


def test_intent_clock_and_translation():
    c = np.zeros((40, 21))
    c[12:17, 9] = 0.4
    c[:, 1] = 0.87
    c[:, 0] = np.arange(len(c)) * 0.1
    t, x = sketch(c, events=[7, 24])
    assert {0, 7, 11, 12, 16, 17, 24, 39} <= set(t)
    assert len(t) < len(c) // 2
    shifted = c.copy()
    shifted[:, [0, 15, 18]] += 12.0
    shifted[:, [2, 17, 20]] -= 5.0
    u, y = sketch(shifted, events=[7, 24])
    np.testing.assert_array_equal(t, u)
    np.testing.assert_allclose(x, y, atol=1e-6)
    with pytest.raises(ValueError):
        sketch(c, events=[len(c)])


def test_joint_flow():
    torch.manual_seed(7)
    net = IntentFlow(Config(width=64, depth=2, head=16, patch=2))
    valid = torch.arange(16)[None, :] < torch.tensor([[16], [13]])
    z = torch.randn(2, 16, 441)
    target = torch.randn_like(z)
    c = torch.randn(2, 5, 21)
    clock = torch.tensor([[0, 4, 8, 12, 15], [0, 6, 12, -1, -1]])
    t = torch.tensor([0.5, 0.7])
    y = net(z, t, c, clock, valid)
    assert y.shape == z.shape and not y[~valid].any()
    # Padding cannot influence either arm. Missing fingers cannot affect body.
    alt = c.clone()
    alt[1, 3:] = 100
    q = z.clone()
    q[~valid] = 99
    torch.testing.assert_close(y, net(q, t, alt, clock, valid))
    q[..., 147:] += 10
    torch.testing.assert_close(y[..., :147], net(q, t, alt, clock, valid)[..., :147])
    assert not torch.allclose(y[..., :3], net(z, t, -c, clock, valid)[..., :3])
    full = valid.clone()
    full[1] = False
    target[1, :, 147:] = float("nan")
    loss = flow_loss(net, target, c, clock, valid, full, t=t, noise=z)
    loss.backward()
    assert torch.isfinite(loss)
    for layer in [net.output[-1], net.sketch, net.digits[-1]]:
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.norm() > 0
    pred = sample(net, z, c, clock, valid, steps=2)
    assert (
        pred.shape == z.shape and not pred.requires_grad and torch.isfinite(pred).all()
    )


def test_free_and_bound_world():
    from scipy.spatial.transform import Rotation

    rig, local, root, _ = synthetic()
    q = np.roll(
        Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat(), 1, axis=-1
    ).reshape(len(root), 73, 4)
    state, t, c, full = capture_pair(q, root, rig.offsets, rig.names, rig.parents)
    assert full and state.shape == (len(root), 441) and c.shape == (len(t), 21)
    sub, _, _, has_extra = capture_pair(q[:, BODY73], root, rig.body, BODY, PARENT)
    assert not has_extra
    np.testing.assert_allclose(state[:, :147], sub[:, :147], atol=1e-5)
    x, y = decode(state, rig)
    np.testing.assert_allclose(y, root, atol=1e-5)
    np.testing.assert_allclose(x, local, atol=1e-5)
    state[:, 2] += 0.04
    x, y = decode(state, rig)
    out = resolve(x, y, rig, floor=False)
    np.testing.assert_allclose(out.root[:, 1], root[:, 1] + 0.04, atol=1e-5)
    assert not out.support.any() and not out.required.any()
    moved = x.copy()
    moved[6, BODY73[13]] = moved[6, 36 + 1] @ heading(0.12)
    hit = rig.positions(moved, y)[6, BODY73[15]]
    pin = {"joint": "Lhand", "start": 6, "end": 6, "track": [[6, *hit.tolist()]]}
    out = resolve(x, y, rig, floor=False, interactions=[pin])
    assert out.required.sum() == 1
    np.testing.assert_allclose(
        rig.positions(out.local, out.root)[6, BODY73[15]], hit, atol=0.001
    )
    with pytest.raises(ValueError):
        resolve(
            x,
            y,
            rig,
            floor=False,
            interactions=[dict(pin, track=[[6, 20.0, 30.0, 40.0]])],
        )
