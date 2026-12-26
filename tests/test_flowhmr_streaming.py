"""Timing and geometry invariants with a small initialized network."""

import numpy as np
import pytest
import torch
import yaml

from motius.models.flowhmr.bundle import ASSETS, FlowHMRBundle
from motius.models.flowhmr.streaming import (
    OnlineOdometry,
    StreamingFlowHMR,
    SupportVelocity,
    decode_body,
)
from motius.models.flowhmr.streaming.odometry import integrate, observe


def model():
    torch.manual_seed(42)
    cfg = yaml.safe_load((ASSETS / "base_model.yml").read_text())
    args = cfg["network_module_args"]
    args.update(
        feat_dim=32,
        num_heads=2,
        num_layers=3,
        ctxt_input_dim={"feature": 8, "camera_R": 9},
        vtxt_input_dim=8,
        text_refiner_cfg={"num_layers": 1},
    )
    args["final_layer_cfg"]["zero_init"] = False
    net = FlowHMRBundle(config=cfg).network.eval()
    with torch.no_grad():
        for key, p in net.named_parameters():
            if torch.count_nonzero(p) == 0 and p.ndim == 2:
                p.normal_(std=0.04)
    return StreamingFlowHMR(net).eval()


@torch.no_grad()
def test_causal_image_motion_and_cache():
    flow = model()
    x = torch.randn(2, 387, 8)
    c = torch.randn(2, 387, 9)
    y, _ = flow(x, c)
    assert y.shape == (2, 387, 491) and y.std() > 0.001
    alt = x.clone()
    alt[:, 70:] = 0
    other = c.clone()
    other[:, 70:] = 0
    alt, _ = flow(alt, other)
    torch.testing.assert_close(y[:, :70], alt[:, :70], atol=1e-6, rtol=0)
    assert not torch.allclose(y[:, 70:], alt[:, 70:])
    state = None
    out = []
    for a, b in [
        (0, 1),
        (1, 9),
        (9, 67),
        (67, 120),
        (120, 168),
        (168, 365),
        (365, 387),
    ]:
        part, state = flow(x[:, a:b], c[:, a:b], state=state, cache=True)
        out.append(part)
        old, refiner, layers = state
        assert old.shape[1] <= 119 and refiner[0].shape[1] <= 119
        assert all(k.shape[2] <= 60 and v.shape[2] <= 60 for k, v in layers)
    torch.testing.assert_close(torch.cat(out, 1), y, rtol=2e-5, atol=2e-5)


def test_no_gradient_through_future_or_masked_frame():
    flow = model()
    x = torch.randn(1, 15, 8, requires_grad=True)
    cam = torch.randn(1, 15, 9, requires_grad=True)
    valid = torch.ones(1, 15, dtype=torch.bool)
    valid[:, 5] = False
    z, _ = flow(x, cam, valid)
    dx, dc = torch.autograd.grad(z[:, 9].square().mean(), (x, cam))
    for d in (dx, dc):
        assert d[:, :5].abs().sum() > 0
        assert torch.count_nonzero(d[:, 10:]) == 0
        assert torch.count_nonzero(d[:, 5]) == 0


def test_decode_stream_alignment(tmp_path):
    from motius.motion.representation.flowhmr.codec import FlowHMRMotionCodec
    from motius.motion.representation.flowhmr.motion import _SMPLH_PARENTS

    body = tmp_path / "body.npz"
    np.savez(
        body,
        J_regressor=np.eye(52, dtype="f"),
        v_template=np.arange(156, dtype="f").reshape(-1, 3) / 100,
        shapedirs=np.ones((52, 3, 16), "f") * 0.001,
        posedirs=np.zeros((52, 3, 51 * 9), "f"),
        weights=np.eye(52, dtype="f"),
        kintree_table=_SMPLH_PARENTS.numpy(),
        f=np.array([[0, 1, 2]]),
    )
    codec = FlowHMRMotionCodec(body_model_path=body, mean_std_path=ASSETS / "motion_stats.json")
    latent = torch.randn(2, 89, 491)
    hand = torch.randn(2, 89, 30, 6)
    joined, _ = decode_body(codec, latent, hand_rot6d=hand)
    state = None
    slices = []
    for a, b in [(0, 1), (1, 2), (2, 33), (33, 89)]:
        chunk, state = decode_body(codec, latent[:, a:b], state, hand_rot6d=hand[:, a:b])
        slices.append(chunk)
    assert state.frames == 89
    for k, v in joined.items():
        torch.testing.assert_close(torch.cat([q[k] for q in slices], 1), v)
    torch.testing.assert_close(joined["rot6d"][:, :, 22:], hand)
    for n in (1, 6, 89):
        ref = codec._decode_latent_to_motion(latent[:, :n])
        torch.testing.assert_close(joined["pelvis"][:, n - 1], ref["pelvis_world"][:, -1])
        torch.testing.assert_close(joined["shapes"][:, n - 1, :10], ref["shapes"][:, 0, :10])
        torch.testing.assert_close(joined["rot6d"][:, n - 1, :22], ref["rot6d"][:, -1, :22])
    default, _ = decode_body(codec, latent)
    torch.testing.assert_close(
        default["rot6d"][:, :, 22:], torch.tensor([1, 0, 0, 1, 0, 0.0]).expand_as(hand)
    )


def test_support_stream_matches_vectorized_for_short_and_long_videos():
    torch.manual_seed(1)
    model = SupportVelocity().eval()
    online = OnlineOdometry(model)
    for n in (50, 1, 2, 5, 37):
        online.reset()
        poses = torch.randn(2, n, 22, 3) * 0.1
        offline = integrate(model(*observe(poses))[0])
        result = torch.cat([online.step(x) for x in poses.split(1, dim=1)], 1)
        torch.testing.assert_close(result[:, :, 0, ::2], offline, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(result - result[:, :, :1], poses - poses[:, :, :1])
        torch.testing.assert_close(result[..., 1], poses[..., 1])


def test_stream_validation():
    flow = model()
    with pytest.raises(ValueError):
        flow(torch.zeros(1, 1, 8), torch.zeros(1, 2, 9))
    with pytest.raises(ValueError):
        flow(torch.zeros(1, 1, 8), torch.zeros(1, 1, 9), torch.zeros(1, 1))


@torch.no_grad()
def test_observer_preserves_bones_on_every_partition():
    from motius.models.flowhmr.streaming.observer import MotionObserver, retract

    torch.manual_seed(349)
    net = MotionObserver(hidden=24).eval()
    x = torch.randn(2, 75, 22, 3) * 0.2
    world = retract(torch.randn_like(x) * 0.4)
    y, q, state, prob, _ = net(x, world)
    torch.testing.assert_close(prob.sum(-1), torch.ones_like(prob[..., 0]))

    def bones(poses):
        return torch.linalg.vector_norm(poses - poses.index_select(2, net.parents), dim=-1)

    torch.testing.assert_close(bones(y), bones(x))
    torch.testing.assert_close(torch.linalg.det(q), torch.ones_like(q[..., 0, 0]))
    local = net.to_local(q)
    torch.testing.assert_close(local[:, :, 0], q[:, :, 0])
    torch.testing.assert_close(q.index_select(2, net.parents[1:]) @ local[:, :, 1:], q[:, :, 1:])
    assert state.positions.shape[1] == state.rotations.shape[1] == 10
    for sizes in [(1,) * 75, (4, 32, 33, 6), (1, 1, 73)]:
        j = 0
        s = None
        for size in sizes:
            sl = slice(j, j + size)
            result, out, s, *_ = net(x[:, sl], world[:, sl], s)
            torch.testing.assert_close(result, y[:, sl], atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(out, q[:, sl], atol=2e-6, rtol=1e-5)
            j += size


def test_observer_gradient_has_no_lookahead_and_equivariant_yaw():
    from motius.models.flowhmr.streaming.observer import MotionObserver, retract

    torch.manual_seed(455)
    net = MotionObserver(hidden=32).eval()
    x = torch.randn(2, 25, 22, 3).requires_grad_(True)
    a = (torch.randn_like(x) * 0.07).requires_grad_(True)
    rot = retract(a)
    y, q, *_ = net(x, rot)
    grad = torch.autograd.grad(y[:, 12].square().mean() + q[:, 12].square().mean(), (x, a))
    for g in grad:
        assert g.isfinite().all()
        assert g[:, :12].abs().sum() > 0
        assert torch.count_nonzero(g[:, 13:]) == 0
    M = retract(x.new_tensor([0.0, -0.56, 0.0]))
    p = x @ M.T + x.new_tensor([0.3, 0.0, -0.9])
    u, v, *_ = net(p, M @ rot)
    torch.testing.assert_close(u, y @ M.T, atol=4e-6, rtol=1e-5)
    torch.testing.assert_close(v, M @ q, atol=4e-6, rtol=1e-5)


@torch.no_grad()
def test_shape_aware_filter_preserves_hands_and_reproduces_fk():
    from motius.models.flowhmr.streaming.observer import MotionObserver, retract

    torch.manual_seed(117)
    model = MotionObserver(hidden=32).eval()
    angles = torch.randn(2, 49, 52, 3) * 0.12
    r = retract(angles)[..., :2].flatten(-2)
    t = torch.randn(2, 49, 3) * 0.012 + torch.tensor([1.7, 0.9, -0.3])
    rest = torch.randn(2, 1, 22, 3) * 0.12 + torch.randn(2, 49, 22, 3) * 0.003
    original = [v.clone() for v in (r, rest, t)]
    q, trans, p, weights, _ = model.filter_body(r, rest, t)
    for after, before in zip((r, rest, t), original, strict=True):
        torch.testing.assert_close(after, before, rtol=0, atol=0)
    assert torch.equal(r[:, :, 22:], q[:, :, 22:])
    assert torch.count_nonzero(p[:, 0, 0, ::2]) == 0
    recovered, _ = model.forward_kinematics(q, rest, trans)
    torch.testing.assert_close(recovered, p, atol=1e-6, rtol=1e-5)
    history = None
    for sl in [slice(0, 3), slice(3, 5), slice(5, 26), slice(26, 49)]:
        *actual, history = model.filter_body(r[:, sl], rest[:, sl], t[:, sl], history)
        for x, y in zip(actual, (q, trans, p, weights), strict=True):
            torch.testing.assert_close(x, y[:, sl], atol=2e-6, rtol=1e-5)
    with pytest.raises(ValueError):
        model.filter_body(r[:1], rest[:1], t[:1], history)
    with pytest.raises(ValueError):
        model.filter_body(r, rest[:, :-1], t)
