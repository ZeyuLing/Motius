"""End-to-end state, bone, frame and dropout checks for the 52-joint stream."""

import pytest
import torch

from motius.models.flowhmr.streaming.observer import MotionObserver
from motius.models.flowhmr.streaming.whole_body import FilteredBody, WholeBodyObserver


def motion():
    torch.manual_seed(345)
    body = FilteredBody().eval()
    body.load_state_dict(MotionObserver().state_dict(), strict=True)
    axes = torch.randn(2, 16, 3)
    model = WholeBodyObserver(body, axes).eval()
    b, t = 2, 31
    r = torch.randn(b, t, 22, 3, 3) * 0.018
    r = torch.matrix_exp(r - r.mT)
    rot6d = r[..., :2].flatten(-2)
    rest = torch.randn(b, 1, 22, 3).expand(-1, t, -1, -1) * 0.14
    tr = torch.randn(b, t, 3).cumsum(1) * 0.005 + torch.tensor([0.7, 1.0, -0.6])
    camera = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]).expand(
        b, t, 3, 3
    )
    hands = torch.eye(3).expand(b, t, 2, 16, 3, 3).clone()
    hands[:, :, :, 0] = camera[:, :, None]
    confidence = torch.ones(b, t, 2)
    return model, (rot6d, rest, tr, camera, hands, confidence)


@torch.no_grad()
def test_history_and_geometry():
    model, values = motion()
    out = model(*values)
    assert out.rotations.shape == (2, 31, 52, 3, 3)
    assert out.joints.shape == (2, 31, 22, 3)
    assert out.accepted.shape == (2, 31, 2, 16)
    torch.testing.assert_close(
        out.joints[:, 0, 0, ::2], torch.zeros(2, 2), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        torch.linalg.det(out.rotations), torch.ones(2, 31, 52), rtol=1e-5, atol=1e-5
    )
    reconstructed, _ = model.body.forward_kinematics(
        out.rotations[..., :2].flatten(-2), values[1], out.translation
    )
    torch.testing.assert_close(out.joints, reconstructed, atol=1e-5, rtol=1e-5)
    _, tr, body, support, state = model.body.filter_body(*values[:3])
    for a, b in [
        (out.joints, body),
        (out.translation, tr),
        (out.support, support),
        (out.state.body, state),
    ]:
        torch.testing.assert_close(a, b)
    assert out.state.body.orientations.size(1) == 14
    assert out.state.body.network.positions.size(1) == 10


@torch.no_grad()
def test_chunks_prefix_and_reset():
    model, values = motion()
    goal = model(*values)
    xs = [a.clone() for a in values]
    for x in xs:
        x[:, 16:] = x[:, 16:].flip(1)
    other = model(*xs)
    for x, y in zip(goal[:-1], other[:-1], strict=True):
        torch.testing.assert_close(x[:, :16], y[:, :16], atol=1e-6, rtol=1e-6)
    for stops in ([1, 4, 20, 31], range(1, 32)):
        state = None
        begin = 0
        sequence = []
        for end in stops:
            out = model(*(a[:, begin:end] for a in values), state)
            sequence.append(out[:-1])
            begin, state = end, out.state
        for x, y in zip(goal[:-1], zip(*sequence, strict=True), strict=True):
            torch.testing.assert_close(x, torch.cat(y, 1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(goal, model(*values))


@torch.no_grad()
def test_missing_hand_and_frame_alignment():
    model, values = motion()
    visible = model(*values)
    hands, score = values[-2:]
    hands[:, :, 0].fill_(float("nan"))
    score[:, :, 0].zero_()
    dropped = model(*values)
    assert not dropped.accepted[:, :, 0].any()
    assert torch.isfinite(dropped.rotations).all()
    torch.testing.assert_close(
        visible.rotations[:, :, 37:], dropped.rotations[:, :, 37:]
    )
    torch.testing.assert_close(visible.rotations[:, :, 21], dropped.rotations[:, :, 21])
    torch.testing.assert_close(visible.joints, dropped.joints)
    with pytest.raises(ValueError, match="match"):
        model(*values[:-1], score[:, :-1])
    with pytest.raises(ValueError, match="Reset"):
        model(*(a[:1] for a in values), dropped.state)
    with pytest.raises(ValueError, match="nonempty"):
        model(*(a[:, :0] for a in values))
