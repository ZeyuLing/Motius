"""Tests of the zero-lookahead MANO and SMPL-X rotation interface."""

import pytest
import torch

from motius.models.flowhmr.streaming.hand_fusion import HandFusion


def expmap(u):
    x, y, z = u.unbind(-1)
    a = torch.zeros_like(x)
    return torch.matrix_exp(torch.stack((a, -z, y, z, a, -x, -y, x, a), -1).unflatten(-1, (3, 3)))


def setup_input():
    axes = torch.tensor([1.0, 0.0, 0.0]).expand(2, 16, 3)
    f = HandFusion(axes)
    hands = torch.eye(3).expand(2, 2, 16, 3, 3).clone()
    body = hands[:, :, 0].clone()
    return f, hands, body, torch.ones(2, 2)


def step(f, x, c):
    arm = torch.eye(3).expand(len(c[0]), 2, 3, 3)
    st = None
    seq = []
    for measurement, weight in zip(x, c, strict=True):
        y, st, _ = f(measurement, arm, arm, weight, st)
        seq.append(y)
    return torch.stack(seq)


def test_frames_and_anatomy():
    f, m, b, c = setup_input()
    arm = expmap(torch.tensor([-0.3, 0.2, 0.85])).expand_as(b)
    measured = expmap(torch.tensor([0.1, -0.18, 0.07]))
    m[:, :, 0] = arm @ measured
    m[0, 0, 6] = expmap(torch.tensor([1.1, 0.0, 0.0]))
    m[0, 1, 6] = expmap(torch.tensor([0.0, 0.0, 1.1]))
    m[1, 1, 0] = arm[1, 1] @ expmap(torch.tensor([0.0, 1.8, 0.0]))
    pose, _, accepted = f(m, arm, b, c)
    assert accepted.sum() == 62
    assert not accepted[0, 0, 6] and not accepted[1, 1, 0]
    torch.testing.assert_close(pose[0, 0, 0], measured)
    torch.testing.assert_close(pose[0, 1, 6], m[0, 1, 6])
    torch.testing.assert_close(pose[0, 0, 6], b[0, 0])
    torch.testing.assert_close(pose[1, 1, 0], b[1, 1])
    # Applying the same camera rotation to both estimates leaves every joint unchanged.
    Q = expmap(torch.tensor([0.04, 1.8, 0.12]))
    m[:, :, 0] = Q @ m[:, :, 0]
    out, _, ok = f(m, Q @ arm, b, c)
    torch.testing.assert_close(out, pose)
    assert torch.equal(accepted, ok)


def test_dropout_and_recovery():
    f, m, b, c = setup_input()
    m[:, :, 0] = expmap(torch.tensor([0.38, 0.0, 0.0]))
    m[:, :, 1:] = expmap(torch.tensor([0.0, 0.0, 0.24]))
    initial, st, _ = f(m, b, b, c)
    original = initial.clone()
    bad = torch.full_like(m, torch.nan)
    for _ in range(25):
        pose, st, ok = f(bad, b, b, c, st)
        assert pose.isfinite().all() and not ok.any()
    torch.testing.assert_close(pose[:, :, 1:], initial[:, :, 1:])
    torch.testing.assert_close(pose[:, :, 0], b, atol=0.006, rtol=0.0)
    assert torch.equal(initial, original)
    # Large changes must be confirmed. Recovery has bounded speed.
    m[:, :, 7] = expmap(torch.tensor([0.0, 0.0, 1.41]))
    pose, st, ok = f(m, b, b, c, st)
    assert not ok[:, :, 7].any()
    torch.testing.assert_close(pose[:, :, 7], initial[:, :, 7])
    for _ in range(35):
        pose, st, ok = f(m, b, b, c, st)
        assert ok.all()
    torch.testing.assert_close(pose, m, atol=0.005, rtol=0.0)


def test_outlier_and_finite_checks():
    f, m, b, c = setup_input()
    base, st, _ = f(m, b, b, c)
    m[0, 0, 6, 0, 1] = 0.6
    m[0, 1, 4, 0, 0] = -1.0
    m[1, 0, 9] = expmap(torch.tensor([0.0, 0.0, 1.23]))
    c[1, 1] = torch.nan
    out, st, mask = f(m, b, b, c, st)
    assert mask.sum() == 45
    torch.testing.assert_close(base, out)
    invalid = torch.full_like(b, torch.nan)
    for history in (st, None):
        out, _, mask = f(m, invalid, invalid, c * 0.0, history)
        assert not mask.any()
        torch.testing.assert_close(out, base)
    with pytest.raises(ValueError):
        f(m[:1], b[:1], b[:1], c[:1], st)
    with pytest.raises(ValueError):
        HandFusion(torch.zeros(2, 16, 3))


def test_prefix_speed_and_jitter():
    torch.manual_seed(27135)
    f, _, _, c = setup_input()
    t = torch.arange(123)
    curve = ((t - 27.0) / 10).clamp(0, 1) - ((t - 77.0) / 10).clamp(0, 1)
    target = expmap(curve[:, None, None, None, None] * torch.tensor([0.0, 0.0, 1.0])).expand(
        -1, 2, 2, 16, -1, -1
    )
    noisy = expmap(torch.randn_like(target[..., 0]) * 0.12) @ target
    weights = (0.28 * c).expand(len(t), -1, -1)
    y = step(f, noisy, weights)
    torch.testing.assert_close(torch.linalg.det(y), torch.ones_like(y[..., 0, 0]))
    updated = noisy.clone()
    updated[57:] = noisy[:66]
    other = step(f, updated, weights)
    assert torch.equal(y[:57], other[:57])

    def acc(x):
        return x.diff(n=2, dim=0).square().mean().sqrt()

    assert acc(y) < 0.18 * acc(noisy)
    assert (y - target).square().mean() < (noisy - target).square().mean()
    clean = step(f, target, weights)
    expected = target[:, 0, 0, 1, 1, 0]
    actual = clean[:, 0, 0, 1, 1, 0]
    for output in (clean, y):
        observed = output[:, :, :, 1:, 1, 0].mean((1, 2, 3))
        assert observed[45:73].mean() > 0.78
        assert observed[99:].abs().mean() < 0.09
    assert (actual > 0.46).nonzero()[0] - (expected > 0.46).nonzero()[0] <= 2
