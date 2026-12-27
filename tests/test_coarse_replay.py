"""Generated state replay and loss masks on single and overlapping windows."""

import pytest
import torch
from test_coarse_flow import sample

from motius.coarse.flow import STATE
from motius.coarse.objective import Positions, losses, training_inputs
from motius.coarse.program import condition
from motius.coarse.replay import history_loss_inputs, prior_window, trajectory
from motius.coarse.sample import packet


def toy():
    m, p = sample(20)
    c = torch.tensor(condition(p.execute()))[None].repeat(4, 1, 1)
    valid = torch.arange(20)[None] < torch.tensor([20, 14, 12, 8])[:, None]
    args = c, torch.randn(4, 20, STATE), valid, torch.ones(4, dtype=torch.bool), None
    return m, training_inputs(args, m.stats, history=0.0, moving_frames=True)


def test_path_matches_inference_and_its_initial_condition():
    m, x = toy()
    t = torch.tensor([0.0, 0.5, 0.62, 1.0])
    z, c, valid = x[0], x[2], x[3]
    noise = torch.randn_like(z)
    at, end = trajectory(m.net, noise, c, valid, t, 4)
    assert not end.requires_grad and not at.requires_grad
    expected = packet(m.net, c, valid, noise, 4, None, 0)
    torch.testing.assert_close(end, expected, atol=0.0, rtol=0.0)
    torch.testing.assert_close(at[0], noise[0], atol=0.0, rtol=0.0)
    torch.testing.assert_close(at[-1], end[-1])
    with pytest.raises(ValueError):
        trajectory(m.net, noise, c, valid, t, 0)


def test_only_model_history_is_passed_to_next_window():
    m, x = toy()
    noise = torch.randn(4, 12, STATE)
    mode = torch.tensor([True, False, True, False])
    kw = {"width": 12, "overlap": 4, "steps": 4, "noise": noise, "cached": mode}
    z, t, c, valid, _, y, *_ = x
    p, carry, prior = prior_window(m.net, x, **kw)
    torch.testing.assert_close(carry.sum(1), torch.tensor([2, 4, 0, 0]))
    torch.testing.assert_close(p[4].sum(1), torch.tensor([0, 4, 0, 0]))
    torch.testing.assert_close(p[3].sum(1), torch.tensor([12, 6, 12, 8]))
    torch.testing.assert_close(p[0][1, :4], prior[1])
    torch.testing.assert_close(p[0][2:], z[2:, :12])
    torch.testing.assert_close(p[5][:2], y[:2, 8:])
    at, _ = trajectory(m.net, noise, c[:, :12], valid[:, :12], t, 4)
    torch.testing.assert_close(p[0][0, :2], at[0, 8:10])
    altered = list(x)
    altered[2] = c.clone()
    altered[2][:, 12:] += 14.0
    altered[0] = torch.randn_like(z)
    altered[5] = torch.randn_like(y)
    result, _, other = prior_window(m.net, tuple(altered), **kw)
    torch.testing.assert_close(other, prior, rtol=0, atol=0)
    torch.testing.assert_close(result[0][carry], p[0][carry], rtol=0, atol=0)


def test_seam_uses_frozen_predecessor_and_gradient_only_on_new_frames():
    m, x = toy()
    p, carry, prior = prior_window(m.net, x, 12, 4, 4)
    pred = p[5].clone().requires_grad_()
    clean, hist, zero = history_loss_inputs(pred, p, (carry, prior))
    assert not zero.any()
    torch.testing.assert_close(hist[4], carry)
    torch.testing.assert_close(clean[:, :4][carry[:, :4]], prior[carry[:, :4]])
    fk = Positions(m.rig.body)
    value, log = losses(
        pred, p, m.stats, fk, spin=0.1, acceleration=0.5, history=(carry, prior)
    )
    ordinary, _ = losses(pred, p, m.stats, fk, spin=0.1, acceleration=0.5)
    assert log[4] > 0 and value > ordinary
    value.backward()
    assert not pred.grad[carry].any()
    assert pred.grad[~carry].abs().sum() > 0
    assert pred.grad.isfinite().all()
