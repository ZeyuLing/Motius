"""State snapshots, back pressure and restart invariants."""

import threading

import pytest
import torch

from motius.coarse import checkpoint


def test_deferred_write_has_a_frozen_state(tmp_path, monkeypatch):
    start = threading.Event()
    unblock = threading.Event()
    original = checkpoint.publish

    def wait(*args):
        start.set()
        assert unblock.wait(5)
        return original(*args)

    monkeypatch.setattr(checkpoint, "publish", wait)
    m = torch.nn.Linear(2, 3)
    opt = torch.optim.AdamW(m.parameters(), lr=0.001)
    opt.zero_grad()
    m(torch.ones(1, 2)).sum().backward()
    opt.step()
    before = m.weight.detach().clone()
    weights = {"ema": m.state_dict(), "step": 4}
    training = {
        "model": m.state_dict(),
        "optimizer": opt.state_dict(),
        "rig": {"x": [0.0]},
        "rng": torch.get_rng_state(),
    }
    with checkpoint.Checkpoints(tmp_path, True) as ck:
        ck.submit(weights, training, True)
        try:
            assert start.wait(5)
            weights["step"] = 5
            training["rig"]["x"][0] = 12.0
            opt.step()
            assert not torch.equal(m.weight, before)
        finally:
            unblock.set()
        ck.wait()
        first = torch.load(tmp_path / "resume.pt", weights_only=True)
        assert first["step"] == 4 and first["rig"]["x"][0] == 0.0
        assert first["optimizer"]["state"][0]["step"].item() == 1
        for key in ("model", "ema"):
            assert first[key]._metadata == m.state_dict()._metadata
            torch.testing.assert_close(first[key]["weight"], before, rtol=0, atol=0)
        ck.submit(weights, training, True)
    for k in ["ema.pt", "resume.pt", "step-000005.pt"]:
        assert torch.load(tmp_path / k, weights_only=True)["step"] == 5
    assert torch.load(tmp_path / "step-000004.pt", weights_only=True)["step"] == 4
    with pytest.raises(RuntimeError, match="closed"):
        ck.submit(weights, training)


def test_checkpoint_fallback_and_failure(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("no space")

    monkeypatch.setattr(checkpoint.os, "link", fail)
    with checkpoint.Checkpoints(tmp_path, True) as ck:
        ck.submit({"step": 3}, {}, True)
    assert torch.load(tmp_path / "step-000003.pt", weights_only=True)["step"] == 3
    monkeypatch.setattr(checkpoint, "save_file", fail)
    with (
        pytest.raises(OSError, match="no space"),
        checkpoint.Checkpoints(tmp_path, True) as ck,
    ):
        ck.submit({"step": 4}, {}, True)
    assert torch.load(tmp_path / "resume.pt", weights_only=True)["step"] == 3
