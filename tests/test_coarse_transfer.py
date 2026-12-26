"""Paired residual matching has no control path into the sampled program."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_coarse_flow import sample
from test_coarse_motion import synthetic

from motius.coarse.kinematics import BODY73, heading, six, to_global, tr
from motius.coarse.objective import Positions, project6
from motius.coarse.program import condition
from motius.coarse.transfer import Phases, residual_loss
from motius.coarse.weak import DraftBank, consistency


def example(n=24):
    rig, local, _root, p = synthetic(n)
    g = to_global(local, rig.parents)[:, BODY73]
    c = p.execute()
    pose = six(tr(heading(c[:, 3]))[:, None] @ g).reshape(n, 144)
    stream = condition(c)
    stream[:, 41:] = 0.0
    return rig, stream, np.column_stack([stream, pose]).astype("f")


def test_sources_are_training_only_and_interpolated_inside_their_clip(tmp_path):
    rig, stream, x = example()
    primary = tmp_path / "draft.npz"
    alt = tmp_path / "second.npz"
    names = ["east", "west"]
    for f in (primary, alt):
        np.savez(f, observations=np.tile(stream, (2, 1)), sizes=[24, 24], keys=names)
    drafts = DraftBank(primary, "cpu", alt, 0.25)
    bank = SimpleNamespace(
        x=torch.tensor(np.concatenate([x, x * 2]))[:, None],
        keys=names[::-1],
        table=torch.tensor([[0, 24], [24, 24]]),
        sharded=False,
    )
    a = tmp_path / "phase.npz"

    def record(split="train", grid=(0.0, 1.0, 2.0)):
        np.savez(
            a,
            provenance=json.dumps(
                {"source": "s", "drafts": "d", "split": split, "count": 3}
            ),
            keys=names,
            sizes=[24, 24],
            lengths=[24, 24],
            phase=[grid, grid],
        )

    record()
    phase = Phases(a, bank, drafts, "s", "d")
    y = phase.aligned(
        torch.tensor([0, 1]), torch.tensor([[0, 10, 23, 24], [0, 10, 23, 30]])
    )
    torch.testing.assert_close(y[0], 2 * y[1])
    torch.testing.assert_close(y[1], torch.tensor(x[[0, 10, 23, 23]]))
    c, valid, source = phase.sample(8, 32)
    assert (
        c.shape == (8, 32, 83) and valid.sum() == 192 and source.shape == (6, 32, 227)
    )
    m, _ = sample(24)
    ref = copy.deepcopy(m.net).eval().requires_grad_(False)
    val, fields = consistency(
        m.net, ref, drafts, m.stats, Positions(rig.body), 8, 32, alignment=phase
    )
    assert fields.shape == (7,) and torch.isfinite(fields).all()
    val.backward()
    assert torch.isfinite(m.net.body.weight.grad).all()
    with pytest.raises(ValueError):
        Phases(a, bank, drafts, "wrong", "d")
    record("test")
    with pytest.raises(ValueError):
        Phases(a, bank, drafts, "s", "d")
    record(grid=[0.0, 0.0, 2.0])
    with pytest.raises(ValueError):
        Phases(a, bank, drafts, "s", "d")


def test_parallel_transport_ignores_unmatched_and_existing_details():
    rig, stream, x = example()
    fk = Positions(rig.body)
    c = torch.tensor(stream[None])
    src = torch.tensor(x[None])
    y = src[..., 83:].clone().requires_grad_(True)
    pos = fk(y)
    world = project6(y.unflatten(-1, (24, 6)))
    c[..., 17:29] = pos.index_select(-2, fk.tips).flatten(-2).detach()
    valid = torch.ones(1, len(x), dtype=torch.bool)

    def value(u, conf=c):
        return residual_loss(pos, u, conf, valid, src, fk)

    loss, coverage = value(world)
    assert loss < 1.0e-5 and coverage > 0.999
    wrong = world.clone()
    wrong[:, :, fk.tips] = wrong[:, :, fk.tips] @ torch.diag(
        torch.tensor([-1.0, 1.0, -1.0])
    )
    assert value(wrong)[0] > 0.02
    unpaired = c.clone()
    unpaired[..., 17:29] += 2.0
    assert value(wrong, unpaired)[1] == 0
    detailed = c.clone()
    detailed[..., 41:] = 1.0
    assert value(wrong, detailed)[0] == 0
    loss.backward()
    assert torch.isfinite(y.grad).all()
