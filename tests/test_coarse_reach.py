"""Acceptance of the optional contact-aware wrist and turn adjustments."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import block_diag
from test_coarse_motion import synthetic
from test_coarse_recover import example

from motius.coarse import reach, turns
from motius.coarse.kinematics import BODY73, EXTRA73, TIPS, norm, to_global
from motius.coarse.program import EFFECTORS
from motius.coarse.project import project


@pytest.mark.parametrize("n,dim", [(3, 2), (5, 9), (16, 4)])
def test_damped_normal_equations(n, dim):
    rng = np.random.default_rng(n)
    C = rng.normal(size=(n, 4, dim))
    V = rng.normal(size=(n, 5, dim))
    L = rng.normal(size=(n, dim))
    H = rng.normal(size=L.shape)
    B = np.swapaxes(C, 1, 2) @ C
    w = 0.1 + rng.random(n)
    A = rng.normal(size=(n - 2, 4))
    F = rng.normal(size=(n - 1, 5))
    actual = reach._solve(B, H, 0.33, w, 1.7, C, A, L, V, F)
    # Independent dense construction of each finite difference. The
    # regularizer on the increment, unlike the residuals, is zero padded.
    eye = np.pad(np.eye(n), ((2, 2), (0, 0)))
    d1 = np.diff(eye, axis=0)
    d2 = np.diff(eye, n=2, axis=0)
    damp = np.diag(w) + 0.33 * (d1.T @ d1) + 1.7 * (d2.T @ d2)
    mat = block_diag(*B) + np.kron(damp, np.eye(dim))
    rhs = H.ravel().copy()
    for order, design, err in [(1, V, F), (2, C, A)]:
        op = np.kron(np.diff(np.eye(n), n=order, axis=0), np.eye(design.shape[1]))
        J = op @ block_diag(*design)
        mat += J.T @ J
        rhs += J.T @ (J @ L.ravel() - err.ravel())
    np.testing.assert_allclose(
        actual.ravel(), np.linalg.solve(mat, rhs), rtol=1.0e-9, atol=1.0e-10
    )


@pytest.mark.parametrize("side", [0, 1])
def test_wrist_repair_retains_constraints(side):
    rig, o = example(side)
    r = o.root.copy()
    old = o.local.copy()
    before = rig.positions(old, r)
    keep = o.support | o.required
    keep[:, 2:] = True
    prev = o.residual.copy()
    gain = reach.improve(o, rig)
    cur = rig.positions(o.local, o.root)
    np.testing.assert_array_equal(o.root, r)
    np.testing.assert_array_equal(o.local[:, EXTRA73], old[:, EXTRA73])
    np.testing.assert_array_equal(o.local[:, BODY73[16:]], old[:, BODY73[16:]])
    np.testing.assert_allclose(
        cur[:, BODY73[TIPS]][keep], before[:, BODY73[TIPS]][keep], atol=2.0e-7
    )
    a, b = [to_global(x[:, BODY73]) for x in (old, o.local)]
    preserve = [0, 4, 7, *TIPS]
    np.testing.assert_allclose(a[:, preserve], b[:, preserve], atol=1.0e-6)
    np.testing.assert_allclose(
        o.residual, norm(cur[:, BODY73[TIPS]] - o.goals), atol=2.0e-6
    )
    assert gain >= 0 and o.residual.max() <= prev.max() + 1.0e-6
    assert (np.minimum(0.001, before[..., 1]) - cur[..., 1]).max() <= 2.0e-7


def test_reach_rejects_edits_and_detail(monkeypatch):
    rig, q, _root, p = synthetic(40)
    base = p.execute()[:, :21]
    calls = []
    monkeypatch.setattr(reach, "improve", lambda *a: calls.append(1))
    project(q, base, rig, p)
    assert not calls
    project(q, base, rig, p, reach=True)
    assert calls == [1]
    calls.clear()
    for kw in (
        {"frozen_upper": True},
        {"frozen_digits": True},
        {"soft": 1.0},
        {"continuity": False},
        {"guard": False},
        {"floor": False},
    ):
        project(q, base, rig, p, reach=True, **kw)
    rich = np.pad(base, ((0, 0), (0, 42)))
    rich[:, 22] = 0.4
    project(q, rich, rig, p, reach=True)
    assert not calls


@pytest.mark.parametrize("j", [0, 1, 2, 3])
def test_endpoint_order_includes_right_and_left_bindings(j):
    c = np.zeros((41, 63))
    points = np.ones((41, 73, 3))
    p = SimpleNamespace(bindings=[{"joint": EFFECTORS[j]}])
    locked = turns.guard_mask(c, p, points)
    limb = np.where(turns.ENDS == TIPS[j])[0][0]
    assert locked[limb] and locked.sum() == 1
    c[6, 33 + 6 * (j + 1)] = 1.0
    np.testing.assert_array_equal(turns.guard_mask(c, None, points), locked)
    c[:] = 0
    assert not turns.guard_mask(c, None, points).any()


def test_calibration_fit_roundtrip_and_playback(tmp_path):
    rig, q, r, p = synthetic(58)
    c = p.execute()
    local = q.astype(float)
    pred = local[:, BODY73]
    target = turns.powers(turns._anchors(pred[::2]))
    prior = turns.TurnPrior.fit(
        [(pred, c, target, np.zeros(5, bool)) for _ in range(3)]
    )
    prior.save(tmp_path / "model.npz")
    loaded = turns.TurnPrior.load(tmp_path / "model.npz")
    np.testing.assert_array_equal(loaded.coef, prior.coef)
    before = rig.positions(local, r)
    mask = turns._weights(c, p, before)
    loaded.apply(local, c, r, rig, p)
    after = rig.positions(local, r)
    np.testing.assert_allclose(
        before[:, BODY73[turns.ENDS]], after[:, BODY73[turns.ENDS]], atol=1.0e-10
    )
    for i, (a, b) in enumerate(turns.DESC):
        held = mask[:, i] == 0
        np.testing.assert_allclose(before[held, a:b], after[held, a:b], atol=1.0e-10)
    assert (np.minimum(0.001, before[..., 1]) - after[..., 1]).max() <= 1.0e-7
    with pytest.raises(ValueError, match="unbound"):
        turns.TurnPrior.fit([(pred, c, target, np.ones(5, bool)) for _ in range(3)])
    with pytest.raises(ValueError, match="Empty"):
        turns.TurnPrior.fit([])


@pytest.mark.parametrize("reach_mode", ["--reach", "--reach-all"])
def test_refine_uses_same_authored_stance_and_turn_prior(
    monkeypatch, tmp_path, reach_mode
):
    import json
    import sys

    from test_coarse_stance import scene, upright

    from motius.coarse.__main__ import cli
    from motius.coarse.api import execution
    from motius.coarse.sample import Sampler
    from motius.coarse.stance import StanceMap

    rig, q, _, _ = synthetic(81)
    p = scene()
    a = upright()
    b = a.copy()
    b[:, 1] += 0.04
    profile = StanceMap.fit([a], [b], rig)
    expected, staged, _ = execution(p, rig, authored=True, literal=True, stance=profile)
    source = tmp_path / "draft.json"
    dest = tmp_path / "out.npz"
    stance = tmp_path / "stance.json"
    calibration = tmp_path / "turns.npz"
    source.write_text(json.dumps(p.to_dict()))
    stance.write_text(json.dumps(profile.identity()))
    prior = turns.TurnPrior.fit(
        [(q[:, BODY73].astype(float), a, np.ones((3, 5)) * 0.12, np.zeros(5, bool))] * 3
    )
    prior.save(calibration)

    def generate(c, **kwargs):
        np.testing.assert_allclose(c, staged)
        assert kwargs["seed"] == 460
        return q.copy()

    sampler = SimpleNamespace(rig=rig, generate=generate)
    monkeypatch.setattr(Sampler, "load", lambda *a: sampler)
    argv = [
        "coarse",
        "refine",
        str(source),
        str(dest),
        "--checkpoint",
        "local.pt",
        "--authored",
        "--literal-wrists",
        "--seed",
        "460",
        reach_mode,
        "--stance",
        str(stance),
        "--turn-prior",
        str(calibration),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    cli()
    with np.load(dest, allow_pickle=False) as result:
        np.testing.assert_allclose(result["curves"], expected)
        np.testing.assert_allclose(
            result["positions"], rig.positions(result["local"], result["root"])
        )
        assert result["positions"].shape == (81, 73, 3)


@pytest.mark.parametrize("side", [0, 1])
def test_reach_world_roundtrip_is_rigid_with_float_motion(side):
    rig, o = example(side)
    # The projection result may be stored in float32, including the
    # spine. A second world-to-local pass must not amplify its noise.
    local = o.local.astype(np.float32).astype(np.float64)
    hard = o.support | o.required
    hard[:, 2:] = True
    trial, _ = next(
        reach._correction(o.root, local, rig, o.goals, hard, reach._SOLVES[0])
    )
    assert norm(trial - local).max() > 1.0e-4
    assert np.abs(np.linalg.det(trial) - 1.0).max() < 2.0e-7
    np.testing.assert_array_equal(trial[:, EXTRA73], local[:, EXTRA73])
