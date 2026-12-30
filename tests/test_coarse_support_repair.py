"""Opt-in support recovery and fixed-grip arm motion."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from motius.coarse import arm_posture as arms
from motius.coarse import repair
from motius.coarse.api import refine
from motius.coarse.edit import resize, retarget
from motius.coarse.interaction import errors, scene
from motius.coarse.kinematics import (
    BASES,
    BENDS,
    BODY73,
    EXTRA73,
    TIPS,
    norm,
    to_global,
    tr,
    vec,
)
from motius.coarse.project import Result, project
from motius.coarse.repair import repair_support
from motius.coarse.surface import geometry, touch
from test_coarse_box import carrier
from test_coarse_grasp import hands
from test_coarse_motion import synthetic


def fixture(n, feet):
    rig, q, r, _ = synthetic(n)
    q = q.astype(float)
    r = r.astype(float)
    x = rig.positions(q, r)
    w = np.zeros((n, 4), bool)
    goals = x[:, BODY73[TIPS]].copy()
    f = n // 2
    if feet:
        w[:, 2:] = True
        r[f, 1] += 0.054
    else:
        r[f, 1] -= x[f, :, 1].min() + 0.021
    res = norm(rig.positions(q, r)[:, BODY73[TIPS]] - goals)
    return rig, Result(r, q, goals, np.zeros_like(w), w, res)


@pytest.mark.parametrize("n", [9, 30, 106])
@pytest.mark.parametrize("feet", [True, False])
def test_recover_original_feet_or_raise_free_pose(n, feet):
    rig, p = fixture(n, feet)
    old = p.local.copy()
    before = p.root.copy()
    goals = p.goals.copy()
    q = repair_support(p, rig, 0.095, strict=True)
    assert q is not p and repair_support(q, rig, 0.095, strict=True) is q
    assert q.support is p.support and q.goals is p.goals
    assert np.max(norm(q.root - p.root)) < 0.095
    x = rig.positions(q.local, q.root)
    assert x[..., 1].min() > -1.0e-6
    np.testing.assert_allclose(
        x[:, BODY73[TIPS]][p.support], goals[p.support], atol=0.000005
    )
    np.testing.assert_allclose(
        q.residual, norm(x[:, BODY73[TIPS]] - goals), atol=1.0e-6
    )
    np.testing.assert_array_equal(p.root, before)
    np.testing.assert_array_equal(p.local, old)
    np.testing.assert_array_equal(q.goals, goals)
    np.testing.assert_array_equal(q.local[:, EXTRA73], old[:, EXTRA73])
    # Seven frames of root correction and a further open twelve-frame
    # smoothing window on the free chains.
    distance = abs(np.arange(n) - n // 2)
    np.testing.assert_array_equal(q.local[distance >= 19], old[distance >= 19])
    np.testing.assert_array_equal(q.root[distance > 7], before[distance > 7])


def test_short_pose():
    rig, p = fixture(15, False)
    q = Result(**{k: v[7:8] for k, v in vars(p).items() if isinstance(v, np.ndarray)})
    u = repair_support(q, rig, 0.03, strict=True)
    assert len(u.root) == 1 and rig.positions(u.local, u.root)[..., 1].min() > -1.0e-6


@pytest.mark.parametrize("feet", [False, True])
def test_failed_budget_keeps_original(feet):
    rig, p = fixture(22, feet)
    assert repair_support(p, rig, 0.002) is p
    assert repair_support(p, rig, 0.0) is p
    with pytest.raises(ValueError, match="Support or floor"):
        repair_support(p, rig, 0.002, strict=True)
    p.required[:, 0] = True
    assert repair_support(p, rig, 0.095) is p


@pytest.mark.parametrize("budget", [-0.1, np.inf, np.nan, True, "0.03", np.ones(3)])
def test_invalid_budget(budget):
    r, q, _, p = synthetic()
    with pytest.raises(ValueError, match="support repair"):
        project(q, p.execute(), r, p, support_repair=budget)


def test_contact_opt_in_excludes_track_edits(monkeypatch):
    rig, q, _, p = synthetic(25)
    c = p.execute()[:, :21]
    calls = []

    def call(pose, r, limit, strict=False):
        assert r is rig
        calls.append((limit, strict))
        return pose

    monkeypatch.setattr(repair, "repair_support", call)
    project(q, c, rig)
    for args in [
        {"frozen_upper": True},
        {"frozen_digits": True},
        {"auto_support": False},
        {"floor": False},
        {"guard": False},
        {"continuity": False},
        {"soft": 0.0},
    ]:
        project(q, c, rig, support_repair=0.041, **args)
    extra = np.pad(c, ((0, 0), (0, 42)))
    extra[:, 21:24] = [0.4, 0.1, 0.3]
    project(q, extra, rig, support_repair=0.041)
    assert not calls
    project(q, c, rig, support_repair=0.041)
    assert calls == [(0.041, False)]


def test_api_default_identity():
    rig, q, _, p = synthetic(25)
    p = replace(p, values=p.values[:, :21])
    sampler = SimpleNamespace(rig=rig, generate=lambda x: q.copy())
    a = refine(sampler, p)
    b = refine(sampler, p, support_repair=0.095, strict=False)
    for x, y in [
        (a.raw, b.raw),
        (a.curves, b.curves),
        (a.final.local, b.final.local),
        (a.final.root, b.final.root),
    ]:
        np.testing.assert_array_equal(x, y)


def box():
    rig, q, _, p = hands()
    p = replace(p, values=p.values[:, :21].copy(), tracks={})
    p = scene(p, [carrier(p)])
    c = p.execute()
    return rig, q, p, c, project(q, c, rig, p, strict=True)


def test_never_overwrite_rigid_grips(monkeypatch):
    r, q, p, c, z = box()

    def nope(*a, **kw):
        pytest.fail("must preserve an explicit grip")

    monkeypatch.setattr(repair, "repair_support", nope)
    y = project(q, c, r, p, strict=True, support_repair=0.095)
    np.testing.assert_array_equal(z.local, y.local)
    np.testing.assert_array_equal(z.root, y.root)


@pytest.mark.parametrize("move", [False, True])
def test_adjust_at_fixed_wrist(move):
    r, _q, p, c, z = box()
    target = resize(r, leg=1.04, arm=0.97)
    kw = {"movable": move, "world_pins": [13]}
    before, offset = retarget(z, c, p, r, target, **kw)
    after, d = retarget(z, c, p, r, target, **kw, preserve_flexion=True)
    np.testing.assert_array_equal(offset, d)
    np.testing.assert_array_equal(after.root, before.root)
    np.testing.assert_array_equal(after.goals, before.goals)
    assert not d[13].any()
    if not move:
        assert not d.any()
    x = target.positions(after.local, after.root)
    b = geometry(p, d)
    u = vec(tr(b.rotation)[:, None], x - b.center[:, None])
    assert not touch(u[:, target.parents[1:]], u[:, 1:], b.extent).any()
    m, a = errors(after, target, c, p)
    assert m.max() < 0.001 and a.max() < np.radians(0.1)
    assert x[..., 1].min() > -0.001
    np.testing.assert_array_equal(before.local[:, EXTRA73], after.local[:, EXTRA73])
    fixed = np.setdiff1d(np.arange(73), BODY73[np.r_[BASES[:2], BENDS[:2]]])
    np.testing.assert_allclose(
        x[:, fixed], target.positions(before.local, before.root)[:, fixed], atol=3.0e-6
    )
    np.testing.assert_allclose(
        to_global(after.local, target.parents)[:, [39, 12]],
        to_global(before.local, target.parents)[:, [39, 12]],
        atol=3.0e-6,
    )


def test_nontrivial_clavicle_freedom():
    rig, _, p, c, z = box()
    target = resize(rig, arm=0.97)
    u, _ = retarget(z, c, p, rig, target)
    candidate = arms._candidate(z, rig, u, target, 0.7)
    x = target.positions(u.local, u.root)
    y = target.positions(candidate.local, candidate.root)
    assert norm(x[:, [37, 10]] - y[:, [37, 10]]).max() > 1.0e-5
    np.testing.assert_allclose(x[:, [39, 12]], y[:, [39, 12]], atol=3.0e-6)
    with pytest.raises(TypeError, match="boolean"):
        retarget(z, c, p, rig, target, preserve_flexion=1)


def test_degenerate_and_explicit_pose_hints_are_untouched():
    rig, _, p, c, z = box()
    delta = np.zeros_like(z.root)
    other = resize(rig, arm=0.97)
    u = np.zeros((len(c), 63))
    u[:, :21] = c[:, :21]
    u[:, 21] = 1
    assert arms.preserve_flexion(z, u, p, rig, other, z, delta) is z
    assert arms.preserve_flexion(z, c, p, rig, rig, z, delta) is z
    fail = replace(z, surface_hits=1)
    assert arms.preserve_flexion(z, c, p, rig, other, fail, delta) is fail
    other.offsets[10] = 0.0
    assert arms.preserve_flexion(z, c, p, rig, other, z, delta) is z


def test_generated_wrist_axis_is_not_an_elbow_override(monkeypatch):
    rig, _, p, c, z = box()
    target = resize(rig, arm=0.97)
    base, delta = retarget(z, c, p, rig, target)
    assert c.shape[1] == 63 and c[:, 39:51].any()
    seen = []

    def spy(*args):
        seen.append(args[-1])
        return args[2]

    monkeypatch.setattr(arms, "_candidate", spy)
    out = arms.preserve_flexion(z, c, p, rig, target, base, delta)
    assert out is base and len(seen) > 0
    count = len(seen)
    copy = c.copy()
    copy[:, 21] = 0.2
    assert arms.preserve_flexion(z, copy, p, rig, target, base, delta) is base
    assert len(seen) == count


@pytest.mark.parametrize("cut", [0, 1])
def test_retain_safe_fraction_at_a_contact(cut):
    # A forward-reaching arm, in metres. Its distal point descends by
    # six centimetres. Either centre may hit its admissible lower bound.
    u = np.zeros((2, 2, 2, 3))
    u[..., 0] = 1
    v = u.copy()
    v[..., 1] = -0.1
    v /= norm(v)[..., None]
    before = v.copy()
    mask = np.array([[True, False], [True, True]])
    base = np.zeros((2, 2, 1, 3))
    base[..., 1] = 1.0
    lengths = np.full((2, 2, 2, 1), 0.3)

    def fk(v):
        return base + np.cumsum(v * lengths, axis=-2)

    y = fk(v)
    guard = np.zeros((2, 2, 2))
    guard[0, :, cut] = 0.99
    z = repair._retract(u, v, mask, base, lengths, y, guard)
    np.testing.assert_allclose(norm(z), 1.0, atol=1.0e-10)
    np.testing.assert_array_equal(z[1], before[1])
    np.testing.assert_array_equal(z[0, 1], before[0, 1])
    hit = fk(z)[0, 0, cut, 1]
    assert 0.99 - 1.0e-7 < hit < 0.99 + 1.0e-7
    assert np.all(z[0, 0, :, 1] < 0.0)
