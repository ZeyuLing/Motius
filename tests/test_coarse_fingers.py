"""An optional finger readout must not change a body prediction or a chosen lock."""

from dataclasses import asdict

import numpy as np
import pytest
import torch
from test_coarse_flow import sample

from motius.coarse.edit import local_keys
from motius.coarse.fingers import FORMAT, PARTS, FingerFilter, digits
from motius.coarse.kinematics import BODY73, from_six, six
from motius.coarse.pack import file_hash
from motius.coarse.sample import Sampler


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def fixture(path):
    s, p = sample(257)
    # Two short articulated fingers in the synthetic skeleton.
    s.rig.parents[[14, 15, 41, 42]] = [13, 14, 40, 41]
    s.rig.parents[67] = 66
    ids = digits(s.rig)
    assert ids == (13, 14, 40, 41)
    for layer in (s.net.body, s.net.extra[-1]):
        torch.nn.init.normal_(layer.weight, std=0.03)
    f = path / "base.pt"
    q = path / "fingers.pt"
    torch.save(
        {
            "ema": s.net.state_dict(),
            "config": asdict(s.net.cfg),
            "stats": s.stats,
            "rig": s.rig.as_dict(),
        },
        f,
    )
    weights = {
        k: v.clone() for k, v in s.net.state_dict().items() if k.split(".")[0] in PARTS
    }
    for k, v in weights.items():
        if k.startswith("extra.") and v.is_floating_point():
            v.add_(torch.randn_like(v) * 0.02)
    block = {
        "format": FORMAT,
        "base": file_hash(f),
        "joints": list(ids),
        "smooth": 0.6,
        "boost": 0.2,
        "head": weights,
    }
    torch.save(block, q)
    return f, q, p.execute(), block


@pytest.mark.parametrize("length", [1, 2, 6, 7, 8, 15, 16, 81, 192, 384])
def test_filter_matches_full_at_arbitrary_boundaries(length):
    rng = np.random.default_rng(407)
    x = from_six(rng.normal(size=(length, 73, 6)).astype("f"))
    y = x.copy()
    filt = FingerFilter((13, 14), 0.6, 0.2)
    h = filt.apply(x)
    a = six(x[:, filt.joints])

    def box(radius):
        return np.array(
            [a[max(0, j - radius) : j + 1 + radius].mean(0) for j in range(length)]
        )

    ref = from_six(a + 0.6 * (box(1) - a) + 0.2 * (box(1) - box(7)))
    np.testing.assert_allclose(h[:, filt.joints], ref, atol=2.0e-6)
    assert np.max(abs(np.linalg.det(h[:, filt.joints]) - 1)) < 1.0e-5
    for size in (1, 4, 20, 96):
        blocks = [x[i : i + size] for i in range(0, length, size)]
        r = list(filt.stream(iter(blocks)))
        assert list(map(len, r)) == list(map(len, blocks))
        np.testing.assert_array_equal(np.concatenate(r), h)
    np.testing.assert_array_equal(h[:, BODY73], x[:, BODY73])
    np.testing.assert_array_equal(x, y)
    assert not list(filt.stream([]))


def test_calibration_cannot_override_body_or_key(tmp_path):
    b, h, c, _ = fixture(tmp_path)
    raw = Sampler.load(b)
    alt = Sampler.load(b, hand_head=h)
    for k in raw.net.state_dict():
        if k.split(".")[0] not in PARTS:
            assert torch.equal(raw.net.state_dict()[k], alt.net.state_dict()[k])
    for mode in ("joint", "cached", "history", "buffered"):
        kwargs = {"window": 80, "overlap": 24, "steps": 3, "mode": mode, "seed": 191}
        x = raw.generate(c, **kwargs)
        y = alt.generate(c, **kwargs)
        np.testing.assert_array_equal(x[:, BODY73], y[:, BODY73])
        assert abs(y[:, 13] - x[:, 13]).max() > 1.0e-3
        r = local_keys(y, alt.rig, {"J13": [[6, 0, 0, 0, 1], [12, 0, 0, 0, 1]]})
        np.testing.assert_array_equal(r[:6], y[:6])
        np.testing.assert_array_equal(r[13:], y[13:])
        np.testing.assert_allclose(
            r[6:13, 13], np.tile(np.eye(3), (7, 1, 1)), atol=1.0e-6
        )


@pytest.mark.parametrize("mode", ["cached", "buffered"])
def test_stream_uses_same_frame_order_as_unfiltered(tmp_path, mode):
    b, h, c, _ = fixture(tmp_path)
    alt = Sampler.load(b, hand_head=h)
    base = Sampler(alt.net, alt.stats, alt.rig)
    kw = {
        "seed": 191,
        "window": 64,
        "overlap": 17,
        "steps": 2,
        "mode": mode,
        "recurrence": 0.85,
    }

    def chunks():
        yield c[:7]
        yield c[7:150]
        yield c[150:]

    expected = list(base.stream(chunks(), **kw))
    result = list(alt.stream(chunks(), **kw))
    assert list(map(len, expected)) == list(map(len, result))
    np.testing.assert_array_equal(
        np.concatenate(result), alt.fingers.apply(np.concatenate(expected))
    )


@pytest.mark.parametrize(
    "failure", ["hash", "parts", "nonfinite", "order", "invalid", "body"]
)
def test_fail_closed_on_incompatible_install(tmp_path, failure):
    b, h, _c, d = fixture(tmp_path)
    k = next(iter(d["head"]))
    if failure == "hash":
        d["base"] = "0" * 64
    if failure == "parts":
        del d["head"][k]
    if failure == "nonfinite":
        d["head"][k].fill_(float("nan"))
    if failure == "order":
        d["joints"].reverse()
    if failure == "invalid":
        d["smooth"] = 2
    if failure == "body":
        d["head"]["body.bias"] = torch.zeros(144)
    torch.save(d, h)
    with pytest.raises(ValueError):
        Sampler.load(b, hand_head=h)
    with pytest.raises(ValueError):
        FingerFilter((12,), 0.6, 0.2)


def test_optional_readout_from_command_line(tmp_path, monkeypatch):
    import json
    import sys

    from motius.coarse.__main__ import cli

    checkpoint, hand, _, _ = fixture(tmp_path)
    source = tmp_path / "program.json"
    output = tmp_path / "result.npz"
    _, p = sample(46)
    source.write_text(json.dumps(p.to_dict()))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coarse",
            "refine",
            str(source),
            str(output),
            "--hand-head",
            str(hand),
            "--checkpoint",
            str(checkpoint),
            "--allow-residual",
            "--no-floor",
            "--no-support",
            "--steps",
            "2",
            "--seed",
            "82",
        ],
    )
    cli()
    with np.load(output) as z:
        wanted = Sampler.load(checkpoint, hand_head=hand).generate(
            z["curves"], steps=2, seed=82
        )
        np.testing.assert_allclose(z["raw_local"], wanted, atol=2.0e-6)


@pytest.mark.parametrize("mode", ["joint", "cached", "history", "buffered"])
def test_paired_readout_identical_to_independent_solves(tmp_path, mode):
    b, h, c, _ = fixture(tmp_path)
    base = Sampler.load(b)
    alt = Sampler.load(b, hand_head=h)
    opts = {
        "seed": 13,
        "window": 37,
        "overlap": 15,
        "mode": mode,
        "steps": 3,
        "recurrence": 0.77,
    }
    old = base.generate(c, **opts)
    new = alt.generate(c, **opts)
    adapted, reference = alt.generate_pair(c, **opts)
    np.testing.assert_array_equal(reference, old)
    np.testing.assert_array_equal(adapted, new)
    np.testing.assert_array_equal(reference[:, BODY73], adapted[:, BODY73])


def test_free_fingers_only_after_projection(tmp_path):
    from motius.coarse.api import refine

    b, h, _, _ = fixture(tmp_path)
    _, prog = sample(41)
    base = Sampler.load(b)
    alt = Sampler.load(b, hand_head=h)
    keep = np.setdiff1d(np.arange(73), alt.fingers.joints)
    opts = {"seed": 28, "strict": False, "steps": 3, "window": 21, "overlap": 9}
    keys = {alt.rig.names[13]: [[7, 0, 0, 1, 0], [15, 0, 0, 1, 0]]}
    for tracks in (None, keys):
        before = refine(base, prog, fingers=tracks, **opts).final
        after = refine(alt, prog, fingers=tracks, **opts).final
        np.testing.assert_array_equal(before.local[:, keep], after.local[:, keep])
        for k in ("goals", "root", "required", "support", "residual"):
            np.testing.assert_array_equal(getattr(after, k), getattr(before, k))
        if tracks:
            np.testing.assert_array_equal(
                before.local[7:16, 13:16], after.local[7:16, 13:16]
            )
        assert np.max(abs(before.local[:, 40:42] - after.local[:, 40:42])) > 1.0e-6


@pytest.mark.parametrize("prop", ["shaft", "box"])
def test_contact_solve_has_priority_over_readout(prop):
    from test_coarse_box import carrier
    from test_coarse_grasp import hands

    from motius.coarse.fingers import apply_unbound
    from motius.coarse.grasp import grasp_shaft
    from motius.coarse.interaction import scene
    from motius.coarse.kinematics import axis_angle, to_global, unit
    from motius.coarse.project import project

    rig, local, root, p = hands()
    if prop == "box":
        p = scene(p, [carrier(p)])
        held = slice(3, p.frames - 4)
    else:
        arms = rig.positions(local, root)[:, np.array([[10, 11, 12], [37, 38, 39]])]
        direction = unit(arms[:, 1, 0] - arms[:, 0, 0])
        butt = arms[:, :, 0].mean(1) + np.array([0, 0.03, 0.32]) - 0.38 * direction
        p, _, _ = grasp_shaft(
            program=p,
            rig=rig,
            start=0,
            butt=butt,
            tip=butt + 1.1 * direction,
            joints=["Rhand", "Lhand"],
            distances_along=[0.21, 0.55],
            reference=to_global(local, rig.parents)[:, [12, 39]],
            arms=arms,
            slants=[0.15, 0.31],
            signs=[1.0, 1.0],
        )
        held = slice(None)
    out = project(local, p.execute(), rig, p, auto_support=False, strict=True)
    before = out.local.copy()
    alt = local.copy()
    alt[:, digits(rig)] = axis_angle(2, np.array(0.9))
    apply_unbound(out, alt, digits(rig), rig, p)
    np.testing.assert_array_equal(before[held], out.local[held])
    np.testing.assert_array_equal(before[:, BODY73], out.local[:, BODY73])
    out.check()
