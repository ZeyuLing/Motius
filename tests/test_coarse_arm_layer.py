"""Transfer a single arm on the Vicon hierarchy. No learned weights required."""

from dataclasses import replace

import numpy as np
import pytest
from test_coarse_pulse_edit import example

from motius.coarse.api import Animation
from motius.coarse.arm_layer import lock_arm
from motius.coarse.kinematics import BODY73, TIPS, axis_angle, norm
from motius.coarse.program import Program
from motius.coarse.pulse_edit import confirm


def _pair(key):
    edit, x, rig, i = example(key)
    p = edit.program
    donor = Animation(p, p.execute(), x.local, x, rig)
    other = {k: np.array(v, copy=True) for k, v in p.tracks.items()}
    other[key][:, 1:] = other[key][0, 1:]
    before = Program.independent(p.frames, other)
    q = x.local.copy()
    q[:, i - 3 : i + 24] = q[0, i - 3 : i + 24]
    q[:, 0] = q[:, 0] @ axis_angle(1, 0.08)
    q[:, 4] = q[:, 4] @ axis_angle(0, 0.02)
    q[:, 64] = q[:, 64] @ axis_angle(0, 0.06)
    r = x.root.copy() + np.array([0.23, 0, 0.31])
    goals = rig.positions(q, r)[:, BODY73[TIPS]]
    source = Animation(
        before, before.execute(), q, replace(x, local=q, root=r, goals=goals), rig
    )
    return edit, source, donor, i


@pytest.mark.parametrize("key", ["Lhand", "Rhand"])
def test_single_arm_preserves_lower_body_torso_and_other_arm(key):
    edit, source, donor, i = _pair(key)
    a = source.final.local.copy()
    b = donor.final.local.copy()
    out = lock_arm(edit, source, donor)
    end = out.final
    np.testing.assert_array_equal(source.final.local, a)
    np.testing.assert_array_equal(donor.final.local, b)
    np.testing.assert_array_equal(end.root, source.final.root)
    outside = np.r_[0 : i - 3, i + 24 : 73]
    assert len(outside) == 46
    np.testing.assert_array_equal(end.local[:, outside], a[:, outside])
    np.testing.assert_array_equal(end.local[:, i + 1 : i + 24], b[:, i + 1 : i + 24])
    assert (
        np.max(
            norm(
                out.rig.positions(end.local, end.root)[:, i]
                - out.rig.positions(a, end.root)[:, i]
            )
        )
        > 0.15
    )
    assert confirm(edit, end, out.rig) is end
    xyz = out.rig.positions(end.local, end.root)
    np.testing.assert_allclose(
        end.residual, norm(xyz[:, BODY73[TIPS]] - end.goals), atol=1.0e-6
    )
    assert end.residual.max() < 0.02
    assert out.program is edit.program and out.raw is donor.raw


def test_reject_wrong_body_bindings_clock_and_unrelated_edit():
    edit, src, donor, _ = _pair("Rhand")
    p = src.program
    changed = {k: np.asarray(v).copy() for k, v in p.tracks.items()}
    changed["Lhand"][0, 1] += 0.1
    diff = Program.independent(p.frames, changed)
    altered = replace(src.rig, offsets=src.rig.offsets * 1.1)
    for s, d in [
        (src, replace(donor, rig=altered)),
        (src, src),
        (replace(src, program=diff), donor),
        (replace(src, program=Program.independent(p.frames + 1, p.tracks)), donor),
        (
            replace(
                src, final=replace(src.final, support=np.ones_like(src.final.support))
            ),
            donor,
        ),
    ]:
        with pytest.raises(ValueError):
            lock_arm(edit, s, d)
    for v in (
        {"turns": []},
        {"turns": [0, 1, 2, 3]},
        {"turns": np.array([4, 8, 11, p.frames])},
        {"axis": 1.2},
        {"axis": False},
        {"wrist": "Lfoot"},
    ):
        with pytest.raises(ValueError):
            confirm(replace(edit, **v), donor.final, donor.rig)
