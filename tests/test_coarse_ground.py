"""Finite horizontal support, including leaving a platform with a rigid prop."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_coarse_box import carrier
from test_coarse_grasp import hands
from test_coarse_motion import synthetic

from motius.coarse.api import execution, refine
from motius.coarse.ground import Ground
from motius.coarse.interaction import bind_socket, scene
from motius.coarse.kinematics import BODY73, TIPS, norm, to_global, vec
from motius.coarse.program import Program, positions
from motius.coarse.project import project


def drop(q, start=5):
    v = q.execute()
    t = np.arange(q.frames)
    shift = -3.75 * np.maximum(0.0, (t - start) / (len(t) - 1 - start)) ** 2
    v[:, [1, 16, 19]] += shift[:, None]
    return Program(len(v), t, v), shift


def flight():
    rig, q, _, p = synthetic(24)
    p, _ = drop(p)
    pos = positions(p.execute())[:, 2]
    target = np.column_stack((np.arange(6), pos[:6]))
    p = bind_socket(p, "Lfoot", 0, 5, target.tolist(), [0.0, 0.0, 0.0])
    return rig, q, p


@pytest.mark.parametrize(
    "spans",
    [
        [(-1, 2)],
        [(1, 0)],
        [(0, 1), (1, 4)],
        [(True, 1)],
        [(0, 2.5)],
        [(1,)],
        [(1, 2, 3)],
        None,
        [3],
    ],
)
def test_invalid_intervals(spans):
    with pytest.raises(ValueError):
        Ground(spans)


def test_ground_spans_are_immutable_and_inclusive():
    s = [[1, 3], [4, 4], [6, 8]]
    plane = Ground(s)
    s[0][0] = 0
    assert plane.spans == ((1, 4), (6, 8))
    np.testing.assert_array_equal(plane.active(10), [0, 1, 1, 1, 1, 0, 1, 1, 1, 0])
    with pytest.raises(ValueError):
        plane.active(8)


def test_explicit_departure_and_palm_validation():
    rig, _, p = flight()
    assert Ground.departure(p) == Ground([(0, 5)])
    with pytest.raises(ValueError, match="explicit"):
        Ground.departure(synthetic(12)[-1])
    with pytest.raises(ValueError, match="timeline"):
        Ground([(0, 3)]).active(30, p)
    p.bindings.append({"joint": "Lhand", "start": 4, "end": 6, "palm_support": True})
    with pytest.raises(ValueError, match="palm"):
        execution(p, rig, floor=Ground([(0, 5)]))


def test_full_plane_is_identical_and_projection_does_not_mutate():
    rig, q, _, p = synthetic(18)
    plane = Ground([(0, 17)])
    a = execution(p, rig, authored=True)[0]
    b = execution(p, rig, authored=True, floor=plane)[0]
    before = b.copy()
    np.testing.assert_array_equal(a, b)
    normal = project(q, a, rig, p)
    scene_pose = project(q, b, rig, p, floor=plane)
    for name in ("local", "root", "goals", "support", "residual"):
        np.testing.assert_array_equal(getattr(scene_pose, name), getattr(normal, name))
    np.testing.assert_array_equal(b, before)


def test_flight_world_and_network_inputs_are_separate(tmp_path):
    rig, q, p = flight()
    plane = Ground.departure(p)
    active = plane.active(p.frames)
    v = p.execute()
    original = p.to_dict()
    c, staged, _ = execution(p, rig, authored=True, literal=True, floor=plane)
    bad = execution(p, rig, authored=True, literal=True)[0]
    np.testing.assert_allclose(
        positions(c)[~active, :2], positions(v)[~active, :2], atol=2.0e-6
    )
    assert positions(c)[-1, 0, 1] < -1.0 and positions(bad)[-1, 0, 1] > 0.03
    calls = []

    def generate(x, **options):
        assert not options
        calls.append(x)
        return q.copy()

    sampler = SimpleNamespace(rig=rig, generate=generate)
    out = refine(sampler, p, floor=plane, authored=True, literal=True)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], staged)
    assert calls[0][-1, 1] < -2.5
    assert not out.final.support[~active].any()
    assert np.all(out.final.required[:6, 2])
    assert p.to_dict() == original
    np.testing.assert_allclose(out.final.goals[:, 2], positions(c)[:, 2], atol=2.0e-6)
    assert out.final.root[-1, 1] < -2.0
    y = rig.positions(out.final.local, out.final.root)
    np.testing.assert_allclose(
        out.final.residual, norm(y[:, BODY73[TIPS]] - out.final.goals), atol=2.0e-6
    )
    assert out.metrics()["final"]["below_peak_mm"] < 1.0
    path = tmp_path / "motion.npz"
    out.save(path)
    with np.load(path) as z:
        np.testing.assert_array_equal(z["ground_spans"], [[0, 5]])
        np.testing.assert_array_equal(z["curves"], c)
        np.testing.assert_allclose(z["positions"], y)


def test_absent_floor_keeps_explicit_locks():
    rig, q, p = flight()
    sampler = SimpleNamespace(rig=rig, generate=lambda x: q.copy())
    out = refine(sampler, p, floor=Ground([]), authored=True, literal=True)
    assert out.metrics()["final"]["toe_below_mm"] is None
    assert out.final.required.sum() == 6 and not out.final.support.any()
    direct = project(q, out.curves, rig, p, floor=False, auto_support=False)
    np.testing.assert_array_equal(direct.local, out.final.local)


def test_stationary_airborne_foot_can_never_imply_support():
    rig, q, _, p = synthetic(22)
    z = p.execute()
    z[:, :3] = z[0, :3]
    z[:, 15:21] = z[0, 15:21]
    z[5:16, [1, 16, 19]] -= 4.0
    z[:, [16, 19]] -= 0.025
    plane = Ground([(0, 4), (16, 21)])
    r = project(q, z, rig, floor=plane)
    assert r.support[:5].all(axis=0)[2:].all()
    assert r.support[16:].all(axis=0)[2:].all()
    assert not r.support[5:16].any()
    np.testing.assert_allclose(r.goals[5:16], positions(z)[5:16], atol=2e-6)


def test_grasped_box_and_actor_fall_together():
    rig, q, _, p = hands()
    p, _ = drop(p)
    p = scene(p, [carrier(p)])
    c = p.execute()
    z = project(q, c, rig, p, floor=Ground([(0, 5)]), strict=True)
    assert z.root[-1, 1] < -2.0
    assert z.grip_penetration < 0.001 and z.marker_error.max() < 0.001
    world = to_global(z.local, rig.parents)
    x = rig.positions(z.local, z.root)
    for b in p.bindings:
        j = 39 if b["joint"] == "Lhand" else 12
        t = slice(b["start"], b["end"] + 1)
        actual = x[t, j] + vec(world[t, j], np.asarray(b["marker"]))
        center = np.asarray(b["track"])[t, 1:]
        np.testing.assert_allclose(actual, center + np.array(b["point"]), atol=1.0e-4)
