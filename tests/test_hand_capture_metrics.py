import numpy as np
import pytest

from motius.evaluation.hand_capture_metrics import evaluate_hand_track, summarize_hand_tracks


def test_similarity_geometry_and_palm():
    p = np.random.default_rng(3).normal(size=(4, 21, 3)) * .05
    p[:, 0] = 0
    rz = np.array([[0., -1, 0], [1, 0., 0], [0, 0, 1]])
    mesh = np.ones((4, 778, 3))
    pred = 2 * p @ rz + 2
    a = evaluate_hand_track(pred, p, frame_ids=np.arange(4), valid=np.ones(4, bool),
                            predicted=np.ones(4, bool), palm=rz[None].repeat(4, 0),
                            reference_palm=np.eye(3)[None].repeat(4, 0),
                            vertices=mesh+2, reference_vertices=mesh)
    assert np.all(a.mpjpe > 0)
    np.testing.assert_allclose(a.pa_mpjpe, 0, atol=1e-10)
    np.testing.assert_allclose(a.palm, 90.)
    np.testing.assert_allclose(a.pve, 0.)


def test_masks_and_gaps_are_not_acceleration_samples():
    p = np.random.default_rng(32).normal(size=(8, 21, 3)) * .05
    q = p.copy()
    q[2, 4::4, 0] += .01
    q[4] = np.nan
    p[3] = -1
    spec = dict(frame_ids=[1, 2, 3, 4, 5, 6, 7, 9],
                valid=~np.all(p == -1, axis=(1, 2)), predicted=np.arange(8) != 4)
    a = evaluate_hand_track(q, p, **spec)
    assert a.acceleration.shape == (1,)
    np.testing.assert_allclose(a.acceleration, .01*900*5/21)
    np.testing.assert_allclose(a.tip, [0, 0, 10, 0, 0, 0])
    s = summarize_hand_tracks([a])
    assert s["coverage_pct"] == 600/7
    assert s["valid_frames"] == 7 and s["covered_frames"] == 6
    assert s["palm_deg"] is None and s["pve_mm"] is None
    np.testing.assert_allclose(s["tip95_mm"], 7.5)
    with pytest.raises(ValueError, match="Nonfinite"):
        evaluate_hand_track(q, p, **{**spec, "predicted": np.ones(8, bool)})


def test_absent_and_invalid_tracks():
    q = np.ones((4, 21, 3))
    args = dict(frame_ids=np.arange(4), valid=np.ones(4, bool))
    empty = evaluate_hand_track(q, q, predicted=np.zeros(4, bool), **args)
    s = summarize_hand_tracks([empty])
    assert s["coverage_pct"] == 0 and s["mpjpe_mm"] is None
    with pytest.raises(ValueError, match="Degenerate"):
        evaluate_hand_track(q, q, predicted=np.ones(4, bool), **args)
    with pytest.raises(ValueError, match="increasing"):
        evaluate_hand_track(q, q, predicted=np.ones(4, bool), valid=np.ones(4, bool), frame_ids=[0,1,1,2])


def test_dexycb_tip_conventions():
    from motius.evaluation.hand_capture_metrics import dexycb_landmarks
    j = np.zeros((2, 16, 3))
    v = np.broadcast_to(np.arange(778)[None, :, None], (2, 778, 3))
    for side, middle in (("left", 445), ("right", 444)):
        data = dexycb_landmarks(j, v, side=side)
        np.testing.assert_array_equal(data[1, 4::4, 2], [745, 317, middle, 556, 673])
