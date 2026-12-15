import numpy as np
import pytest

from motius.motion.representation.hand_reconstruction import (
    decode_fah_video, decode_haptic, decode_hand_crops, decode_hawor,
)
from motius.motion.representation.monocular_capture import (
    save_monocular_capture_result, load_monocular_capture_result,
)
from motius.motion.representation.video_hmr import decode_duomo, decode_wham
import importlib.util
from pathlib import Path


def tool(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "tools" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hand_data = tool("capture_mocap_demo").hand_data
driver = tool("run_mocap_reference")
SOURCES, commands, verify = driver.SOURCES, driver.commands, driver.verify

SHA = "a"*64


@pytest.mark.parametrize("method", sorted(SOURCES))
def test_reference_commands(method, tmp_path):
    run = commands(method, "in.mp4", tmp_path, tmp_path, "python", {"model.pt": SHA})
    assert run and all(cmd[0] == "python" and all(isinstance(s, str) for s in cmd) for cmd in run)
    assert len(run) == (2 if method == "tram" else 1)
    assert len(SOURCES[method][1]) == 40


def test_reference_artifact_mismatch(tmp_path, monkeypatch):
    def git(args, **kwargs):
        return SOURCES["hamer"][1] if "rev-parse" in args else ""
    monkeypatch.setattr("subprocess.check_output", git)
    (tmp_path / "demo.py").touch()
    (tmp_path / "model.pt").write_bytes(b"abc")
    with pytest.raises(ValueError, match="mismatch"):
        verify("hamer", tmp_path, {"model.pt": SHA})


@pytest.mark.parametrize("method", ["hamer", "wilor"])
def test_hands(method, tmp_path):
    hands = dict(pred_keypoints_3d=np.ones((2, 21, 3)), pred_vertices=np.ones((2, 778, 3)),
                 pred_cam=np.ones((2, 3)), pred_mano_params={})
    hands["pred_keypoints_3d"][:, 0] = [0, 0, 0]
    batch = dict(right=np.array([0, 1]), box_center=np.ones((2, 2)), box_size=np.ones(2))
    capture = hand_data(hands, batch)
    assert np.all(hands["pred_vertices"] == 1)
    items = [({**capture, "frame_id": f}, 0) for f in (1, 4)]
    data = decode_hand_crops(method, items, side="left", fps=30, checkpoint_sha256=SHA)
    path = tmp_path / "hand.npz"
    save_monocular_capture_result(data, path)
    track = load_monocular_capture_result(path).tracks[0]
    np.testing.assert_array_equal(track.frame_ids, [1, 4])
    np.testing.assert_array_equal(track.vertices_camera[1, 0], [-1, 1, 1])
    with pytest.raises(ValueError):
        decode_hand_crops(method, items, side="right", fps=30, checkpoint_sha256=SHA)


def test_haptic_order():
    row = dict(cJoints=np.arange(63).reshape(1, 21, 3), cHands=np.zeros((1, 778, 3)))
    args = dict(side="right", fps=30, checkpoint_sha256=SHA)
    data = decode_haptic([(0, row)], joint_order=np.arange(20, -1, -1), **args)
    np.testing.assert_array_equal(data.tracks[0].joints_camera[0, 1], [-3]*3)
    with pytest.raises(ValueError):
        decode_haptic([(0, row)], joint_order=[0]*21, **args)


def test_tracks():
    hand = dict(joints3d=np.ones((21, 3)), verts3d=np.ones((778, 3)), is_right=0)
    result = dict(model="fah-s", fps=30, frames=[
        dict(index=f, pred=[dict(**hand, track_id=5), dict(**hand, track_id=2)]) for f in (1, 3)])
    data = decode_fah_video(result, checkpoint_sha256=SHA)
    assert [t.track_id for t in data.tracks] == ["5_left", "2_left"]
    arrays = [np.zeros((2, 2, dim)) for dim in (3, 3, 45, 10)]
    data = decode_hawor((*arrays, [[True, False], [False, True]]), fps=30, checkpoint_sha256=SHA)
    np.testing.assert_array_equal(data.tracks[1].valid, [False, True])


def test_body_geometry():
    vertices = np.zeros((2, 6890, 3))
    raw = dict(frame_ids=[1, 3], pose=np.zeros((2, 72)), pose_world=np.zeros((2, 72)),
               betas=np.ones((2, 10)), trans=np.ones((2, 3)), trans_world=np.ones((2, 3)), verts=vertices)
    data = decode_wham(raw, track_id="a", fps=30, checkpoint_sha256=SHA)
    np.testing.assert_array_equal(data.tracks[0].frame_ids, [1, 3])
    raw = dict(valid_frame=[1, 0], pred_v3d_cam=vertices, pred_v3d_world=vertices+1)
    reg = np.eye(24, 6890)
    data = decode_duomo(raw, fps=30, checkpoint_sha256=SHA, regressor=reg)
    assert (data.tracks[0].joints_world == 1).all()
    raw["valid_frame"] = [1, 3]
    with pytest.raises(ValueError):
        decode_duomo(raw, fps=30, checkpoint_sha256=SHA, regressor=reg)


def test_headless_ik_preserves_frame_zero():
    class Solver:
        state = np.zeros(36)

        def retarget(self, pose):
            self.state[0] = pose
            self.state[3] = 1
            return self.state

    frames = [100, 101, 105]
    q = tool("run_gmr_reference").retarget(Solver(), frames)
    np.testing.assert_array_equal(q[:, 0], frames)
