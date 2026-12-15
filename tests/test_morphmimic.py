"""Compare both paths to direct deployment on the same G1 artifact."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from motius.pipelines.morphmimic import MorphMimicPipeline


def test_bad_release(tmp_path):
    (tmp_path / "policy.onnx").write_bytes(b"bad")
    with pytest.raises(ValueError, match="release"):
        MorphMimicPipeline.from_pretrained(tmp_path)


@pytest.mark.skipif(not os.environ.get("MORPHMIMIC_G1"), reason="requires G1 deployment assets")
def test_onnx():
    import onnxruntime as ort
    path = Path(os.environ["MORPHMIMIC_G1"])
    model = MorphMimicPipeline.from_pretrained(path)
    config = json.loads((path / "g1_amber.json").read_text())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    oracle = ort.InferenceSession(str(path / "policy.onnx"), sess_options=opts,
                                  providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1512)
    for batch in (1, 4, 64):
        raw = {k: np.asarray(v, dtype=np.float32) for k, v in config["inputs"].items()}
        for desc in oracle.get_inputs():
            if desc.name not in raw:
                data = rng.standard_normal([batch, *desc.shape[1:]]).astype(np.float32)
                raw[desc.name] = data > 0 if desc.type == "tensor(bool)" else data
        motion, human = oracle.run(["action_motion", "action_human"], raw)
        obs = raw["obs_history"]
        np.testing.assert_array_equal(model(obs, goal_motion=raw["goal_motion"]), motion)
        args = {k: raw[k] for k in ("human_point_mask", "human_frame_mask", "human_heading",
                                    "human_heading_mask", "goal_human")}
        np.testing.assert_array_equal(model(obs, **args), human)
        with pytest.raises(ValueError, match="mask"):
            model(obs, goal_human=raw["goal_human"])
        with pytest.raises(ValueError, match="goal"):
            model(obs, goal_motion=raw["goal_motion"], **args)
