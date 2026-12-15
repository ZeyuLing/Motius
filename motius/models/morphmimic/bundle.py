"""Verified G1 policy export. ONNX Runtime is optional outside deployment."""
import hashlib
import json
from pathlib import Path

import numpy as np

from motius.models.base_model_bundle import ModelBundle
from motius.registry import MODEL_BUNDLES


POLICY = 'cf95194793e4732447f66432fc2381d82dd7c3d82c94da15ad074f2cfe295512'
G1 = '226eddf1ee7b2d1decce495f9c92da30c35bcd7c6e8dca12726cff0a24eaa055'


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected MorphMimic release for {path.name}")
    return data


@MODEL_BUNDLES.register_module()
class MorphMimicBundle(ModelBundle):
    def __init__(self, directory, providers=("CPUExecutionProvider",)):
        super().__init__()
        directory = Path(directory)
        policy = checked(directory / "policy.onnx", POLICY)
        self.robot = json.loads(checked(directory / "g1_amber.json", G1))
        self.checkpoint_sha256 = POLICY
        self.constants = {k: np.asarray(v, dtype=np.float32) for k, v in self.robot["inputs"].items()}
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(policy, sess_options=options, providers=list(providers))

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        return cls(pretrained_model_name_or_path, **kwargs)

    def forward(self, inputs, interface):
        return self.session.run(["action_" + interface], {**inputs, **self.constants})[0]
