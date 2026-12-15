"""WHAM recurrent network with checkpoint-compatible parameter names."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from motius.models.base_model_bundle import ModelBundle
from motius.registry import MODEL_BUNDLES
from .layers import Integrator, MotionDecoder, MotionEncoder, TrajectoryDecoder, TrajectoryRefiner


@MODEL_BUNDLES.register_module()
class WHAMBundle(ModelBundle):
    def __init__(self, d_embed=512, n_layers=3, d_feat=1024, pose_dr=0.15):
        super().__init__()
        context = d_embed + 51
        self.mask_embedding = nn.Parameter(torch.zeros(1, 1, 17, 2))
        self.motion_encoder = MotionEncoder(37, d_embed, pose_dr, "LSTM", n_layers, 17)
        self.trajectory_decoder = TrajectoryDecoder(context, "LSTM", n_layers)
        self.integrator = Integrator(d_feat + context, context)
        self.motion_decoder = MotionDecoder(context, "LSTM", n_layers)
        self.trajectory_refiner = TrajectoryRefiner(context, d_embed, "LSTM", 2)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, checkpoint_sha256, **kwargs):
        path = Path(pretrained_model_name_or_path)
        if path.is_dir():
            path = path / "wham_vit_bedlam_w_3dpw.pth.tar"
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
            if digest.hexdigest() != checkpoint_sha256:
                raise ValueError("WHAM checkpoint digest mismatch")
            stream.seek(0)
            # The published archive stores NumPy scalar training statistics.
            with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype,
                                                   type(np.dtype("float64")), type(np.dtype("float32"))]):
                state = torch.load(stream, weights_only=True, map_location="cpu")["model"]
        # Licensed body-model assets are provided separately to the pipeline.
        model = cls(**kwargs)
        model.load_state_dict({k: v for k, v in state.items() if not k.startswith("smpl.")},
                              strict=True)
        model.checkpoint_sha256 = checkpoint_sha256
        return model.eval()
