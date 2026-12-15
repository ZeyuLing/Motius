"""Inference-only TRAM ViMo temporal encoders and image regressor."""
import hashlib
from pathlib import Path

import torch
from torch import nn

from motius.models.base_model_bundle import ModelBundle
from motius.models.hamer.bundle import ImageAttention
from motius.models.haptic.bundle import VisionEncoder
from motius.models.onlinehmr.bundle import BodyHead
from motius.registry import MODEL_BUNDLES


class ClipEncoder(nn.Module):
    def __init__(self, channels, hidden, residual):
        super().__init__()
        self.residual = residual
        self.l1 = nn.Linear(channels + 3, hidden)
        self.l2 = nn.Linear(hidden, channels)
        self.pos_embedding = nn.Module()
        self.pos_embedding.register_buffer("pe", torch.zeros(100, 1, hidden))
        block = nn.TransformerEncoderLayer(hidden, 4, 1024, activation="gelu")
        self.trans = nn.TransformerEncoder(block, 6, enable_nested_tensor=False)

    def forward(self, tokens, geometry):
        x = torch.cat((tokens, geometry), -1).transpose(0, 1)
        h = self.l1(x) + self.pos_embedding.pe[:len(x)]
        y = self.l2(self.trans(h)).transpose(0, 1)
        return y + tokens if self.residual else y


@MODEL_BUNDLES.register_module()
class TramBundle(ModelBundle):
    def __init__(self):
        super().__init__()
        self.backbone = VisionEncoder()
        self.st_module = ClipEncoder(1280, 512, True)
        self.motion_module = ClipEncoder(144, 384, False)
        self.smpl_head = BodyHead()
        for block in self.smpl_head.transformer.transformer.layers:
            block[1] = ImageAttention()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, checkpoint_sha256):
        path = Path(pretrained_model_name_or_path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != checkpoint_sha256:
            raise ValueError("TRAM checkpoint digest mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["model"]
        # SMPL buffers are only used by the auxiliary projected joint outputs.
        network = {k: v for k, v in state.items() if k != "initialized" and not k.startswith("smpl.")}
        with torch.device("meta"):
            model = cls()
        model.load_state_dict(network, strict=True, assign=True)
        model.checkpoint_sha256 = checkpoint_sha256
        return model.eval()
