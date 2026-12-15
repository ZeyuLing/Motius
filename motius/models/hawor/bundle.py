"""HaWoR image-track regressor with separate patch and pose temporal transformers."""
import hashlib
from pathlib import Path

import torch
from torch import nn

from motius.models.base_model_bundle import ModelBundle
from motius.models.hamer.bundle import ImageHead
from motius.models.haptic.bundle import VisionEncoder
from motius.registry import MODEL_BUNDLES


class TemporalBlock(nn.Module):
    def __init__(self, channels, width, residual):
        super().__init__()
        self.residual = residual
        self.l1 = nn.Linear(channels + 3, width)
        self.l2 = nn.Linear(width, channels)
        self.pos_embedding = nn.Module()
        self.pos_embedding.register_buffer('pe', torch.zeros(100, 1, width))
        layer = nn.TransformerEncoderLayer(width, 4, 1024, activation='gelu')
        self.trans = nn.TransformerEncoder(layer, 6, enable_nested_tensor=False)

    def forward(self, x):
        seq = x.transpose(0, 1)
        hidden = self.l1(seq) + self.pos_embedding.pe[:len(seq)]
        output = self.l2(self.trans(hidden))
        if self.residual:
            output = output + seq[..., :self.l2.out_features]
        return output.transpose(0, 1)


@MODEL_BUNDLES.register_module()
class HaworBundle(ModelBundle):
    def __init__(self):
        super().__init__()
        self.backbone = VisionEncoder()
        self.mano_head = ImageHead(6)
        self.st_module = TemporalBlock(1280, 512, True)
        self.motion_module = TemporalBlock(96, 384, False)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, checkpoint_sha256):
        """Read the tensor-only inference export, after verifying the exact artifact."""
        path = Path(pretrained_model_name_or_path)
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1 << 20), b''):
                digest.update(block)
        if digest.hexdigest() != checkpoint_sha256:
            raise ValueError('HaWoR checkpoint digest mismatch')
        state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        with torch.device('meta'):
            bundle = cls()
        bundle.load_state_dict(state, strict=True, assign=True)
        bundle.checkpoint_sha256 = checkpoint_sha256
        return bundle.eval()
