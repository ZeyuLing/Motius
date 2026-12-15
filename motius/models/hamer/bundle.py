"""HaMeR ViT-H inference with a single-image MANO decoder."""
import hashlib
from pathlib import Path

import torch
from torch import nn

from motius.models.base_model_bundle import ModelBundle
from motius.models.haptic.bundle import Attention, FeedForward, VisionEncoder
from motius.registry import MODEL_BUNDLES


class ImageAttention(Attention):
    def __init__(self):
        super().__init__(cross=True)

    def forward(self, x, image):
        def partition(y):
            return y.unflatten(-1, (8, 64)).transpose(1, 2)
        q = partition(self.fn.to_q(self.norm(x)))
        k, v = map(partition, self.fn.to_kv(image).chunk(2, -1))
        weights = ((q @ k.mT) * .125).softmax(-1)
        return self.fn.to_out((weights @ v).transpose(1, 2).flatten(2))


class ImageHead(nn.Module):
    def __init__(self, depth=6):
        super().__init__()
        self.transformer = decoder = nn.Module()
        decoder.to_token_embedding = nn.Linear(1, 1024)
        decoder.pos_embedding = nn.Parameter(torch.zeros(1, 1, 1024))
        decoder.transformer = nn.Module()
        decoder.transformer.layers = nn.ModuleList([
            nn.ModuleList([Attention(), ImageAttention(), FeedForward()]) for _ in range(depth)
        ])
        for name, dim, projection in [("hand_pose", 96, "pose"), ("betas", 10, "shape"), ("cam", 3, "cam")]:
            self.register_buffer("init_" + name, torch.zeros(1, dim))
            self.add_module("dec" + projection, nn.Linear(1024, dim))

    def forward(self, features):
        decoder = self.transformer
        image = features.flatten(2).transpose(1, 2)
        token = features.new_zeros(len(image), 1, 1)
        x = decoder.to_token_embedding(token) + decoder.pos_embedding
        for self_attention, cross, ff in decoder.transformer.layers:
            x = x + self_attention(x)
            x = x + cross(x, image)
            x = x + ff(x)
        x = x[:, 0]
        return (self.decpose(x) + self.init_hand_pose,
                self.decshape(x) + self.init_betas,
                self.deccam(x) + self.init_cam)


@MODEL_BUNDLES.register_module()
class HamerBundle(ModelBundle):
    def __init__(self, depth=6):
        super().__init__()
        self.backbone = VisionEncoder()
        self.mano_head = ImageHead(depth)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, checkpoint_sha256):
        """Load a tensor-only export or the tensor dictionary in a compatible archive."""
        source = Path(pretrained_model_name_or_path)
        digest = hashlib.sha256()
        with source.open("rb") as f:
            for part in iter(lambda: f.read(1 << 20), b""):
                digest.update(part)
        if digest.hexdigest() != checkpoint_sha256:
            raise ValueError("HaMeR checkpoint digest mismatch")
        data = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        state = data.get("state_dict", data)
        weights = {k: v for k, v in state.items() if k.startswith(("backbone.", "mano_head."))}
        with torch.device("meta"):
            net = cls()
        net.load_state_dict(weights, strict=True, assign=True)
        net.checkpoint_sha256 = checkpoint_sha256
        return net.eval()
