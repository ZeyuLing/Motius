"""SMPLest-X-H, image to body, two MANO-compatible hands, and face parameters."""
import hashlib
from pathlib import Path

import torch
from torch import nn

from motius.models.base_model_bundle import ModelBundle
from motius.models.haptic.bundle import VisionEncoder
from motius.registry import MODEL_BUNDLES


class TaskEncoder(VisionEncoder):
    def __init__(self):
        super().__init__()
        self.task_tokens = nn.Parameter(torch.zeros(1, 80, 1280))

    def forward(self, images):
        patches = self.patch_embed.proj(images).flatten(2).transpose(1, 2)
        patches = patches + self.pos_embed[:, 1:] + self.pos_embed[:, :1]
        features = torch.cat((self.task_tokens.expand(len(images), -1, -1), patches), 1)
        return self.last_norm(self.blocks(features))


class TokenAttention(nn.Module):
    def __init__(self, cross):
        super().__init__()
        self.norm = nn.LayerNorm(1280)
        self.fn = nn.Module()
        if cross:
            self.fn.to_q = nn.Linear(1280, 512, bias=False)
            self.fn.to_kv = nn.Linear(1280, 1024, bias=False)
        else:
            self.fn.to_qkv = nn.Linear(1280, 1536, bias=False)
        self.fn.to_out = nn.Sequential(nn.Linear(512, 1280))

    def forward(self, x, patches=None):
        normalized = self.norm(x)
        if patches is None:
            q, k, v = self.fn.to_qkv(normalized).chunk(3, -1)
        else:
            q = self.fn.to_q(normalized)
            k, v = self.fn.to_kv(patches).chunk(2, -1)
        q, k, v = (a.unflatten(-1, (8, 64)).transpose(1, 2) for a in (q, k, v))
        scores = ((q @ k.mT) * .125).softmax(-1)
        return self.fn.to_out((scores @ v).transpose(1, 2).flatten(2))


class ParameterDecoder(nn.Module):
    # Consecutive readouts in the learned task prefix, (tokens, output dimension).
    HEADS = {
        "body_root_pose": (1, 6), "body_pose": (21, 126), "body_shape": (10, 10),
        "body_cam": (1, 3), "hand_root_pose": (2, 12), "hand_pose": (30, 180),
        "hand_cam": (2, 6), "face_root_pose": (1, 6), "face_expression": (10, 10),
        "face_jaw_pose": (1, 6), "face_cam": (1, 3),
    }

    def __init__(self):
        super().__init__()
        self.transformer = decoder = nn.Module()
        decoder.pos_embedding = nn.Parameter(torch.zeros(1, 1, 1280))
        # Present in the checkpoint, unused by the published forward.
        decoder.to_token_embedding = nn.Linear(80, 1280)
        decoder.transformer = nn.Module()
        decoder.transformer.layers = nn.ModuleList()
        for _ in range(6):
            ff = nn.Module()
            ff.norm = nn.LayerNorm(1280)
            ff.fn = nn.Module()
            ff.fn.net = nn.Sequential(nn.Linear(1280, 1280), nn.GELU(), nn.Identity(), nn.Linear(1280, 1280))
            decoder.transformer.layers.append(nn.ModuleList([TokenAttention(False), TokenAttention(True), ff]))
        self.token_conv = nn.Linear(1280, 512)
        for key, (count, width) in self.HEADS.items():
            setattr(self, "dec_" + key, nn.Linear(count * 512, width))

    def forward(self, tokens):
        patches = tokens[:, 80:]
        y = tokens + self.transformer.pos_embedding
        for self_attn, cross, ff in self.transformer.transformer.layers:
            y = y + self_attn(y)
            y = y + cross(y, patches)
            y = y + ff.fn.net(ff.norm(y))
        hidden = self.token_conv(y)[:, :80]
        outputs = {}
        start = 0
        for key, (count, _) in self.HEADS.items():
            values = getattr(self, "dec_" + key)(hidden[:, start:start + count].flatten(1))
            if key.startswith("hand_"):
                outputs["l" + key], outputs["r" + key] = values.chunk(2, -1)
            else:
                outputs["body_betas" if key == "body_shape" else key] = values
            start += count
        return outputs


@MODEL_BUNDLES.register_module()
class SMPLestXBundle(ModelBundle):
    def __init__(self):
        super().__init__()
        self.encoder = TaskEncoder()
        self.decoder = ParameterDecoder()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, checkpoint_sha256):
        path = Path(pretrained_model_name_or_path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != checkpoint_sha256:
            raise ValueError("SMPLest-X checkpoint digest mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["network"]
        weights = {k.removeprefix("module.").replace("backbone.", "encoder."): v for k, v in state.items()}
        weights = {k: v for k, v in weights.items() if k.startswith(("encoder.", "decoder."))}
        with torch.device("meta"):
            model = cls()
        model.load_state_dict(weights, strict=True, assign=True)
        model.checkpoint_sha256 = checkpoint_sha256
        return model.eval()
