"""Inference layers for the shared ViT-H and the two-stream temporal MANO decoder."""
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from motius.models.base_model_bundle import ModelBundle
from motius.registry import MODEL_BUNDLES

RELEASE_SHA256 = "c3b1b78b5933549ef099c8ca356d03ac7fc237f3bdc3829c90fce6b4f1293cd7"


class SpatialBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(1280, eps=1e-6)
        self.norm2 = nn.LayerNorm(1280, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(1280, 3840)
        self.attn.proj = nn.Linear(1280, 1280)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(1280, 5120)
        self.mlp.fc2 = nn.Linear(5120, 1280)

    def forward(self, x):
        packed = self.attn.qkv(self.norm1(x))
        q, k, v = packed.unflatten(-1, (3, 16, 80)).permute(2, 0, 3, 1, 4)
        weights = ((q * (80 ** -.5)) @ k.mT).softmax(-1)
        x = x + self.attn.proj((weights @ v).transpose(1, 2).flatten(2))
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class VisionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, 1280, 16, stride=16, padding=2)
        self.pos_embed = nn.Parameter(torch.empty(1, 193, 1280))
        self.blocks = nn.Sequential(*(SpatialBlock() for _ in range(32)))
        self.last_norm = nn.LayerNorm(1280, eps=1e-6)

    def forward(self, x):
        patches = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        tokens = patches + self.pos_embed[:, 1:] + self.pos_embed[:, :1]
        return self.last_norm(self.blocks(tokens)).transpose(1, 2).reshape(-1, 1280, 16, 12).contiguous()


class Attention(nn.Module):
    def __init__(self, cross=False):
        super().__init__()
        self.norm = nn.LayerNorm(1024)
        self.fn = nn.Module()
        if cross:
            self.fn.to_kv = nn.Linear(1280, 1024, bias=False)
            self.fn.to_q = nn.Linear(1024, 512, bias=False)
        else:
            self.fn.to_qkv = nn.Linear(1024, 1536, bias=False)
        self.fn.to_out = nn.Sequential(nn.Linear(512, 1024))

    def forward(self, x, image=None):
        x = self.norm(x)

        def split(t):
            return t.unflatten(-1, (8, 64)).transpose(1, 2)

        if image is None:
            q, k, v = map(split, self.fn.to_qkv(x).chunk(3, -1))
            out = ((q @ k.mT) * .125).softmax(-1) @ v
        else:
            k, v = map(split, self.fn.to_kv(image).chunk(2, -1))
            out = F.scaled_dot_product_attention(split(self.fn.to_q(x)), k, v, scale=.125)
        return self.fn.to_out(out.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(1024)
        self.fn = nn.Module()
        self.fn.net = nn.Sequential(nn.Linear(1024, 1024), nn.GELU(), nn.Identity(), nn.Linear(1024, 1024))

    def forward(self, x):
        return self.fn.net(self.norm(x))


def positions(channels):
    table = nn.Module()
    table.register_buffer("pos_table", torch.empty(1, 30, channels))
    return table


class HandDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        for name, dim, projection in [("hand_pose", 96, "pose"), ("betas", 10, "shape"),
                                      ("cam", 3, "cam"), ("aux", 1, "aux")]:
            self.register_buffer("init_" + name, torch.empty(1, dim))
            self.add_module("dec" + projection, nn.Linear(1024, dim))
        self.transformer = token = nn.Module()
        token.pos_embedding = nn.Parameter(torch.empty(1, 1, 1024))
        token.to_token_embedding = nn.Linear(1, 1024)
        token.pos_enc_f = positions(64)
        token.transformer = blocks = nn.Module()
        blocks.pos_enc_f = positions(1024)
        blocks.layers = nn.ModuleList()
        blocks.cross_view_layers = nn.ModuleList()
        blocks.global_layers = nn.ModuleList()
        for _ in range(6):
            blocks.layers.append(nn.ModuleList([Attention(), Attention(True), FeedForward()]))
            blocks.cross_view_layers.append(nn.ModuleList([Attention()]))
            blocks.global_layers.append(nn.ModuleList([Attention(True)]))

    def forward(self, hands, scenes):
        b, t = scenes.shape[:2]
        local = hands.flatten(2).transpose(1, 2)
        scene = scenes.flatten(0, 1).flatten(2).transpose(1, 2)
        token = self.transformer
        blocks = token.transformer
        query = token.to_token_embedding(hands.new_zeros(b*t, 1, 1)) + token.pos_embedding
        for i, (intra, spatial, ff) in enumerate(blocks.layers):
            query = query + intra(query)
            query = query + spatial(query, local)
            video = query.view(b, t, -1)
            video = video + blocks.cross_view_layers[i][0](video + blocks.pos_enc_f.pos_table[:, :t])
            query = video.reshape(b*t, 1, -1)
            query = query + blocks.global_layers[i][0](query, scene)
            query = query + ff(query)
        x = query[:, 0]
        return (self.decpose(x) + self.init_hand_pose, self.decshape(x) + self.init_betas,
                self.deccam(x) + self.init_cam, self.decaux(x) + self.init_aux)


@MODEL_BUNDLES.register_module()
class HapticBundle(ModelBundle):
    def __init__(self):
        super().__init__()
        self.backbone = VisionEncoder()
        self.mano_head = HandDecoder()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, checkpoint_sha256=RELEASE_SHA256):
        path = Path(pretrained_model_name_or_path)
        if path.is_dir():
            path = path / "haptic_vit_mano.pt"
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for part in iter(lambda: f.read(1 << 20), b""):
                digest.update(part)
        if digest.hexdigest() != checkpoint_sha256:
            raise ValueError("HaPTIC checkpoint digest mismatch")
        state = torch.load(path, mmap=True, map_location="cpu", weights_only=True)["state_dict"]
        with torch.device("meta"):
            model = cls()
        model.load_state_dict(state, strict=True, assign=True)
        model.checkpoint_sha256 = checkpoint_sha256
        return model.eval()
