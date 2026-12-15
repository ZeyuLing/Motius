"""WiLoR inference layers, preserving all feature scales and release tensor names."""
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from motius.models.base_model_bundle import ModelBundle
from motius.models.haptic.bundle import SpatialBlock, VisionEncoder
from motius.registry import MODEL_BUNDLES


class FlashBlock(SpatialBlock):
    def forward(self, x):
        qkv = self.attn.qkv(self.norm1(x)).unflatten(-1, (3, 16, 80))
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        feature = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        x = x + self.attn.proj(feature)
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class TokenEncoder(VisionEncoder):
    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(*(FlashBlock() for _ in range(32)))
        for name, channels in [("pose", 6), ("shape", 10), ("cam", 3)]:
            self.add_module(name + "_emb", nn.Linear(channels, 1280))
            self.add_module("dec" + name, nn.Linear(1280, channels))
        for name, size in (("hand_pose", 96), ("betas", 10), ("cam", 3)):
            self.register_buffer("init_" + name, torch.zeros(1, size))

    def forward(self, images):
        b = len(images)
        pixels = self.patch_embed.proj(images).flatten(2).transpose(1, 2)
        pixels = pixels + self.pos_embed[:, 1:] + self.pos_embed[:, :1]
        pose = self.pose_emb(self.init_hand_pose.view(1, 16, 6))
        shape = self.shape_emb(self.init_betas)[:, None]
        camera = self.cam_emb(self.init_cam)[:, None]
        params = torch.cat((pose, shape, camera), 1).expand(b, -1, -1)
        tokens = self.last_norm(self.blocks(torch.cat((params, pixels), 1)))
        return (self.decpose(tokens[:, :16]).flatten(1) + self.init_hand_pose,
                self.decshape(tokens[:, 16:17]).flatten(1) + self.init_betas,
                self.deccam(tokens[:, 17:18]).flatten(1) + self.init_cam,
                tokens[:, 18:].transpose(1, 2).reshape(b, 1280, 16, 12))


def upsample(widths):
    layers = []
    for a, b in zip(widths, widths[1:]):
        layers.extend([nn.ConvTranspose2d(a, b, 4, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(b), nn.ReLU(inplace=True)])
    return nn.Sequential(*layers)


class Refinement(nn.Module):
    def __init__(self):
        super().__init__()
        self.deconv = nn.Module()
        self.deconv.first_conv = nn.Sequential(nn.Conv2d(1280, 640, 1))
        self.deconv.deconv = nn.ModuleList([upsample([640, 320]), upsample([640, 320, 160])])
        self.dec_pose = nn.Linear(1120, 96)
        self.dec_shape = nn.Linear(1120, 10)
        self.dec_cam = nn.Linear(1120, 3)

    def forward(self, image, grids):
        low = self.deconv.first_conv(image)
        maps = [self.deconv.deconv[1](low), self.deconv.deconv[0](low), low]
        features = []
        for plane, grid in zip(maps, grids):
            samples = F.grid_sample(plane, grid[:, :, None], align_corners=True)
            features.append(samples[..., 0].transpose(1, 2).contiguous().max(1).values)
        x = torch.cat(features, -1)
        return self.dec_pose(x), self.dec_shape(x), self.dec_cam(x)


@MODEL_BUNDLES.register_module()
class WilorBundle(ModelBundle):
    def __init__(self):
        super().__init__()
        self.backbone = TokenEncoder()
        self.refine_net = Refinement()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, checkpoint_sha256):
        source = Path(pretrained_model_name_or_path)
        digest = hashlib.sha256()
        with source.open("rb") as f:
            for part in iter(lambda: f.read(1 << 20), b""):
                digest.update(part)
        if digest.hexdigest() != checkpoint_sha256:
            raise ValueError("WiLoR checkpoint digest mismatch")
        data = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        state = data.get("state_dict", data)
        weights = {k: v for k, v in state.items() if k.startswith(("backbone.", "refine_net."))}
        with torch.device("meta"):
            net = cls()
        net.load_state_dict(weights, strict=True, assign=True)
        net.checkpoint_sha256 = checkpoint_sha256
        return net.eval()
