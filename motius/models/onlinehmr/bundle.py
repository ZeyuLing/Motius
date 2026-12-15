"""OnlineHMR causal regression with an explicit two-frame cross-attention cache."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from motius.models.base_model_bundle import ModelBundle
from motius.models.hamer.bundle import ImageAttention
from motius.models.haptic.bundle import Attention, FeedForward, VisionEncoder
from motius.registry import MODEL_BUNDLES


def attend(query, key, value):
    def heads(x):
        return x.unflatten(-1, (4, 128)).transpose(1, 2)
    scores = (heads(query) @ heads(key).mT) / (128 ** .5)
    return (scores.softmax(-1) @ heads(value)).transpose(1, 2).flatten(2)


class PatchMemory(nn.Module):
    def __init__(self):
        super().__init__()
        for kind in ("self", "cross"):
            for projection in "qkv":
                setattr(self, f"{projection}_proj_{kind}", nn.Linear(512, 512))
        self.ffn = nn.Sequential(nn.Linear(512, 2048), nn.ReLU(), nn.Linear(2048, 512))
        self.ln1 = nn.LayerNorm(512)
        self.ln2 = nn.LayerNorm(512)
        self.ln3 = nn.LayerNorm(512)

    def forward(self, tokens, source, history):
        context = attend(self.q_proj_self(tokens), self.k_proj_self(tokens), self.v_proj_self(tokens))
        x = self.ln1(tokens + context)
        current = self.k_proj_cross(source), self.v_proj_cross(source)
        # After the first frame the current frame is appended only after attention.
        key, value = current if history is None else history
        x = self.ln2(x + attend(self.q_proj_cross(x), key, value))

        if history is not None:
            current = tuple(torch.cat((prev[:, -192:], new), 1)
                            for prev, new in zip(history, current))
        return self.ln3(x + self.ffn(x)), current


class BodyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = decoder = nn.Module()
        decoder.pos_embedding = nn.Parameter(torch.zeros(1, 1, 1024))
        decoder.to_token_embedding = nn.Linear(1, 1024)
        decoder.transformer = nn.Module()
        decoder.transformer.layers = nn.ModuleList()
        for _ in range(6):
            cross = ImageAttention()
            cross.fn.to_kv = nn.Linear(512, 1024, bias=False)
            decoder.transformer.layers.append(nn.ModuleList((Attention(), cross, FeedForward())))
        for name, size, projection in (("body_pose", 144, "pose"), ("betas", 10, "shape"),
                                       ("cam", 3, "cam")):
            self.register_buffer("init_" + name, torch.zeros(1, size))
            setattr(self, "dec" + projection, nn.Linear(1024, size))

    def forward(self, memory):
        dec = self.transformer
        seed = memory.new_zeros(len(memory), 1, 1)
        x = dec.to_token_embedding(seed) + dec.pos_embedding
        for self_attn, cross, mlp in dec.transformer.layers:
            x = x + self_attn(x)
            x = x + cross(x, memory)
            x = x + mlp(x)
        x = x[:, 0]
        return (self.decpose(x) + self.init_body_pose, self.decshape(x) + self.init_betas,
                self.deccam(x) + self.init_cam)


class BodyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_proj = nn.Linear(1280, 512)
        self.stack = nn.Module()
        self.stack.layers = nn.ModuleList(PatchMemory() for _ in range(4))
        self.smpl_head = BodyHead()

    def forward(self, features, cache=None):
        if features.ndim != 3 or features.shape[1:] != (192, 1280):
            raise ValueError("Expected [batch,192,1280] image tokens")
        if cache is not None:
            if len(cache) != len(self.stack.layers):
                raise ValueError("Expected four cache entries")
            for pair in cache:
                if (len(pair) != 2 or pair[0].shape != pair[1].shape
                        or any(t.shape not in ((len(features), 192, 512), (len(features), 384, 512))
                               or t.device != features.device or t.dtype != features.dtype for t in pair)):
                    raise ValueError("Invalid or incompatible cache")
        hidden = source = self.input_proj(features)
        new_cache = []
        for i, block in enumerate(self.stack.layers):
            hidden, saved = block(hidden, source, None if cache is None else cache[i])
            new_cache.append(saved)
        return self.smpl_head(hidden), tuple(new_cache)


@MODEL_BUNDLES.register_module()
class OnlineHMRBundle(ModelBundle):
    def __init__(self):
        super().__init__()
        self.backbone = VisionEncoder()
        self.smpl_decoder = BodyDecoder()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, checkpoint_sha256):
        path = Path(pretrained_model_name_or_path)
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != checkpoint_sha256:
            raise ValueError("OnlineHMR checkpoint digest mismatch")
        with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype,
                                               type(np.dtype("float64")), type(np.dtype("float32"))]):
            archive = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        # The release carries an SMPL layer, training state and two positional
        # encoders which are never called by its single-frame inference method.
        prefixes = ("backbone.", "smpl_decoder.input_proj.", "smpl_decoder.stack.",
                    "smpl_decoder.smpl_head.")
        weights = {k: v for k, v in archive["model"].items() if k.startswith(prefixes)}
        with torch.device("meta"):
            bundle = cls()
        bundle.load_state_dict(weights, strict=True, assign=True)
        bundle.checkpoint_sha256 = checkpoint_sha256
        return bundle.eval()
