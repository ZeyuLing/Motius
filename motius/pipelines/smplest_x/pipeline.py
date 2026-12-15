"""Monocular whole-body reconstruction from SMPLest-X RGB crops."""
import math

import torch
from torch.nn import functional as F

from motius.pipelines.base_pipeline import BasePipeline
from motius.registry import PIPELINES


def rotations(x):
    # SMPLest-X interleaves the two columns of each 6D rotation.
    a, b = x.reshape(len(x), -1, 3, 2).unbind(-1)
    first = F.normalize(a, dim=-1)
    second = F.normalize(b - (first * b).sum(-1, keepdim=True) * first, dim=-1)
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), -1)


@PIPELINES.register_module()
class SMPLestXPipeline(BasePipeline):
    BUNDLE_CLS = "motius.models.smplest_x.SMPLestXBundle"

    @torch.inference_mode()
    def regress(self, images):
        if images.ndim != 4 or images.shape[1:] != (3, 512, 384) or not len(images):
            raise ValueError("Expected nonempty B×3×512×384 RGB crops")
        if (not images.is_floating_point() or not images.isfinite().all()
                or images.min() < 0 or images.max() > 1):
            raise ValueError("Expected finite RGB values in [0, 1]")
        resized = F.interpolate(images, size=(256, 192), mode="nearest")
        return self.bundle.decoder(self.bundle.encoder(resized))

    @torch.inference_mode()
    def infer_monocular_motion_capture(self, images):
        params = self.regress(images)
        cam = params["body_cam"]
        depth = cam[:, 2:].sigmoid() * (5000 * 2.5 / math.sqrt(256 * 192))
        return dict(global_orient=rotations(params["body_root_pose"]),
                    body_pose=rotations(params["body_pose"]),
                    left_hand_pose=rotations(params["lhand_pose"]),
                    right_hand_pose=rotations(params["rhand_pose"]),
                    jaw_pose=rotations(params["face_jaw_pose"]),
                    expression=params["face_expression"], betas=params["body_betas"],
                    transl=torch.cat((cam[:, :2], depth), 1))

    __call__ = infer_monocular_motion_capture
