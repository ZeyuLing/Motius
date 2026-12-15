"""One normalized RGB crop at a time, with per-person state owned by the caller."""
import torch
from torch.nn import functional as F

from motius.pipelines.base_pipeline import BasePipeline
from motius.registry import PIPELINES


def compute_rotations(pose):
    a, b = pose.reshape(-1, 2, 3).transpose(1, 2).contiguous().unbind(-1)
    x = F.normalize(a)
    y = F.normalize(b - torch.einsum("bi,bi->b", x, b)[:, None] * x)
    return torch.stack((x, y, torch.cross(x, y, dim=-1)), -1).reshape(-1, 24, 3, 3)


@PIPELINES.register_module()
class OnlineHMRPipeline(BasePipeline):
    BUNDLE_CLS = "motius.models.onlinehmr.OnlineHMRBundle"

    @torch.inference_mode()
    def step(self, images, *, center, side, focal, principal, cache=None):
        """One RGB observation per stream. Supply one [B,2] center and principal, [B] side and focal."""
        if images.ndim != 4 or images.shape[1:] != (3, 256, 256) or not len(images):
            raise ValueError("Expected [B,3,256,256] normalized crops")
        batch = len(images)
        if center.shape != (batch, 2) or principal.shape != center.shape:
            raise ValueError("Expected [B,2] pixel centers")
        if side.shape != (batch,) or focal.shape != side.shape or (side <= 0).any() or (focal <= 0).any():
            raise ValueError("Expected positive side and focal arrays [B]")

        for value in (images, center, side, focal, principal):
            if not value.is_floating_point() or value.device != images.device or not torch.isfinite(value).all():
                raise ValueError("Expected finite floating-point inputs on one device")
        tokens = self.bundle.backbone(images[..., 32:-32]).flatten(2).transpose(1, 2)
        (pose, shape, cam), updated = self.bundle.smpl_decoder(tokens, cache)
        denominator = side * cam[:, 0]
        if (denominator == 0).any():
            raise ValueError("Singular crop camera")
        xy = cam[:, 1:] + 2 * (center - principal) / denominator[:, None]
        translation = torch.cat((xy, (2 * focal / denominator)[:, None]), 1)
        return dict(pred_pose=pose, pred_shape=shape, pred_cam=cam,
                    pred_rotmat=compute_rotations(pose), pred_trans=translation[:, None]), updated

    infer_monocular_motion_capture = step
    __call__ = step
