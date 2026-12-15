"""TRAM camera-space SMPL estimation over overlapping 16-frame windows."""
import torch

from motius.pipelines.base_pipeline import BasePipeline
from motius.pipelines.onlinehmr.pipeline import compute_rotations
from motius.registry import PIPELINES


@PIPELINES.register_module()
class TramPipeline(BasePipeline):
    BUNDLE_CLS = "motius.models.tram.TramBundle"

    @torch.inference_mode()
    def estimate_window(self, features, *, center, side, focal, principal):
        if features.shape != (16, 1280, 16, 12):
            raise ValueError("One continuous 16-frame ViT feature window is required")
        if center.shape != (16, 2) or principal.shape != center.shape:
            raise ValueError("Expected pixel centers with shape (16, 2)")
        if side.shape != (16,) or focal.shape != (16,) or (focal <= 0).any() or (side <= 0).any():
            raise ValueError("Crop size and focal length must be positive vectors")
        for value in (features, center, side, focal, principal):
            if not value.is_floating_point() or value.device != features.device or not torch.isfinite(value).all():
                raise ValueError("Expected finite floating-point inputs on one device")

        delta = center - principal
        size_feature = (side - .24 * focal) / (.06 * focal)
        box = torch.cat((delta / focal[:, None] * 2.8, size_feature[:, None]), 1)
        tokens = features.flatten(2).permute(2, 0, 1)
        memory = self.bundle.st_module(tokens, box.expand(192, 16, 3))
        pose, shape, cam = self.bundle.smpl_head(memory.transpose(0, 1))
        pose = self.bundle.motion_module(pose[None], box[None])[0]
        denominator = side * cam[:, 0]
        if (denominator == 0).any():
            raise ValueError("Singular crop camera")
        translation = torch.cat((cam[:, 1:] + 2 * delta / denominator[:, None],
                                 (2 * focal / denominator)[:, None]), 1)
        return dict(pred_pose=pose, pred_shape=shape, pred_cam=cam,
                    pred_rotmat=compute_rotations(pose), trans_full=translation[:, None])

    @torch.inference_mode()
    def infer_monocular_motion_capture(self, images, *, center, side, focal, principal):
        if images.ndim != 4 or images.shape[1:] != (3, 256, 256) or len(images) < 16:
            raise ValueError("Expected at least 16 normalized 256×256 frames from one track")
        geometry = dict(center=center, side=side, focal=focal, principal=principal)
        if any(len(x) != len(images) for x in geometry.values()):
            raise ValueError("Track length and camera metadata must agree")
        chunks = {}
        buffer = images.new_empty((0, 1280, 16, 12))
        last = len(images) - 16
        for i in range(last + 1):
            if len(buffer) < 16:
                start = i + len(buffer)
                extra = self.bundle.backbone(images[start:start + 16, :, :, 32:-32])
                buffer = torch.cat((buffer, extra))
            result = self.estimate_window(buffer[:16], **{k: v[i:i + 16] for k, v in geometry.items()})
            keep = slice(0 if i == 0 else 8, 16 if i == last else 9)
            for key, value in result.items():
                chunks.setdefault(key, []).append(value[keep].clone())
            buffer = buffer[1:]
        return {k: torch.cat(v) for k, v in chunks.items()}

    __call__ = infer_monocular_motion_capture
