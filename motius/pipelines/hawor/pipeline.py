"""Windowed HaWoR regression from normalized RGB tracks and calibrated crop boxes."""
import torch

from motius.pipelines.base_pipeline import BasePipeline
from motius.pipelines.haptic.pipeline import rotation
from motius.registry import PIPELINES


def box_condition(center, side, focal, principal):
    offset = (center - principal) / focal[:, None] * 2.8
    depth = (side - .24 * focal) / (.06 * focal)
    return torch.cat((offset, depth[:, None]), -1)


@PIPELINES.register_module()
class HaworPipeline(BasePipeline):
    BUNDLE_CLS = 'motius.models.hawor.HaworBundle'

    def _window(self, crops, boxes):
        net = self.bundle
        image = net.backbone(crops)
        grid = boxes[:, :, None, None].expand(-1, -1, 16, 12)
        features = torch.cat((image, grid), 1).flatten(2).permute(2, 0, 1)
        tokens = net.st_module(features)
        refined = tokens.permute(1, 2, 0).reshape(16, 1280, 16, 12)
        pose, shape, camera = net.mano_head(refined)
        motion = net.motion_module(torch.cat((pose, boxes), 1)[None])[0]
        return motion, shape, camera

    @torch.inference_mode()
    def infer_monocular_motion_capture(self, images, *, center, side, focal, principal,
                                       mirror_camera=False):
        """One track in crop order. Pixel metadata is in the frame used for cropping."""
        if images.ndim != 4 or images.shape[1:] != (3, 256, 256) or not len(images):
            raise ValueError('Expected nonempty normalized [T,3,256,256] track')
        count = len(images)
        tensors = (images, center, side, focal, principal)
        if any(t.shape != shape for t, shape in zip(tensors[1:], (
                (count, 2), (count,), (count,), (count, 2)))):
            raise ValueError('Invalid per-frame metadata dimensions')
        if not all(t.device == images.device and t.is_floating_point()
                   and torch.isfinite(t).all() for t in tensors):
            raise ValueError('Expected finite floating-point track tensors on the same device')
        if (side <= 0).any() or (focal <= 0).any():
            raise ValueError('Side length and focal length must be positive')
        boxes = box_condition(center, side, focal, principal)
        chunks = []
        for start in range(0, count, 16):
            idx = torch.arange(start, start + 16, device=images.device).clamp_max(count - 1)
            chunks.append(self._window(images[idx, :, :, 32:-32], boxes[idx]))
        pose, shape, camera = (torch.cat(field)[:count] for field in zip(*chunks))
        if mirror_camera:
            camera[:, 1].neg_()
        return dict(pred_pose=pose, pred_shape=shape, pred_cam=camera,
                    pred_rotmat=rotation(pose))

    __call__ = infer_monocular_motion_capture
