"""Offline HaPTIC, one crop and one scene view for each video frame."""
import torch
from torch.nn import functional as F

from motius.pipelines.base_pipeline import BasePipeline
from motius.registry import PIPELINES


def rotation(pose):
    x, y = pose.reshape(-1, 2, 3).transpose(1, 2).contiguous().unbind(-1)
    a = F.normalize(x)
    b = F.normalize(y - torch.einsum("bi,bi->b", a, y)[:, None] * a)
    return torch.stack((a, b, torch.cross(a, b, dim=-1)), -1).view(-1, 16, 3, 3)


@PIPELINES.register_module()
class HapticPipeline(BasePipeline):
    BUNDLE_CLS = "motius.models.haptic.HapticBundle"

    @torch.inference_mode()
    def encode(self, images):
        """Normalized RGB crops from the released preprocessing, [N,3,256,256 or 192]."""
        if images.ndim != 4 or images.shape[1:3] != (3, 256) or images.shape[3] not in (192, 256):
            raise ValueError("Expected normalized RGB images with shape [N,3,256,256 or 192]")
        if not images.is_floating_point() or not len(images) or not torch.isfinite(images).all():
            raise ValueError("Expected a finite nonempty floating point batch")
        return self.bundle.backbone(images if images.shape[3] == 192 else images[..., 32:-32])

    @torch.inference_mode()
    def decode(self, hand_features, scene_features, *, mano=None):
        if scene_features.ndim != 5:
            raise ValueError("Scene features must have [B,T,C,H,W] shape")
        b, t = scene_features.shape[:2]
        if (b < 1 or not 1 <= t <= 30 or scene_features.shape[2:] != (1280, 16, 12)
                or hand_features.shape != (b*t, 1280, 16, 12)):
            raise ValueError("Invalid HaPTIC features or positional range")
        pose, shape, cam, depth = self.bundle.mano_head(hand_features, scene_features)
        matrices = rotation(pose)
        params = dict(global_orient=matrices[:, :1], hand_pose=matrices[:, 1:], betas=shape)
        camera = torch.stack((cam[:, 1], cam[:, 2], 10000 / (256 * cam[:, 0] + 1e-9)), -1)
        data = dict(pred_mano_params=params, pred_cam=cam, pred_depth=depth, pred_cam_t=camera,
                    full_cam_t=torch.cat((cam[:, :2], depth), -1))
        if mano is not None:
            mesh = mano(**{k: v.float() for k, v in params.items()}, pose2rot=False)
            data.update(pred_keypoints_3d=mesh.joints, pred_vertices=mesh.vertices)
        return data

    @torch.inference_mode()
    def infer_monocular_motion_capture(self, hand_crops, scene_crops, *, mano=None):
        """Both [B,T,3,256,W]. Keep the canonical right-hand crop convention here."""
        if hand_crops.ndim != 5 or hand_crops.shape != scene_crops.shape:
            raise ValueError("Expected paired [B,T,C,H,W] crops")
        b, t = hand_crops.shape[:2]
        if not 1 <= t <= 30:
            raise ValueError("HaPTIC supports 1 to 30 frames")
        hands = self.encode(hand_crops.flatten(0, 1))
        scenes = self.encode(scene_crops.flatten(0, 1)).view(b, t, 1280, 16, 12)
        return self.decode(hands, scenes, mano=mano)

    __call__ = infer_monocular_motion_capture
