"""Predict canonical right-hand MANO geometry from isolated, normalized hand crops."""
import torch

from motius.pipelines.base_pipeline import BasePipeline
from motius.pipelines.haptic.pipeline import rotation
from motius.registry import PIPELINES


@PIPELINES.register_module()
class HamerPipeline(BasePipeline):
    BUNDLE_CLS = "motius.models.hamer.HamerBundle"

    @torch.inference_mode()
    def infer_monocular_motion_capture(self, images, *, mano=None):
        """Input [N,3,256,256 or 192], output in canonical right-hand crop coordinates."""
        if images.ndim != 4 or images.shape[1:3] != (3, 256) or images.shape[3] not in (192, 256):
            raise ValueError("Expected normalized [N,3,256,256 or 192] images")
        if not images.is_floating_point() or not len(images) or not torch.isfinite(images).all():
            raise ValueError("Expected finite RGB hand crops")
        x = images if images.shape[-1] == 192 else images[..., 32:-32]
        features = self.bundle.backbone(x)
        pose, shape, camera = self.bundle.mano_head(features)
        matrices = rotation(pose)
        params = dict(global_orient=matrices[:, :1], hand_pose=matrices[:, 1:], betas=shape)
        t = torch.stack((camera[:, 1], camera[:, 2], 10000 / (256 * camera[:, 0] + 1e-9)), -1)
        result = dict(pred_mano_params=params, pred_cam=camera, pred_cam_t=t)
        if mano is not None:
            mesh = mano(**{k: v.float() for k, v in params.items()}, pose2rot=False)
            result.update(pred_keypoints_3d=mesh.joints, pred_vertices=mesh.vertices)
        return result

    __call__ = infer_monocular_motion_capture
