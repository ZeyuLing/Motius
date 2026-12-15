"""WiLoR two-stage MANO estimation from normalized crops."""
import torch

from motius.pipelines.base_pipeline import BasePipeline
from motius.pipelines.haptic.pipeline import rotation
from motius.registry import PIPELINES


def grids(vertices, camera):
    """Original WiLoR projection, including its scale-dependent focal lengths."""
    result = []
    for height, width in ((64, 48), (32, 24), (16, 12)):
        z = torch.full_like(camera[:, :1], 10000) / (height * camera[:, :1] + 1e-9)
        points = vertices + torch.cat((camera[:, 1:], z), 1)[:, None]
        uv = points[..., :2] / points[..., 2:] * (5000 / height)
        xy = uv / uv.new_tensor((width - 1, height - 1)) * 2 - 1
        result.append(xy)
    return result


def parameters(pose, shape):
    r = rotation(pose)
    return dict(global_orient=r[:, :1], hand_pose=r[:, 1:], betas=shape)


@PIPELINES.register_module()
class WilorPipeline(BasePipeline):
    BUNDLE_CLS = "motius.models.wilor.WilorBundle"

    @torch.inference_mode()
    def infer_monocular_motion_capture(self, images, *, mano):
        """Supply the release-compatible right-hand MANO layer, including its shape basis."""
        if images.ndim != 4 or images.shape[1:3] != (3, 256) or images.shape[3] not in (192, 256):
            raise ValueError("Expected normalized [N,3,256,256 or 192] images")
        if not images.is_floating_point() or not len(images) or not torch.isfinite(images).all():
            raise ValueError("Expected finite RGB hand crops")
        x = images if images.shape[-1] == 192 else images[..., 32:-32]
        pose, shape, cam, features = self.bundle.backbone(x)
        coarse = mano(**parameters(pose, shape), pose2rot=False)
        if coarse.vertices.shape != (len(images), 778, 3):
            raise ValueError("Expected MANO geometry")
        dp, ds, dc = self.bundle.refine_net(features, grids(coarse.vertices, cam))
        params = parameters(pose + dp, shape + ds)
        mesh = mano(**params, pose2rot=False)
        cam = cam + dc
        translation = torch.stack((cam[:, 1], cam[:, 2], torch.full_like(cam[:, 0], 10000) / (256 * cam[:, 0] + 1e-9)), -1)
        return dict(pred_mano_params=params, pred_cam=cam, pred_cam_t=translation,
                    pred_keypoints_3d=mesh.joints, pred_vertices=mesh.vertices)

    __call__ = infer_monocular_motion_capture
