"""Prepared-feature WHAM inference. Geometry stays outside the neural bundle."""
import math

import torch
from torch.nn import functional as F

from motius.pipelines.base_pipeline import BasePipeline
from motius.registry import PIPELINES


def rotation(rows):
    a, b = rows.chunk(2, dim=-1)
    a = F.normalize(a, dim=-1)
    b = F.normalize(b - (a * b).sum(-1, keepdims=True) * a, dim=-1)
    return torch.stack((a, b, torch.cross(a, b, dim=-1)), dim=-2)


def rollout(roots, velocity):
    R = rotation(roots)
    return R[:, 1:], (R[:, :-1] @ velocity[..., None]).squeeze(-1).cumsum(1)


def forward_step(model, x, inits, features, mask, init_root, cam_angvel):
    if mask.dtype != torch.bool or mask.shape != x.shape[:2] + (17,):
        raise ValueError("Expected a boolean keypoint mask [B,T,17]")
    xy = x[..., :34].reshape(*mask.shape, 2)
    xy = torch.where(mask[..., None], model.mask_embedding, xy)
    inputs = torch.cat((xy.flatten(2), x[..., 34:]), -1)
    _, context = model.motion_encoder(inputs, inits[0])
    roots, velocity = model.trajectory_decoder(context, init_root, cam_angvel)
    fused = context if features is None else model.integrator(context, features)
    pose, shape, cam, contact = model.motion_decoder(fused, inits[1])
    return dict(pose=pose, betas=shape, cam=cam, contact=contact,
                poses_root_r6d=roots, vel_root=velocity, context=context)


def refine(model, pred, smpl, body, world, feet):
    # The reference uses the current rotation for foot correction and the
    # previous rotation for integrating local velocities.
    roots, velocity, contact = pred["poses_root_r6d"], pred["vel_root"], pred["contact"]
    b, t = velocity.shape[:2]
    mesh = smpl.get_output(body_pose=body.body_pose, global_orient=world.reshape(-1, 1, 3, 3),
                           betas=body.betas, pose2rot=False)
    local_feet = mesh.feet.reshape(b, t, 4, 3)
    speed = (world @ velocity[..., None]).squeeze(-1)
    foot_delta = local_feet[:, 1:] - local_feet[:, :-1] + speed[:, 1:, None]
    fixed = torch.cat((torch.zeros_like(local_feet[:, :1]), foot_delta), 1)
    fixed = fixed * (contact > 0.5)[..., None].float()
    correction = fixed.sum(2) / ((fixed != 0).sum(2) + 1e-4)
    updated = (world.mT @ (speed - correction)[..., None]).squeeze(-1)
    v = torch.cat((torch.zeros_like(feet[:, :1]), feet[:, 1:] - feet[:, :-1]), 1) * 30
    features = torch.cat((pred["context"], (v * contact[..., None]).flatten(2)), -1)
    dr, dv = model.trajectory_refiner(features, roots[:, 1:], updated)
    return torch.cat((roots[:, :1], roots[:, 1:] + dr), 1), updated + dv


def average_flipped(pred, mirror):
    """Fuse paired SMPL pose, shape and contacts before trajectory refinement."""
    if mirror['pose'].shape != pred['pose'].shape:
        raise ValueError("Original and mirrored tracks must align")
    order = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15,
             17, 16, 19, 18, 21, 20, 23, 22]
    normal = rotation(pred['pose'].reshape(-1, 24, 6))
    reflected = rotation(mirror['pose'].reshape(-1, 24, 6))[:, order]
    signs = normal.new_tensor([-1, 1, 1])
    paired = reflected * signs * signs[:, None]
    u, _, v = torch.svd((normal + paired) * .5)
    blended = u @ v.mT
    # For antipodal inputs, the nearest orthogonal matrix may be a reflection.
    # Reconstructing from its first two rows restores a proper rotation.
    return dict(pose=blended[..., :2, :].reshape_as(pred['pose']),
                betas=(pred['betas'] + mirror['betas']) * .5,
                contact=(pred['contact'] + mirror['contact'][..., [2, 3, 0, 1]]) * .5)


@PIPELINES.register_module()
class WHAMPipeline(BasePipeline):
    """Run WHAM on one or more synchronized source-format feature tracks."""

    BUNDLE_CLS = "motius.models.wham.WHAMBundle"

    @torch.inference_mode()
    def infer_features(self, x, inits, img_features, *, mask, init_root, cam_angvel, smpl,
                       return_y_up=True, refine_traj=True, flipped=None, **geometry):
        pred = forward_step(self.bundle, x, inits, img_features, mask, init_root, cam_angvel)
        if flipped is not None:
            mirrored = forward_step(self.bundle, flipped["x"], flipped["inits"], flipped["img_features"],
                                    flipped["mask"], flipped["init_root"], flipped["cam_angvel"])
            pred.update(average_flipped(pred, mirrored))
        body = smpl(pred["pose"], pred["betas"], cam=pred["cam"],
                    return_full_pose=True, **geometry)
        roots, velocity = pred["poses_root_r6d"], pred["vel_root"]
        world, trans = rollout(roots, velocity)
        rotation_cam = rotation(pred["pose"][..., :6]) @ world.mT
        cam_center = body.full_cam.reshape_as(pred["cam"])
        pelvis = (rotation_cam.mT @ cam_center[..., None]).squeeze(-1)
        offset = (rotation_cam @ (pelvis - trans)[..., None]).squeeze(-1)
        camera_feet = body.feet.reshape(*x.shape[:2], 4, 3) + cam_center[:, :, None]
        feet = (rotation_cam.mT @ (camera_feet - offset[:, :, None]).mT).mT
        if refine_traj:
            roots, velocity = refine(self.bundle, pred, smpl, body, world, feet)
            pred.update(poses_root_r6d_refined=roots, vel_root_refined=velocity)
            world, trans = rollout(roots, velocity)
        if return_y_up:
            angle = torch.tensor(math.pi)
            c, s = angle.cos().item(), angle.sin().item()
            up = world.new_tensor([[1, 0, 0], [0, c, s], [0, -s, c]])
            world = up @ world
            trans = (up @ trans[..., None]).squeeze(-1)
        pred.pop("context")
        pred.update(feet=feet, poses_root_world=world, trans_world=trans,
                    pose_root=pred["poses_root_r6d"], poses_body=body.body_pose,
                    poses_root_cam=body.global_orient, verts_cam=body.vertices,
                    trans_cam=body.full_cam)
        return pred

    infer_monocular_motion_capture = infer_features
    __call__ = infer_features
