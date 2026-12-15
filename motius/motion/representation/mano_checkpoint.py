"""MANO geometry from the user's HaMeR or WiLoR checkpoint, no bundled assets."""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch


class CheckpointMano(torch.nn.Module):
    """Release right-hand MANO with the checkpoint's own fingertip and landmark maps."""

    def __init__(self, source, checkpoint_sha256):
        super().__init__()
        source = Path(source)
        sha = hashlib.sha256()
        with source.open("rb") as stream:
            for part in iter(lambda: stream.read(1 << 20), b""):
                sha.update(part)
        if sha.hexdigest() != checkpoint_sha256:
            raise ValueError("MANO source digest mismatch")
        weights = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
        state = weights.get("state_dict", weights)
        for name, shape in {
            "v_template": (778, 3), "shapedirs": (778, 3, 10), "posedirs": (135, 2334),
            "J_regressor": (16, 778), "parents": (16,), "lbs_weights": (778, 16),
            "extra_joints_idxs": (5,), "joint_map": (21,),
        }.items():
            tensor = state["mano." + name]
            if tensor.shape != shape or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid MANO tensor {name}")
            self.register_buffer(name, tensor)
        if not torch.equal(self.joint_map.sort().values, torch.arange(21)):
            raise ValueError("Invalid landmark permutation")

    def forward(self, global_orient, hand_pose, betas, pose2rot=False):
        from smplx.lbs import lbs
        if pose2rot:
            raise ValueError("Supply rotation matrices")
        rotations = torch.cat((global_orient, hand_pose), 1)
        vertices, joints = lbs(betas, rotations, self.v_template, self.shapedirs,
                               self.posedirs, self.J_regressor, self.parents,
                               self.lbs_weights, pose2rot=False)
        tips = vertices.index_select(1, self.extra_joints_idxs)
        joints = torch.cat((joints, tips), 1)[:, self.joint_map]
        return SimpleNamespace(vertices=vertices, joints=joints)
