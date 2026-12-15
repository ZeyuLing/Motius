"""FAH-S learned initialization for the MANO surface fit."""
import hashlib
from pathlib import Path

import torch
from torch import nn

FITTER_SHA256 = "fedc741cc997fd9fa9ebc4b985e5811f687c143afc5459be594c3ccdba31d323"


class FahMeshInitializer(nn.Module):
    """Predict the initial MANO parameters from a canonical dense hand."""

    def __init__(self):
        super().__init__()
        layers = []
        for channels in (693, 1024, 1024):
            if layers:
                layers.append(nn.Identity())
            layers.extend((nn.Linear(channels, 1024), nn.GELU()))
        self.net = nn.Sequential(*layers, nn.Linear(1024, 61))

    @classmethod
    def from_checkpoint(cls, path):
        path = Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != FITTER_SHA256:
            raise ValueError("FAH mesh fitter digest mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["d_in"] != 648 or state["hidden"] != 1024:
            raise ValueError("Unsupported FAH mesh fitter dimensions")
        model = cls()
        model.load_state_dict(state["model"], strict=True)
        return model.eval()

    def forward(self, centered_surface, initial_pose):
        if centered_surface.ndim != 2 or centered_surface.shape[-1] != 648:
            raise ValueError("Expected flattened [N,648] canonical surface and joints")
        if initial_pose.shape != (len(centered_surface), 45):
            raise ValueError("Expected [N,45] flat-hand pose")
        output = self.net(torch.cat((10.0 * centered_surface, initial_pose), dim=-1))
        dp, shape, dr, dt = output.split((45, 10, 3, 3), dim=1)
        return initial_pose + dp, shape, dr * .1, dt * .01

    @staticmethod
    def canonicalize(vertices, joints, wrist):
        """Use canonical right-hand coordinates in metres and a rotation matrix."""
        count = len(vertices)
        if vertices.shape != (count, 778, 3) or joints.shape != (count, 21, 3):
            raise ValueError("Expected 778 MANO vertices and 21 hand joints")
        if wrist.shape != (count, 3, 3):
            raise ValueError("Expected batched wrist rotations")
        root = joints[:, :1]
        sampled = (vertices[:, ::4] - root) @ wrist
        return torch.cat((sampled, (joints - root) @ wrist), 1).flatten(1)
