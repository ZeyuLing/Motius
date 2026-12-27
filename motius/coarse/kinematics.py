"""Y-up, metres, active rotations, 30 frames per second."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FPS = 30
# Body order is independent of the storage order and of end-site conventions.
BODY = [
    "Hips",
    "Spine",
    "Spine1",
    "Spine2",
    "Spine3",
    "Neck",
    "Neck1",
    "Head",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightUpLeg",
    "RightLeg",
    "RightFoot",
    "RightToeBase",
    "LeftUpLeg",
    "LeftLeg",
    "LeftFoot",
    "LeftToeBase",
]
PARENT = np.array(
    [-1, 0, 1, 2, 3, 4, 5, 6, 4, 8, 9, 10, 4, 12, 13, 14, 0, 16, 17, 18, 0, 20, 21, 22]
)
TIPS = [15, 11, 22, 18]  # left wrist, right wrist, left ankle, right ankle
BENDS = [14, 10, 21, 17]
BASES = [13, 9, 20, 16]
FACING = [7, *TIPS]
BODY73 = np.array(
    [*range(8), 9, 10, 11, 12, 36, 37, 38, 39, 63, 64, 65, 66, 68, 69, 70, 71]
)
EXTRA73 = np.setdiff1d(np.arange(73), BODY73)
# Rest orientation of the trunk in the forward-facing Vicon convention.
REST = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x, eps=1e-8):
    return x / np.maximum(norm(x)[..., None], eps)


def vec(r, x):
    return np.einsum("...ij,...j->...i", r, x)


def tr(r):
    return np.swapaxes(r, -1, -2)


def six(r):
    """Pack the primary bone axis first, then the local X axis."""
    return np.concatenate((r[..., 2], r[..., 0]), axis=-1)


def from_six(v):
    z = unit(v[..., :3])
    z = np.where((norm(z) < 0.5)[..., None], [0.0, 0.0, 1.0], z)
    y = np.cross(z, v[..., 3:])
    fallback = np.eye(3)[np.argmin(np.abs(z), axis=-1)]
    y = unit(np.where((norm(y) < 1e-6)[..., None], np.cross(z, fallback), y))
    return np.stack((np.cross(y, z), y, z), axis=-1).astype(v.dtype)


def quat_matrix(q):
    """Scalar-first quaternions. Normalize after reading the half precision cache."""
    # Promote the storage format and keep the precision of iterative IK.
    dtype = np.result_type(q.dtype, np.float32)
    w, x, y, z = np.moveaxis(unit(q.astype(dtype, copy=False)), -1, 0)
    r = np.empty((*w.shape, 3, 3), dtype)
    r[..., 0, 0] = 1 - 2 * (y * y + z * z)
    r[..., 0, 1] = 2 * (x * y - z * w)
    r[..., 0, 2] = 2 * (x * z + y * w)
    r[..., 1, 0] = 2 * (x * y + z * w)
    r[..., 1, 1] = 1 - 2 * (x * x + z * z)
    r[..., 1, 2] = 2 * (y * z - x * w)
    r[..., 2, 0] = 2 * (x * z - y * w)
    r[..., 2, 1] = 2 * (y * z + x * w)
    r[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return r


def axis_angle(axis, angle):
    angle = np.asarray(angle)
    c, s = np.cos(angle), np.sin(angle)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    r = np.zeros((*angle.shape, 3, 3), dtype=np.result_type(angle, np.float32))
    r[..., axis, axis] = 1
    r[..., i, i] = r[..., j, j] = c
    r[..., i, j] = -s
    r[..., j, i] = s
    return r


def heading(angle):
    return axis_angle(1, angle)


def trunk(yaw, pitch, lean):
    return heading(yaw) @ axis_angle(2, -lean) @ axis_angle(0, pitch) @ REST


def angles(world):
    r = world @ REST.T
    yaw = np.arctan2(-r[..., 2, 0], r[..., 0, 0])
    pitch = np.arctan2(-r[..., 1, 2], r[..., 1, 1])
    lean = np.arctan2(-r[..., 1, 0], np.hypot(r[..., 0, 0], r[..., 2, 0]))
    return np.unwrap(yaw, axis=0), np.unwrap(pitch, axis=0), lean


def to_global(local, parents=PARENT):
    g = np.array(local, copy=True)
    for j, p in enumerate(parents):
        if p >= 0:
            g[..., j, :, :] = g[..., p, :, :] @ local[..., j, :, :]
    return g


def to_local(global_rot, parents=PARENT):
    r = tr(global_rot[..., np.maximum(parents, 0), :, :]) @ global_rot
    r[..., 0, :, :] = global_rot[..., 0, :, :]
    return r


def fk(world, offsets, root, parents=PARENT):
    """Forward kinematics from global joint orientations, no bone scaling."""
    xyz = np.empty((*world.shape[:-2], 3), np.result_type(world, offsets, root))
    xyz[..., 0, :] = root
    for j, p in enumerate(parents[1:], 1):
        xyz[..., j, :] = xyz[..., p, :] + vec(world[..., p, :, :], offsets[..., j, :])
    return xyz


def shortest_arc(a, b):
    """Proper rotations from a to b, including the antipodal case."""
    a, b = unit(a), unit(b)
    c = np.sum(a * b, axis=-1, keepdims=True)
    q = np.concatenate((1 + c, np.cross(a, b)), axis=-1)
    axis = np.cross(a, np.eye(3)[np.argmin(np.abs(a), axis=-1)])
    flip = np.concatenate((np.zeros_like(c), axis), axis=-1)
    return quat_matrix(np.where(c < -1 + 1e-7, flip, q))


def indices(names, parents):
    names = [str(name) for name in names]
    idx = np.array([names.index(k) for k in BODY])
    if not np.array_equal(parents[idx[1:]], idx[PARENT[1:]]):
        raise ValueError("Unexpected body topology")
    return idx


@dataclass
class Rig:
    names: list[str]
    parents: np.ndarray
    offsets: np.ndarray

    def __post_init__(self):
        self.parents = np.asarray(self.parents, np.int32)
        self.offsets = np.asarray(self.offsets, np.float32)
        if (
            len(self.names) != 73
            or self.offsets.shape != (73, 3)
            or self.parents.shape != (73,)
            or self.parents[0] != -1
            or not (self.parents[1:] < np.arange(1, 73)).all()
            or (self.parents[1:] < 0).any()
            or not np.isfinite(self.offsets).all()
            or not np.array_equal(indices(self.names, self.parents), BODY73)
        ):
            raise ValueError("Expected a topologically ordered Vicon73 rig")

    @property
    def body(self):
        return self.offsets[BODY73]

    def as_dict(self):
        return {
            "names": self.names,
            "parents": self.parents.tolist(),
            "offsets": self.offsets.tolist(),
        }

    def decode(self, state, yaw):
        r = from_six(state.reshape(len(state), 73, 6))
        body_world = heading(yaw)[:, None] @ r[:, :24]
        local = np.empty_like(r)
        local[:, BODY73] = to_local(body_world)
        local[:, EXTRA73] = r[:, 24:]
        return local

    def positions(self, local, root):
        return fk(to_global(local, self.parents), self.offsets, root, self.parents)
