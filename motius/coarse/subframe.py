"""Interpolate Vicon73 trajectories with piecewise-linear wrist constraints."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import (
    BASES,
    BODY73,
    TIPS,
    Rig,
    fk,
    norm,
    to_global,
    to_local,
    tr,
    vec,
)
from .program import EFFECTORS, Program

ARMS = BODY73[BASES[:2]]
WRIST = BODY73[TIPS[:2]]


def _interpolate(poses, root, times):
    times = np.asarray(times, dtype=float)
    n = len(poses)
    if (
        times.ndim != 1
        or len(times) == 0
        or not np.isfinite(times).all()
        or times.min() < 0.0
        or times.max() > n - 1
        or n < 2
    ):
        raise ValueError("Sample times must lie within the take")
    a = np.floor(times).astype(int).clip(0, n - 2)
    z = times - a
    if poses.shape != (n, 73, 3, 3) or root.shape != (n, 3):
        raise ValueError("Expected a Vicon73 take")
    omega = (
        Rotation.from_matrix((tr(poses[:-1]) @ poses[1:]).reshape(-1, 3, 3))
        .as_rotvec()
        .reshape(n - 1, 73, 3)
    )
    q = (
        Rotation.from_rotvec((omega[a] * z[:, None, None]).reshape(-1, 3))
        .as_matrix()
        .reshape(len(times), 73, 3, 3)
    )
    exact = (z == 0) | (z == 1)
    v = poses[a] @ q
    r = root[a] + z[:, None] * (root[a + 1] - root[a])
    v[exact] = poses[times[exact].astype(int)]
    r[exact] = root[times[exact].astype(int)]
    return v, r, a, z


def _skew(v):
    a, b, c = np.moveaxis(v, -1, 0)
    z = np.zeros_like(a)
    return np.stack([z, c, -b, -c, z, a, b, -a, z], -1).reshape(a.shape + (3, 3))


def _bind(g, r, rig, mask, targets):
    """Couple the two wrists through the spine. Rotations of the hands are held in world space."""
    torso, clavicle, angular = 0.30, 0.54, 0.10
    b = rig.offsets.astype(float)
    p = rig.parents
    for bits in [1, 2, 3]:
        live = (mask.astype(int) @ [1, 2]) == bits
        rows = np.flatnonzero(live)
        if not len(rows):
            continue
        bones = [1, 2, 3, 4]
        scale = [torso] * 4
        sites = []
        arms = []
        for i in (0, 1):
            if not bits & (1 << i):
                continue
            sites.append(int(WRIST[i]))
            arms.append(i)
            bones.extend([int(ARMS[i]) - 1, int(ARMS[i]), int(ARMS[i]) + 1])
            scale.extend([clavicle, 0.86, 1.0])
        scale = np.array(scale)[None, None, :, None]
        chain = np.array(bones)
        # Maps local tangent rotations to world tangent rotations.
        path = np.zeros((len(bones), len(bones)))
        for c, j in enumerate(bones):
            path[c, c] = 1
            if p[j] in bones:
                path[c] += path[bones.index(p[j])]
        desired = targets[live][:, arms]
        w = g[live].copy()
        active = path[6::3]
        for _ in range(14):
            x = fk(w, b, r[live], p)
            v = x[:, sites]
            err = desired - v
            if np.max(norm(err), initial=0.0) < 1.0e-8:
                break
            d = (v[:, :, None] - x[:, None, bones]) * active[None, :, :, None] * scale
            jacobian = (
                _skew(d)
                .transpose(0, 1, 3, 2, 4)
                .reshape(len(w), len(sites) * 3, len(bones) * 3)
            )
            normal = jacobian @ tr(jacobian) + 1.0e-8 * np.eye(len(sites) * 3)
            delta = tr(jacobian) @ np.linalg.solve(normal, err.reshape(len(w), -1, 1))
            delta = delta.reshape(len(w), -1, 3) * scale[0]
            angle = path @ delta
            angle *= np.minimum(1.0, angular / np.maximum(norm(angle).max(1), 1.0e-9))[
                :, None, None
            ]
            turn = Rotation.from_rotvec(angle.reshape(-1, 3)).as_matrix()
            w[:, chain] = turn.reshape(len(w), -1, 3, 3) @ w[:, chain]
        g[rows[:, None], chain] = w[:, chain]


def _lift(g, r, rig, active, hands, height):
    b = rig.offsets.astype(float)
    parent = rig.parents
    x = fk(g, b, r, parent)

    def nudge(lo, hi, root, weights, mask=True, ground=None):
        # Half-space constraints solved in the tangent space of each local joint.
        # A limb nearly vertical at one pivot can still use its other joints.
        joints = np.arange(root, root + len(weights))
        weights = np.square(np.array(weights))
        allowed = active & mask
        surface = 0.0 if ground is None else ground
        for _ in range(12):
            d = x[:, lo:hi, 1]
            lowest = lo + d.argmin(1)
            gap = surface - d.min(1)
            frames = np.flatnonzero(allowed & (gap > 1.0e-8))
            if not len(frames):
                break
            end = lowest[frames]
            p = x[frames, end]
            axes = x[frames[:, None], joints]
            # Only an ancestor contributes a degree of freedom.
            v = p[:, None] - axes
            grad = np.cross(v, np.array([0.0, 1.0, 0.0]))
            grad *= (joints[None, :] < end[:, None])[:, :, None]
            delta = weights[None, :, None] * grad
            gain = (gap[frames] + 1.0e-7) / np.maximum(
                1.0e-10, (grad * delta).sum((1, 2))
            )
            omega = np.cumsum(delta * gain[:, None, None], axis=1)
            omega *= np.minimum(1.0, 0.09 / np.maximum(norm(omega).max(1), 1.0e-8))[
                :, None, None
            ]
            rot = (
                Rotation.from_rotvec(omega.reshape(-1, 3))
                .as_matrix()
                .reshape(len(frames), -1, 3, 3)
            )
            g[frames[:, None], joints] = rot @ g[frames[:, None], joints]
            if hi > joints[-1] + 1:
                g[frames, joints[-1] + 1 : hi] = (
                    rot[:, -1:] @ g[frames, joints[-1] + 1 : hi]
                )
            for j in range(root + 1, hi):
                x[frames, j] = x[frames, parent[j]] + vec(g[frames, parent[j]], b[j])

    nudge(6, 9, 5, [0.45, 0.7, 1.0], ground=height)
    for i in [65, 70]:
        nudge(i + 1, i + 3, i, [1.0, 1.0])
    for j, i in enumerate(ARMS):
        nudge(i, 36 if j else 63, i - 1, [0.5, 1.0, 1.0, 1.0], ~hands[:, j], height)


@dataclass
class WristSamples:
    """FK residuals are metres and zero outside a binding."""

    local: np.ndarray
    root: np.ndarray
    required: np.ndarray
    residual: np.ndarray
    minimum_y: np.ndarray


def _segments(mask, program):
    edges = mask[:-1] & mask[1:]
    if program is None:
        return edges
    if program.frames != len(mask):
        raise ValueError("Inconsistent program clock")
    covered = np.zeros_like(mask)
    edges.fill(False)
    for bind in program.bindings:
        j = EFFECTORS.index(bind["joint"])
        if j >= 2:
            continue
        a, b = bind["start"], bind["end"]
        if not 0 <= a <= b < len(mask):
            raise ValueError("Invalid wrist interval")
        if covered[a : b + 1, j].any():
            raise ValueError("Overlapping wrist intervals")
        covered[a : b + 1, j] = True
        edges[a:b, j] = True
    if not np.array_equal(mask, covered):
        raise ValueError("Binding disagreement")
    return edges


def sample_wrists(
    local,
    root,
    times,
    rig: Rig,
    required,
    goals,
    *,
    program: Program | None = None,
    other_root=None,
    floor=True,
    strict=True,
    tolerance=1.0e-5,
):
    """Evaluate resolved wrist bindings at fractional frame indices.

    Give the local rotations, root, required mask and goals from project().
    Both [T,2] wrist-only and [T,4] effector inputs are accepted. Only wrist
    bindings are interpolated here. For separate adjacent bindings, supply
    the program so the edge between them remains free. Otherwise every
    contiguous run of marked frames is interpreted as a single interval.

    Integer samples are copied verbatim. Inside each wrist interval, use
    the straight segment between the two resolved goals and preserve the
    wrist's interpolated world orientation. To keep a paired edit aligned
    with the source torso, each take can pass the other's root with matching
    start heading and clock. This shares the stricter upper-body clearance.

    Floor checks use the 73 joint centres at the requested times. A strict
    query fails on any remaining wrist or floor violation. Returned residuals
    stay available for inspection in non-strict mode.
    """
    poses = np.asarray(local, dtype=float)
    root = np.asarray(root, dtype=float)
    mask = np.asarray(required)
    targets = np.asarray(goals, dtype=float)
    if (
        poses.ndim != 4
        or poses.shape[1:] != (73, 3, 3)
        or not np.isfinite(poses).all()
        or not np.isfinite(root).all()
    ):
        raise ValueError("Expected finite local rotations and root positions")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid tolerance")
    if (
        mask.shape not in ((len(poses), 2), (len(poses), 4))
        or mask.dtype != np.bool_
        or targets.shape != mask.shape + (3,)
    ):
        raise ValueError("Expected resolved effector tracks and boolean requirements")
    mask = mask[:, :2]
    targets = targets[:, :2]
    edges = _segments(mask, program)
    if not np.isfinite(targets[mask]).all():
        raise ValueError("Invalid wrist target")
    if (
        np.max(abs(tr(poses) @ poses - np.eye(3)), initial=0.0) > 1.0e-4
        or np.min(np.linalg.det(poses), initial=1.0) < 0.9999
    ):
        raise ValueError("Expected proper joint rotations")
    q, r, a, z = _interpolate(poses, root, times)
    active = (z > 0) & (z < 1)
    live = edges[a] & active[:, None]
    x = np.where(mask[:, :, None], targets, 0.0)
    dest = x[a] + z[:, None, None] * (x[a + 1] - x[a])
    at = a + (z == 1)
    dest[~active] = x[at[~active]]
    height = None
    if other_root is not None:
        paired = np.asarray(other_root, dtype=float)
        if paired.shape != root.shape or not np.isfinite(paired).all():
            raise ValueError("Inconsistent paired root")
        lower = paired[a, 1] + z * (paired[a + 1, 1] - paired[a, 1])
        height = np.maximum(0.0, r[:, 1] - lower)
    if active.any():
        g = to_global(q, rig.parents)
        _bind(g, r, rig, live, dest)
        if floor:
            _lift(g, r, rig, active, live, height)
        q[active] = to_local(g[active], rig.parents)
    live[~active] = mask[at[~active]]
    xyz = rig.positions(q, r)
    residual = np.where(live, norm(xyz[:, WRIST] - dest), 0.0)
    minimum = np.min(xyz[:, :, 1], axis=1)
    if not np.isfinite(xyz).all() or not np.isfinite(residual).all():
        raise ValueError("Invalid articulated sample")
    if strict:
        if np.max(residual) > tolerance:
            raise ValueError("Unreachable wrist trajectory")
        if floor and np.min(minimum) < -tolerance:
            raise ValueError("Floor conflict")
    return WristSamples(q, r, live, residual, minimum)
