"""Packing and hard constraints for long_flow. All geometry uses metres."""

import numpy as np

import control_flow as cf
from contact_edit import pin_wrists

# Left and right wrist, then left and right ankle.
EFFECTORS = (39, 12, 70, 65)


def encode_motion(d, root, local):
    """Encode root offset in the coarse frame, root orientation relative to B."""
    frame = cf.tr(d["B"])
    delta = cf.mv(frame, np.asarray(root) - d["X"][:, 0])
    q = np.array(local, dtype=float, copy=True)
    if q.shape != (len(frame), 73, 3, 3):
        raise ValueError("Expected Vicon73 local rotations")
    q[:, 0] = frame @ q[:, 0]
    return np.c_[delta * 2, cf.six(q).reshape(len(frame), 438)].astype("f")


def encode_contacts(d, world, active):
    """Build the network condition. Keep original targets for exact projection."""
    n = len(d["B"])
    mask = np.asarray(active, dtype=bool)
    if mask.shape != (n, 4) or np.shape(world) != (n, 4, 3):
        raise ValueError("Expected four world paths and their masks")
    positions = np.asarray(world) - d["X"][:, 0:1]
    local = np.where(mask[..., None], positions, 0.0) @ d["B"]
    if not np.isfinite(local).all():
        raise ValueError("Invalid active target")
    return np.concatenate([local * 2, mask[..., None]], axis=-1).astype("f")


def _project(g, b, root, world, active):
    n = len(root)
    if (
        active.shape != (n, 4)
        or world.shape != (n, 4, 3)
        or not np.isfinite(world[active]).all()
    ):
        raise ValueError("Invalid world contact paths")
    result = g.copy()
    x = cf.source_positions(g, b, root)
    for i, wrist in enumerate(EFFECTORS[:2]):
        idx = np.flatnonzero(active[:, i])
        if not len(idx):
            continue
        # Project all disjoint windows together, without scanning the full
        # sequence once per contact. No change to free frames.
        result[idx] = pin_wrists(
            result[idx], b, root[idx], 0, len(idx) - 1, {wrist: world[idx, i]}, fade=0
        )
    for i, ankle in enumerate(EFFECTORS[2:], 2):
        idx = np.flatnonzero(active[:, i])
        if not len(idx):
            continue
        j = ankle - 2
        start = x[idx, j]
        target = world[idx, i]
        knee = cf.between(
            start, target, x[idx, j + 1], cf.norm(b[j + 1]), cf.norm(b[j + 2])
        )
        result[idx, j] = cf.align(g[idx, j], b[j + 1], knee - start)
        result[idx, j + 1] = cf.align(g[idx, j + 1], b[j + 2], target - knee)
    return result


def decode_motion(d, state, offsets, *, world=None, active=None, keep=None):
    """Decode one sequence and reject infeasible hard constraints, including lock conflicts.

    Hard contacts apply on exactly the specified frames. Blend the approach
    with a soft condition upstream when a longer settling interval is needed.
    """
    b = np.asarray(offsets, dtype=float)
    state = np.asarray(state, dtype=float)
    n = len(d["B"])
    if state.shape != (n, 441) or b.shape != (73, 3) or not np.isfinite(state).all():
        raise ValueError("Expected finite [T,441] states and [73,3] offsets")
    root = d["X"][:, 0] + cf.mv(d["B"], state[:, :3] * 0.5)
    local = cf.unsix(state[:, 3:].reshape(n, 73, 6))
    local[:, 0] = d["B"] @ local[:, 0]
    if not np.allclose(np.linalg.det(local), 1, atol=1.0e-5):
        raise ValueError("Degenerate rotation columns")
    x, g = cf.fk(local, b, root)
    if (world is None) != (active is None):
        raise ValueError("Supply both contacts and mask")
    if active is not None:
        world, active = np.asarray(world), np.asarray(active, dtype=bool)
        g = _project(g, b, root, world, active)
        solved = g.copy()
        solved[:, 1:] = cf.tr(g[:, cf.p[1:]]) @ g[:, 1:]
        if keep is not None:
            if np.shape(keep) != (n, 74):
                raise ValueError("Expected [T,74] locks")
            mask = np.asarray(keep, dtype=bool)[:, 1:]
            solved[mask] = local[mask]
        local = solved
        x, _ = cf.fk(local, b, root)
        error = cf.norm(x[:, EFFECTORS][active] - world[active])
        if not np.isfinite(error).all() or (error > 1.0e-5).any():
            raise ValueError("Contact unreachable or conflicts with a locked rotation")
    return {
        "root": root,
        "local_rot": local,
        "xyz": x,
        "parents": cf.p.copy(),
        "offsets": b,
        "fps": 30,
    }
